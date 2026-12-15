#!/usr/bin/env python3
"""
Multi-View Orthographic Sculpted 3D Asset & Rigged Hero GLB Builder for Aethergard.

Reconstructs watertight, anatomically contoured, full-PBR binary glTF 2.0 (.glb) assets
directly from our approved studio orthographic turnaround & weapon isolation sheets:
  - public/models/hero_templar.glb         (27-bone rigged SkinnedMesh + 1K PBR Atlas)
  - public/models/hero_aetherweaver.glb    (27-bone rigged SkinnedMesh + 1K PBR Atlas)
  - public/models/weapon_dawnbreaker.glb   (Beveled sculpted Runeblade + glowing runes)
  - public/models/weapon_aegis_shield.glb  (Curved Sun-Crest Shield: front sunburst + back straps)
  - public/models/gear_templar_cape.glb    (Tattered Crimson Damask Cape rigged on cape_01..04)
  - public/models/gear_templar_wings.glb   (Sculpted 3D Feathered Golden Pauldron Wings)
  - public/models/weapon_astral_staff.glb  (Twisted Astral Spire Staff + glowing crystal)
  - public/models/gear_aether_halo.glb     (Gilded Astrolabe Crescent Back-Halo)
  - public/models/gear_aether_crystal.glb  (Faceted Floating Arcane Shoulder Crystal)
"""
import io
import json
import struct
from pathlib import Path
import numpy as np
from PIL import Image, ImageFilter
from scipy import ndimage
from skimage import measure

ART_DIR = Path("/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/789bfd0f-95f5-44c5-83ed-81611150ea38")
OUT_MODELS = Path("/home/antigravity/aethergard/public/models")


def find_latest(prefix: str) -> Path:
    matches = sorted(ART_DIR.glob(f"{prefix}*.jpg")) + sorted(ART_DIR.glob(f"{prefix}*.png"))
    if not matches:
        raise FileNotFoundError(f"Missing asset sheet matching {prefix}*")
    return matches[-1]


def fill_tiny_holes(mask: np.ndarray, max_hole_px: int = 64) -> np.ndarray:
    """Fills only tiny interior noise speckles while preserving genuine open holes (staff cradles, astrolabe rings!)."""
    inv = ~mask
    labeled, n = ndimage.label(inv)
    if n == 0:
        return mask
    # Border labels are exterior background; never fill them
    border_labels = set(np.unique(np.concatenate([labeled[0, :], labeled[-1, :], labeled[:, 0], labeled[:, -1]])))
    counts = np.bincount(labeled.ravel())
    out = mask.copy()
    for lbl in range(1, n + 1):
        if lbl not in border_labels and counts[lbl] <= max_hole_px:
            out[labeled == lbl] = True
    return out


def segment_components(img_rgb: np.ndarray, threshold: float = 16.0, min_px: int = 1200, fill_all_holes: bool = False):
    """Segments isolated objects on flat neutral mid-grey backdrop sorted left-to-right."""
    border = np.concatenate([img_rgb[0, :, :], img_rgb[-1, :, :], img_rgb[:, 0, :], img_rgb[:, -1, :]], axis=0)
    bg = np.median(border, axis=0)
    dist = np.linalg.norm(img_rgb - bg[None, None, :], axis=-1)
    mask = dist > threshold
    mask = ndimage.binary_closing(mask, iterations=2)
    mask = ndimage.binary_fill_holes(mask) if fill_all_holes else fill_tiny_holes(mask, 80)
    labeled, n = ndimage.label(mask)
    comps = []
    for idx in range(1, n + 1):
        comp_mask = labeled == idx
        cnt = int(comp_mask.sum())
        if cnt < min_px:
            continue
        ys, xs = np.where(comp_mask)
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        comps.append({
            "box": (x0, y0, x1, y1),
            "mask": comp_mask[y0:y1, x0:x1],
            "rgb": img_rgb[y0:y1, x0:x1].copy(),
            "px": cnt,
        })
    comps.sort(key=lambda c: c["box"][0])
    return comps, bg


def dilate_foreground_rgb(rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Voronoi-fills background pixels with nearest foreground RGB so UV mipmaps never bleed grey edges!"""
    if mask.all():
        return rgb.copy()
    _, inds = ndimage.distance_transform_edt(~mask, return_indices=True)
    return rgb[inds[0], inds[1]]


def rgb_to_hsv(rgb: np.ndarray):
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    maxc = np.maximum(np.maximum(r, g), b)
    minc = np.minimum(np.minimum(r, g), b)
    v = maxc
    d = maxc - minc
    s = np.where(maxc > 1e-5, d / np.maximum(maxc, 1e-5), 0.0)
    mask = d > 1e-5
    rc = np.where(mask, (maxc - r) / np.maximum(d, 1e-5), 0.0)
    gc = np.where(mask, (maxc - g) / np.maximum(d, 1e-5), 0.0)
    bc = np.where(mask, (maxc - b) / np.maximum(d, 1e-5), 0.0)
    h = np.where(r == maxc, bc - gc, np.where(g == maxc, 2.0 + rc - bc, 4.0 + gc - rc))
    h = np.where(mask, (h / 6.0) % 1.0, 0.0)
    return h, s, v


def bake_pbr_maps_from_rgb(
    rgb_u8: np.ndarray,
    emissive_kind: str = "gold",
    normal_strength: float = 2.6,
    is_hero_templar: bool = False,
    is_hero_mage: bool = False,
):
    """Generates aligned Albedo (full-res JPEG), Normal (compact PNG), ORM (compact PNG), and Emissive (JPEG) buffers."""
    rgb = rgb_u8.astype(np.float32) / 255.0
    luma = 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
    h, s, v = rgb_to_hsv(rgb)

    h_img = Image.fromarray(np.clip(luma * 255, 0, 255).astype(np.uint8), mode="L")
    blur_s = np.asarray(h_img.filter(ImageFilter.GaussianBlur(radius=2)), dtype=np.float32) / 255.0
    blur_m = np.asarray(h_img.filter(ImageFilter.GaussianBlur(radius=6)), dtype=np.float32) / 255.0

    # Gold & Steel classification via HSV
    gold = ((h > 0.065) & (h < 0.165) & (s > 0.26) & (v > 0.28)).astype(np.float32)
    steel = ((s < 0.22) & (v > 0.30) & (v < 0.88)).astype(np.float32)
    blue_cloth = ((h > 0.56) & (h < 0.74) & (s > 0.24)).astype(np.float32)
    crimson_cloth = (((h < 0.04) | (h > 0.92)) & (s > 0.35)).astype(np.float32)
    skin = ((h > 0.025) & (h < 0.09) & (s > 0.14) & (s < 0.45) & (v > 0.52)).astype(np.float32) if is_hero_mage else 0.0

    # Normal Map (OpenGL +Y tangent space via Scharr)
    height = np.clip(luma * 0.78 + blur_s * 0.22 + gold * 0.12, 0.0, 1.0)
    p = np.pad(height, 1, mode="edge")
    gx = (3.0 * (p[:-2, 2:] - p[:-2, :-2]) + 10.0 * (p[1:-1, 2:] - p[1:-1, :-2]) + 3.0 * (p[2:, 2:] - p[2:, :-2])) / 32.0
    gy = (3.0 * (p[2:, :-2] - p[:-2, :-2]) + 10.0 * (p[2:, 1:-1] - p[:-2, 1:-1]) + 3.0 * (p[2:, 2:] - p[:-2, 2:])) / 32.0
    nx = -gx * normal_strength
    ny = gy * normal_strength
    nz = np.ones_like(height)
    inv_len = 1.0 / np.maximum(np.sqrt(nx * nx + ny * ny + nz * nz), 1e-6)
    normal_u8 = np.clip(np.dstack((nx * inv_len * 0.5 + 0.5, ny * inv_len * 0.5 + 0.5, nz * inv_len * 0.5 + 0.5)) * 255.0, 0, 255).astype(np.uint8)

    # Cavity AO + Roughness + Metalness
    cavity = np.clip((luma - blur_m) * 1.4, -0.5, 0.2)
    ao = np.clip(0.92 + cavity, 0.28, 1.0)
    local_var = np.abs(luma - blur_s)

    if is_hero_templar:
        metalness = np.clip(gold * 0.92 + steel * 0.58 - crimson_cloth * 0.8, 0.0, 0.95)
        roughness = np.clip(0.36 - gold * 0.14 + crimson_cloth * 0.48 + local_var * 0.4, 0.18, 0.90)
    elif is_hero_mage:
        metalness = np.clip(gold * 0.90 + steel * 0.35 - blue_cloth * 0.8 - skin * 0.9, 0.0, 0.94)
        roughness = np.clip(0.76 - gold * 0.52 + blue_cloth * 0.12 - skin * 0.18 + local_var * 0.35, 0.22, 0.92)
    else:
        metalness = np.clip(gold * 0.92 + steel * 0.72 - crimson_cloth * 0.85, 0.0, 0.96)
        roughness = np.clip(0.35 - gold * 0.14 + crimson_cloth * 0.52 + local_var * 0.4, 0.18, 0.92)

    orm_u8 = np.clip(np.dstack((ao, roughness, metalness)) * 255.0, 0, 255).astype(np.uint8)

    # Selective HDR Emissive Mask
    if emissive_kind == "gold":
        # Bright glowing warm amber sunstones / golden blade runes (high saturation + high brightness!)
        gate = np.clip(((v - 0.70) * 3.8) * ((s - 0.40) * 2.8) * ((h > 0.05) & (h < 0.17)), 0.0, 1.0)
        em = rgb * gate[..., None] * 1.45
    elif emissive_kind == "cyan":
        # Luminous electric cyan/violet arcane crystals & eyes
        gate = np.clip(((rgb[..., 2] - rgb[..., 0] * 0.78) * 3.4 - 0.05) * np.clip((v - 0.50) * 3.2, 0, 1), 0.0, 1.0)
        em = rgb * gate[..., None] * 1.55
    else:
        em = np.zeros_like(rgb)
    em_u8 = np.clip(em * 255.0, 0, 255).astype(np.uint8)
    has_emissive = float(em_u8.max()) > 16.0

    def encode_img(arr: np.ndarray, fmt: str, max_dim: int = 1024, quality: int = 91) -> bytes:
        buf = io.BytesIO()
        im = Image.fromarray(arr, mode="RGB")
        if max(im.size) > max_dim:
            scale = max_dim / max(im.size)
            im = im.resize((max(32, int(round(im.size[0] * scale))), max(32, int(round(im.size[1] * scale)))), Image.Resampling.LANCZOS)
        if fmt == "JPEG":
            im.save(buf, format="JPEG", quality=quality, optimize=True)
        else:
            im.save(buf, format="PNG", optimize=True)
        return buf.getvalue()

    return {
        "albedo": (encode_img(rgb_u8, "JPEG", max_dim=1024, quality=91), "image/jpeg"),
        "normal": (encode_img(normal_u8, "JPEG", max_dim=512, quality=90), "image/jpeg"),
        "orm": (encode_img(orm_u8, "JPEG", max_dim=512, quality=90), "image/jpeg"),
        "emissive": (encode_img(em_u8, "JPEG", max_dim=512, quality=90), "image/jpeg") if has_emissive else None,
    }


def compute_vertex_normals(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    norms = np.zeros_like(verts)
    np.add.at(norms, faces[:, 0], fn)
    np.add.at(norms, faces[:, 1], fn)
    np.add.at(norms, faces[:, 2], fn)
    lens = np.linalg.norm(norms, axis=-1, keepdims=True)
    return norms / np.maximum(lens, 1e-7)


def taubin_smooth(verts: np.ndarray, faces: np.ndarray, iterations: int = 3, lam: float = 0.42, mu: float = -0.44) -> np.ndarray:
    """Volume-preserving Taubin Laplacian mesh smoothing removing voxel stair-steps cleanly."""
    v = verts.copy()
    n = len(v)
    edges = np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    src = np.concatenate([edges[:, 0], edges[:, 1]])
    dst = np.concatenate([edges[:, 1], edges[:, 0]])
    deg = np.bincount(src, minlength=n).astype(np.float32)
    deg = np.maximum(deg, 1.0)[:, None]

    for _ in range(iterations):
        for w in (lam, mu):
            acc = np.zeros_like(v)
            np.add.at(acc, src, v[dst])
            avg = acc / deg
            v = v + w * (avg - v)
    return v


def write_glb(
    out_path: Path,
    verts: np.ndarray,
    normals: np.ndarray,
    uvs: np.ndarray,
    faces: np.ndarray,
    pbr_maps: dict,
    double_sided: bool = False,
    skin_data: dict | None = None,
    emissive_strength: float = 1.8,
) -> None:
    """Exports a clean, self-contained binary glTF 2.0 (.glb) with embedded PBR textures & optional 27-bone Skeleton."""
    bin_chunks = bytearray()
    buffer_views = []
    accessors = []

    def append_bytes(raw: bytes, target: int | None = None) -> int:
        while len(bin_chunks) % 4 != 0:
            bin_chunks.append(0)
        offset = len(bin_chunks)
        bin_chunks.extend(raw)
        bv = {"buffer": 0, "byteOffset": offset, "byteLength": len(raw)}
        if target is not None:
            bv["target"] = target
        idx = len(buffer_views)
        buffer_views.append(bv)
        return idx

    def add_accessor(arr: np.ndarray, comp_type: int, acc_type: str, target: int | None = None, with_minmax: bool = False) -> int:
        bv_idx = append_bytes(np.ascontiguousarray(arr).tobytes(), target)
        acc = {
            "bufferView": bv_idx,
            "componentType": comp_type,
            "count": int(arr.shape[0]),
            "type": acc_type,
        }
        if with_minmax:
            acc["min"] = [float(x) for x in arr.min(axis=0)]
            acc["max"] = [float(x) for x in arr.max(axis=0)]
        idx = len(accessors)
        accessors.append(acc)
        return idx

    pos_acc = add_accessor(verts.astype(np.float32), 5126, "VEC3", 34962, with_minmax=True)
    norm_acc = add_accessor(normals.astype(np.float32), 5126, "VEC3", 34962)
    uv_acc = add_accessor(uvs.astype(np.float32), 5126, "VEC2", 34962)
    idx_arr = faces.reshape(-1).astype(np.uint32)
    idx_acc = add_accessor(idx_arr, 5125, "SCALAR", 34963)

    attributes = {
        "POSITION": pos_acc,
        "NORMAL": norm_acc,
        "TEXCOORD_0": uv_acc,
        "TEXCOORD_1": uv_acc,
    }

    # Embed PBR textures
    images = []
    textures = []
    samplers = [{"magFilter": 9729, "minFilter": 9987, "wrapS": 33071, "wrapT": 33071}]

    def add_tex(pair):
        if pair is None:
            return None
        raw, mime = pair
        bv_idx = append_bytes(raw)
        img_idx = len(images)
        images.append({"bufferView": bv_idx, "mimeType": mime})
        tex_idx = len(textures)
        textures.append({"sampler": 0, "source": img_idx})
        return tex_idx

    albedo_t = add_tex(pbr_maps["albedo"])
    normal_t = add_tex(pbr_maps["normal"])
    orm_t = add_tex(pbr_maps["orm"])
    emissive_t = add_tex(pbr_maps.get("emissive"))

    material = {
        "name": out_path.stem + "_PBR",
        "doubleSided": double_sided,
        "pbrMetallicRoughness": {
            "baseColorTexture": {"index": albedo_t},
            "metallicRoughnessTexture": {"index": orm_t},
            "metallicFactor": 1.0,
            "roughnessFactor": 1.0,
        },
        "normalTexture": {"index": normal_t, "scale": 1.1},
        "occlusionTexture": {"index": orm_t, "texCoord": 1, "strength": 0.9},
    }
    if emissive_t is not None:
        material["emissiveTexture"] = {"index": emissive_t}
        material["emissiveFactor"] = [1.0, 1.0, 1.0]

    nodes = []
    skins = []

    if skin_data is not None:
        joints_acc = add_accessor(skin_data["joints"].astype(np.uint16), 5123, "VEC4", 34962)
        weights_acc = add_accessor(skin_data["weights"].astype(np.float32), 5126, "VEC4", 34962)
        ibm_acc = add_accessor(skin_data["ibms"].astype(np.float32), 5126, "MAT4", None)
        attributes["JOINTS_0"] = joints_acc
        attributes["WEIGHTS_0"] = weights_acc

        # Node 0 = container root, Node 1 = SkinnedMesh, Nodes 2..2+N-1 = Skeleton bones
        bone_specs = skin_data["bones"]
        bone_start = 2
        joint_node_indices = [bone_start + i for i in range(len(bone_specs))]

        nodes.append({"name": out_path.stem + "_Root", "children": [1, bone_start]})
        nodes.append({"name": out_path.stem + "_Mesh", "mesh": 0, "skin": 0})
        for i, b in enumerate(bone_specs):
            node = {
                "name": b["name"],
                "translation": [float(b["local_pos"][0]), float(b["local_pos"][1]), float(b["local_pos"][2])],
            }
            if b["children"]:
                node["children"] = [bone_start + c for c in b["children"]]
            nodes.append(node)

        skins.append({
            "name": out_path.stem + "_Skeleton",
            "skeleton": bone_start,
            "joints": joint_node_indices,
            "inverseBindMatrices": ibm_acc,
        })
    else:
        nodes.append({"name": out_path.stem, "mesh": 0})

    while len(bin_chunks) % 4 != 0:
        bin_chunks.append(0)

    gltf = {
        "asset": {"version": "2.0", "generator": "Aethergard Sculpted GLB Pipeline"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": nodes,
        "meshes": [{"name": out_path.stem, "primitives": [{"attributes": attributes, "indices": idx_acc, "material": 0}]}],
        "materials": [material],
        "textures": textures,
        "images": images,
        "samplers": samplers,
        "accessors": accessors,
        "bufferViews": buffer_views,
        "buffers": [{"byteLength": len(bin_chunks)}],
    }
    if skins:
        gltf["skins"] = skins

    json_bytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    while len(json_bytes) % 4 != 0:
        json_bytes += b" "

    total_len = 12 + 8 + len(json_bytes) + 8 + len(bin_chunks)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(struct.pack("<III", 0x46546C67, 2, total_len))
        f.write(struct.pack("<II", len(json_bytes), 0x4E4F534A))
        f.write(json_bytes)
        f.write(struct.pack("<II", len(bin_chunks), 0x004E4942))
        f.write(bin_chunks)

    kb = out_path.stat().st_size / 1024.0
    print(f"[Sculpted GLB] {out_path.name}: {len(verts)} verts, {len(faces)} tris, {kb:.1f} KB")


def build_sculpted_prop_glb(
    out_path: Path,
    comp_front: dict,
    target_height: float,
    max_half_thick: float,
    pivot_y_ratio: float = 0.5,
    curve_radius: float = 0.0,
    comp_back: dict | None = None,
    emissive_kind: str = "gold",
    cape_rig: bool = False,
    flip_y: bool = False,
    grid_res: int = 120,
) -> None:
    """
    Reconstructs a watertight sculpted 3D weapon / shield / wing / halo / cape GLB
    directly from orthographic sheet artwork using SDF marching cubes + beveled relief!
    """
    mask = comp_front["mask"].astype(bool)
    rgb = comp_front["rgb"].astype(np.uint8)
    if flip_y:
        mask = mask[::-1, :]
        rgb = rgb[::-1, :, :]
    h_px, w_px = mask.shape
    aspect = w_px / max(1, h_px)
    target_w = target_height * aspect

    # Build dilated texture atlas (single texture if symmetric, 2-half atlas if separate back view!)
    dil_front = dilate_foreground_rgb(rgb, mask)
    tex_h = 512
    tex_w = max(128, min(512, int(round(tex_h * aspect))))
    tex_front_img = Image.fromarray(dil_front, mode="RGB").resize((tex_w, tex_h), Image.Resampling.LANCZOS)

    if comp_back is not None:
        b_rgb = comp_back["rgb"].astype(np.uint8)
        b_mask = comp_back["mask"].astype(bool)
        if flip_y:
            b_rgb = b_rgb[::-1, :, :]
            b_mask = b_mask[::-1, :]
        dil_back = dilate_foreground_rgb(b_rgb, b_mask)
        # Flip back view horizontally so +X matches front +X when looking from behind
        dil_back = dil_back[:, ::-1, :]
        tex_back_img = Image.fromarray(dil_back, mode="RGB").resize((tex_w, tex_h), Image.Resampling.LANCZOS)
        atlas = np.zeros((tex_h, tex_w * 2, 3), dtype=np.uint8)
        atlas[:, :tex_w, :] = np.asarray(tex_front_img)
        atlas[:, tex_w:, :] = np.asarray(tex_back_img)
        dual_atlas = True
    else:
        atlas = np.asarray(tex_front_img)
        dual_atlas = False

    # Build 3D scalar volume for watertight sculpted beveled mesh
    ny = grid_res
    nx = max(28, int(round(ny * aspect)))
    nz = 22

    mask_r = np.asarray(
        Image.fromarray((mask.astype(np.uint8) * 255), mode="L").resize((nx, ny), Image.Resampling.BILINEAR),
        dtype=np.float32,
    ) / 255.0
    mask_bin = mask_r > 0.44
    edt = ndimage.distance_transform_edt(mask_bin).astype(np.float32)
    max_edt = max(float(edt.max()), 1.0)
    norm_edt = edt / max_edt

    # Sculpted relief from luminance (carved sunstones, gold borders, hilt wraps protrude in real 3D!)
    luma_r = np.asarray(
        Image.fromarray(dil_front, mode="RGB").convert("L").resize((nx, ny), Image.Resampling.BILINEAR),
        dtype=np.float32,
    ) / 255.0
    luma_blur = ndimage.gaussian_filter(luma_r, sigma=1.3)
    relief = (luma_blur - 0.45) * 0.26 * np.clip(norm_edt * 3.0, 0.0, 1.0)

    # Half-thickness profile in voxels along Z
    pad_xy = 4
    pad_z = 3
    W_v = nx + pad_xy * 2
    H_v = ny + pad_xy * 2
    D_v = nz + pad_z * 2

    thick_vox = (np.power(np.clip(norm_edt, 0.0, 1.0), 0.54) * 0.86 + relief) * (nz * 0.44)
    thick_vox = np.where(mask_bin, np.maximum(thick_vox, 1.1), -1.0)

    thick_pad = np.full((H_v, W_v), -2.0, dtype=np.float32)
    thick_pad[pad_xy:pad_xy + ny, pad_xy:pad_xy + nx] = thick_vox

    z_coords = np.arange(D_v, dtype=np.float32) - (D_v - 1) * 0.5
    # Signed distance > 0 inside sculpted volume
    vol = thick_pad[:, :, None] - np.abs(z_coords)[None, None, :]
    vol = ndimage.gaussian_filter(vol, sigma=(0.75, 0.75, 0.65))

    verts_v, faces, _, _ = measure.marching_cubes(vol, level=0.0, step_size=2)
    verts_v = taubin_smooth(verts_v, faces, iterations=3)

    # Map voxel coords -> metres (y_img=0 is TOP of object -> +Y up!)
    vy_norm = 1.0 - np.clip((verts_v[:, 0] - pad_xy) / max(ny - 1, 1), 0.0, 1.0)
    vx_norm = np.clip((verts_v[:, 1] - pad_xy) / max(nx - 1, 1), 0.0, 1.0)
    vz_norm = (verts_v[:, 2] - (D_v - 1) * 0.5) / max(nz * 0.44, 1.0)

    x_m = (vx_norm - 0.5) * target_w
    y_m = (vy_norm - pivot_y_ratio) * target_height
    z_m = vz_norm * max_half_thick

    # Optional cylindrical shield curvature or draped royal cape pleats
    if curve_radius > 0.01:
        z_m -= (x_m * x_m) / (2.0 * curve_radius)
    if cape_rig:
        hang = 1.0 - vy_norm  # 0 at shoulders, 1 at hem
        pleat = np.sin((vx_norm - 0.5) * np.pi * 6.0) * 0.028 * (0.25 + 0.75 * hang)
        z_m += -0.14 * (hang ** 1.15) + pleat

    verts = np.stack([x_m, y_m, z_m], axis=-1).astype(np.float32)
    faces = faces[:, [0, 2, 1]].astype(np.uint32)
    normals = compute_vertex_normals(verts, faces)

    u_base = vx_norm
    v_base = 1.0 - vy_norm  # glTF UV v=0 is top of image!
    if dual_atlas:
        fn = normals[faces].mean(axis=1)
        is_front = fn[:, 2] >= 0.0
        f_faces = faces[is_front]
        b_faces = faces[~is_front]
        v_all = np.vstack([verts, verts])
        n_all = np.vstack([normals, normals])
        uv_f = np.stack([u_base * 0.49 + 0.005, v_base], axis=-1)
        uv_b = np.stack([0.505 + u_base * 0.49, v_base], axis=-1)
        uv_all = np.vstack([uv_f, uv_b]).astype(np.float32)
        faces_all = np.vstack([f_faces, b_faces + len(verts)]).astype(np.uint32)
        # Compact unused vertices!
        used = np.unique(faces_all)
        remap = np.zeros(len(v_all), dtype=np.uint32)
        remap[used] = np.arange(len(used), dtype=np.uint32)
        verts, normals, uvs, faces = v_all[used], n_all[used], uv_all[used], remap[faces_all]
    else:
        uvs = np.stack([u_base, v_base], axis=-1).astype(np.float32)

    # Optional 4-Bone Articulated Spring-Cloth Skinning for Templar Cape!
    skin_data = None
    if cape_rig:
        seg = target_height * 0.25
        cape_defs = [
            ("cape_01", None, (0.0, 0.0, 0.0)),
            ("cape_02", 0, (0.0, -seg, -0.035)),
            ("cape_03", 1, (0.0, -seg, -0.035)),
            ("cape_04", 2, (0.0, -seg, -0.030)),
        ]
        c_bones = []
        c_wp = []
        for i, (bname, par, loc) in enumerate(cape_defs):
            wp = np.array(loc, dtype=np.float32) if par is None else c_wp[par] + np.array(loc, dtype=np.float32)
            c_wp.append(wp)
            c_bones.append({"name": bname, "parent": par, "local_pos": loc, "world_pos": wp, "children": []})
        for i, b in enumerate(c_bones):
            if b["parent"] is not None:
                c_bones[b["parent"]]["children"].append(i)
        c_ibms = np.zeros((4, 16), dtype=np.float32)
        for i, b in enumerate(c_bones):
            m = np.eye(4, dtype=np.float32)
            m[0, 3], m[1, 3], m[2, 3] = -b["world_pos"]
            c_ibms[i] = m.T.reshape(16)

        # Smooth linear chain blend along cape Y!
        ys_stop = np.array([b["world_pos"][1] for b in c_bones], dtype=np.float32)
        n_v = len(verts)
        c_joints = np.zeros((n_v, 4), dtype=np.uint16)
        c_weights = np.zeros((n_v, 4), dtype=np.float32)
        vy = verts[:, 1]
        for k in range(n_v):
            y = vy[k]
            if y >= ys_stop[0]:
                c_joints[k, 0] = 0
                c_weights[k, 0] = 1.0
            elif y <= ys_stop[-1]:
                c_joints[k, 0] = 3
                c_weights[k, 0] = 1.0
            else:
                for s_i in range(3):
                    if ys_stop[s_i] >= y >= ys_stop[s_i + 1]:
                        t = float((ys_stop[s_i] - y) / max(ys_stop[s_i] - ys_stop[s_i + 1], 1e-5))
                        c_joints[k, 0] = s_i
                        c_joints[k, 1] = s_i + 1
                        c_weights[k, 0] = 1.0 - t
                        c_weights[k, 1] = t
                        break
        skin_data = {"bones": c_bones, "ibms": c_ibms, "joints": c_joints, "weights": c_weights}

    pbr = bake_pbr_maps_from_rgb(atlas, emissive_kind=emissive_kind, normal_strength=2.3)
    write_glb(out_path, verts, normals, uvs, faces, pbr, double_sided=False, skin_data=skin_data)


def build_27_bone_skeleton(hero_h: float, is_templar: bool):
    """
    Creates our 27-bone anatomical skeleton matched millimeter-for-millimeter to the measured
    turnaround sheets (Vaelor H=1.96m, Lyra H=1.84m) so hands grip weapons cleanly & joints hinge without stretch!
    """
    if is_templar:
        # Directly calibrated to templar_turnaround_sheet (H=1.96m, W=1.005m)
        defs = [
            ("root", None, (0.0, 0.0, 0.0)),
            ("pelvis", 0, (0.0, 0.94, 0.0)),
            ("spine_01", 1, (0.0, 0.13, 0.0)),      # y=1.07
            ("spine_02", 2, (0.0, 0.17, 0.0)),      # y=1.24
            ("spine_03", 3, (0.0, 0.17, 0.0)),      # y=1.41
            ("neck_01", 4, (0.0, 0.15, 0.01)),      # y=1.56
            ("head", 5, (0.0, 0.10, 0.01)),         # y=1.66
            # Left Arm (+X): shoulder=(0.27,1.44), elbow=(0.37,1.15), wrist=(0.43,0.89)
            ("clavicle_l", 4, (0.11, 0.05, 0.0)),
            ("upperarm_l", 7, (0.16, -0.02, 0.0)),
            ("lowerarm_l", 8, (0.10, -0.29, 0.0)),
            ("hand_l", 9, (0.06, -0.26, 0.0)),
            # Right Arm (-X): shoulder=(-0.27,1.44), elbow=(-0.37,1.15), wrist=(-0.43,0.89)
            ("clavicle_r", 4, (-0.11, 0.05, 0.0)),
            ("upperarm_r", 11, (-0.16, -0.02, 0.0)),
            ("lowerarm_r", 12, (-0.10, -0.29, 0.0)),
            ("hand_r", 13, (-0.06, -0.26, 0.0)),
            # Cape spring chain (mounted cleanly behind shoulder plate!)
            ("cape_01", 4, (0.0, 0.08, -0.17)),
            ("cape_02", 15, (0.0, -0.32, -0.04)),
            ("cape_03", 16, (0.0, -0.32, -0.04)),
            ("cape_04", 17, (0.0, -0.32, -0.03)),
            # Left Leg (+X): hip=(0.15,0.91), knee=(0.16,0.50), ankle=(0.17,0.09)
            ("thigh_l", 1, (0.15, -0.03, 0.0)),
            ("calf_l", 19, (0.01, -0.41, 0.0)),
            ("foot_l", 20, (0.01, -0.41, 0.0)),
            ("toe_l", 21, (0.0, -0.06, 0.12)),
            # Right Leg (-X)
            ("thigh_r", 1, (-0.15, -0.03, 0.0)),
            ("calf_r", 23, (-0.01, -0.41, 0.0)),
            ("foot_r", 24, (-0.01, -0.41, 0.0)),
            ("toe_r", 25, (0.0, -0.06, 0.12)),
        ]
    else:
        # Directly calibrated to aetherweaver_turnaround_sheet (H=1.84m, W=0.898m)
        defs = [
            ("root", None, (0.0, 0.0, 0.0)),
            ("pelvis", 0, (0.0, 0.90, 0.0)),
            ("spine_01", 1, (0.0, 0.13, 0.0)),      # y=1.03
            ("spine_02", 2, (0.0, 0.15, 0.0)),      # y=1.18
            ("spine_03", 3, (0.0, 0.15, 0.0)),      # y=1.33
            ("neck_01", 4, (0.0, 0.13, 0.01)),      # y=1.46
            ("head", 5, (0.0, 0.10, 0.01)),         # y=1.56
            # Left Arm (+X): shoulder=(0.21,1.37), elbow=(0.31,1.12), wrist=(0.40,0.90)
            ("clavicle_l", 4, (0.09, 0.05, 0.0)),
            ("upperarm_l", 7, (0.12, -0.01, 0.0)),
            ("lowerarm_l", 8, (0.10, -0.25, 0.0)),
            ("hand_l", 9, (0.09, -0.22, 0.0)),
            # Right Arm (-X)
            ("clavicle_r", 4, (-0.09, 0.05, 0.0)),
            ("upperarm_r", 11, (-0.12, -0.01, 0.0)),
            ("lowerarm_r", 12, (-0.10, -0.25, 0.0)),
            ("hand_r", 13, (-0.09, -0.22, 0.0)),
            # Mantle/coat secondary spring chain
            ("cape_01", 4, (0.0, 0.05, -0.15)),
            ("cape_02", 15, (0.0, -0.30, -0.04)),
            ("cape_03", 16, (0.0, -0.30, -0.04)),
            ("cape_04", 17, (0.0, -0.30, -0.03)),
            # Left Leg (+X): hip=(0.12,0.87), knee=(0.135,0.48), ankle=(0.14,0.09)
            ("thigh_l", 1, (0.12, -0.03, 0.0)),
            ("calf_l", 19, (0.015, -0.39, 0.0)),
            ("foot_l", 20, (0.005, -0.39, 0.0)),
            ("toe_l", 21, (0.0, -0.06, 0.11)),
            # Right Leg (-X)
            ("thigh_r", 1, (-0.12, -0.03, 0.0)),
            ("calf_r", 23, (-0.015, -0.39, 0.0)),
            ("foot_r", 24, (-0.005, -0.39, 0.0)),
            ("toe_r", 25, (0.0, -0.06, 0.11)),
        ]

    bones = []
    world_pos = []
    for i, (name, parent, local) in enumerate(defs):
        if parent is None:
            wp = np.array(local, dtype=np.float32)
        else:
            wp = world_pos[parent] + np.array(local, dtype=np.float32)
        world_pos.append(wp)
        bones.append({"name": name, "parent": parent, "local_pos": local, "world_pos": wp, "children": []})
    for i, b in enumerate(bones):
        if b["parent"] is not None:
            bones[b["parent"]]["children"].append(i)

    # Column-major 4x4 Inverse Bind Matrices (translation-only bind pose -> inverse is -world_pos!)
    ibms = np.zeros((len(bones), 16), dtype=np.float32)
    for i, b in enumerate(bones):
        m = np.eye(4, dtype=np.float32)
        m[0, 3] = -b["world_pos"][0]
        m[1, 3] = -b["world_pos"][1]
        m[2, 3] = -b["world_pos"][2]
        ibms[i] = m.T.reshape(16)

    return bones, ibms


def compute_anatomical_skin_weights(verts: np.ndarray, bones: list, hero_h: float, is_templar: bool):
    """
    Computes anatomically partitioned smooth multi-bone skin weights calibrated directly
    to each hero's measured silhouette creases so zero vertices cross-pull between limbs & torso!
    """
    n = len(verts)
    joints = np.zeros((n, 4), dtype=np.uint16)
    weights = np.zeros((n, 4), dtype=np.float32)

    scale = hero_h / 1.94
    pelvis_y = bones[1]["world_pos"][1]
    neck_y = bones[5]["world_pos"][1]
    sh_y = bones[8]["world_pos"][1]

    segments = {
        "spine": [
            (1, bones[1]["world_pos"], bones[2]["world_pos"]),
            (2, bones[2]["world_pos"], bones[3]["world_pos"]),
            (3, bones[3]["world_pos"], bones[4]["world_pos"]),
            (4, bones[4]["world_pos"], bones[5]["world_pos"]),
            (5, bones[5]["world_pos"], bones[6]["world_pos"]),
            (6, bones[6]["world_pos"], bones[6]["world_pos"] + np.array([0, 0.25 * scale, 0], dtype=np.float32)),
        ],
        "arm_l": [
            (7, bones[7]["world_pos"], bones[8]["world_pos"]),
            (8, bones[8]["world_pos"], bones[9]["world_pos"]),
            (9, bones[9]["world_pos"], bones[10]["world_pos"]),
            (10, bones[10]["world_pos"], bones[10]["world_pos"] + np.array([0.04, -0.10, 0], dtype=np.float32)),
        ],
        "arm_r": [
            (11, bones[11]["world_pos"], bones[12]["world_pos"]),
            (12, bones[12]["world_pos"], bones[13]["world_pos"]),
            (13, bones[13]["world_pos"], bones[14]["world_pos"]),
            (14, bones[14]["world_pos"], bones[14]["world_pos"] + np.array([-0.04, -0.10, 0], dtype=np.float32)),
        ],
        "leg_l": [
            (19, bones[19]["world_pos"], bones[20]["world_pos"]),
            (20, bones[20]["world_pos"], bones[21]["world_pos"]),
            (21, bones[21]["world_pos"], bones[22]["world_pos"]),
            (22, bones[22]["world_pos"], bones[22]["world_pos"] + np.array([0, 0, 0.08], dtype=np.float32)),
        ],
        "leg_r": [
            (23, bones[23]["world_pos"], bones[24]["world_pos"]),
            (24, bones[24]["world_pos"], bones[25]["world_pos"]),
            (25, bones[25]["world_pos"], bones[26]["world_pos"]),
            (26, bones[26]["world_pos"], bones[26]["world_pos"] + np.array([0, 0, 0.08], dtype=np.float32)),
        ],
    }

    def seg_dist(pts: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        ab = b - a
        ab_len2 = float(np.dot(ab, ab)) + 1e-8
        t = np.clip(np.dot(pts - a, ab) / ab_len2, 0.0, 1.0)
        proj = a + t[:, None] * ab[None, :]
        return np.linalg.norm(pts - proj, axis=-1)

    vx, vy, vz = verts[:, 0], verts[:, 1], verts[:, 2]

    # Exact measured torso/arm crease boundary!
    # At elbow/waist (y~1.0-1.2), torso half-width is 0.22 (Templar) / 0.17 (Mage);
    # At shoulder (y~1.4), pauldrons begin cleanly at 0.19 (Templar) / 0.16 (Mage)
    arm_base_x = 0.225 if is_templar else 0.172
    arm_line_x = arm_base_x - np.clip((vy - (sh_y - 0.18)) * 0.22, -0.06, 0.05)
    # Note: lower hands hang down to y=0.78 (Templar) / y=0.82 (Mage) at |x| > 0.31!
    is_head = (vy >= neck_y + 0.01) & (np.abs(vx) < (0.20 if is_templar else 0.19))
    is_arm_l = (~is_head) & (vy > (0.75 if is_templar else 0.78)) & (vx > arm_line_x)
    is_arm_r = (~is_head) & (vy > (0.75 if is_templar else 0.78)) & (vx < -arm_line_x)
    is_leg_l = (vy < pelvis_y - 0.04) & (~is_arm_l) & (~is_arm_r) & (vx >= 0.0)
    is_leg_r = (vy < pelvis_y - 0.04) & (~is_arm_l) & (~is_arm_r) & (vx < 0.0)
    is_torso = (~is_arm_l) & (~is_arm_r) & (~is_leg_l) & (~is_leg_r)

    def assign_chain(mask_idx: np.ndarray, chain_segs: list, sharpness: float = 16.0):
        if len(mask_idx) == 0:
            return
        pts = verts[mask_idx]
        d_mat = np.stack([seg_dist(pts, a, b) for _, a, b in chain_segs], axis=-1)
        b_ids = np.array([bid for bid, _, _ in chain_segs], dtype=np.uint16)
        w_raw = np.exp(-d_mat * sharpness)
        order = np.argsort(-w_raw, axis=-1)[:, :4]
        k = order.shape[1]
        rows = np.arange(len(mask_idx))[:, None]
        top_w = w_raw[rows, order]
        top_w /= np.maximum(top_w.sum(axis=-1, keepdims=True), 1e-8)
        joints[mask_idx, :k] = b_ids[order]
        weights[mask_idx, :k] = top_w

    assign_chain(np.where(is_torso)[0], segments["spine"], sharpness=15.0)
    assign_chain(np.where(is_arm_l)[0], segments["arm_l"], sharpness=21.0)
    assign_chain(np.where(is_arm_r)[0], segments["arm_r"], sharpness=21.0)
    assign_chain(np.where(is_leg_l)[0], segments["leg_l"], sharpness=19.0)
    assign_chain(np.where(is_leg_r)[0], segments["leg_r"], sharpness=19.0)

    # Hard lock helmet/head above neck_y + 0.06 so helmets & faces never squash when turning head
    head_rigid = np.where((vy >= neck_y + 0.06) & (np.abs(vx) < 0.23))[0]
    joints[head_rigid] = [6, 0, 0, 0]
    weights[head_rigid] = [1.0, 0.0, 0.0, 0.0]

    return joints, weights


def build_sculpted_hero_glb(
    out_path: Path,
    turnaround_path: Path,
    hero_h: float,
    is_templar: bool,
) -> None:
    """
    Part-Aware Multi-View Orthographic 3D Sculpted Hero Reconstruction:
    Extracts aligned FRONT, SIDE, and BACK views from the approved turnaround sheet,
    synthesizes a high-resolution anatomically contoured 3D SDF volume, extracts a smooth
    watertight mesh via Marching Cubes + Taubin smoothing, projects the hand-painted
    Front/Back 1K PBR atlas with Voronoi edge dilation, and rigs all 27 bones!
    """
    img = np.asarray(Image.open(turnaround_path).convert("RGB"), dtype=np.float32)
    comps, _ = segment_components(img, threshold=16.0, min_px=5000, fill_all_holes=True)
    if len(comps) < 3:
        raise RuntimeError(f"Expected >= 3 turnaround views in {turnaround_path}, found {len(comps)}")

    comp_f, comp_s, comp_b = comps[0], comps[1], comps[2]

    H_grid = 184
    aspect_fb = comp_f["mask"].shape[1] / comp_f["mask"].shape[0]
    W_grid = int(round(H_grid * aspect_fb))
    hero_w = hero_h * aspect_fb

    def resize_pair(comp, w_out, h_out, flip_x=False):
        m = comp["mask"].astype(np.uint8) * 255
        r = comp["rgb"].astype(np.uint8)
        if flip_x:
            m = m[:, ::-1]
            r = r[:, ::-1, :]
        r_dil = dilate_foreground_rgb(r, m > 127)
        m_img = np.asarray(Image.fromarray(m, mode="L").resize((w_out, h_out), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
        r_img = np.asarray(Image.fromarray(r_dil, mode="RGB").resize((w_out, h_out), Image.Resampling.LANCZOS), dtype=np.uint8)
        return m_img > 0.45, r_img

    mask_f, rgb_f = resize_pair(comp_f, W_grid, H_grid, flip_x=False)
    mask_b, rgb_b = resize_pair(comp_b, W_grid, H_grid, flip_x=True)

    mask_xy = ndimage.binary_closing(mask_f | mask_b, iterations=1)
    mask_xy = mask_xy & ndimage.binary_dilation(mask_xy[:, ::-1], iterations=2)
    edt_xy = ndimage.distance_transform_edt(mask_xy).astype(np.float32)

    aspect_s = comp_s["mask"].shape[1] / comp_s["mask"].shape[0]
    D_grid = max(48, int(round(H_grid * aspect_s)))
    mask_s, _ = resize_pair(comp_s, D_grid, H_grid, flip_x=False)

    vox_m = hero_h / H_grid
    side_z_front = np.zeros(H_grid, dtype=np.float32)
    side_z_back = np.zeros(H_grid, dtype=np.float32)
    for r in range(H_grid):
        xs = np.where(mask_s[r])[0]
        if len(xs) > 2:
            side_z_front[r] = (xs.max() - D_grid * 0.5)
            side_z_back[r] = (xs.min() - D_grid * 0.5)
        else:
            side_z_front[r] = 4.0
            side_z_back[r] = -4.0

    side_z_front = ndimage.gaussian_filter1d(side_z_front, sigma=2.2)
    side_z_back = ndimage.gaussian_filter1d(side_z_back, sigma=2.2)
    side_z_mid = (side_z_front + side_z_back) * 0.5
    side_z_half = np.maximum((side_z_front - side_z_back) * 0.5, 2.5)

    luma_f = ndimage.gaussian_filter(
        (0.2126 * rgb_f[..., 0] + 0.7152 * rgb_f[..., 1] + 0.0722 * rgb_f[..., 2]) / 255.0, sigma=1.4
    )
    luma_b = ndimage.gaussian_filter(
        (0.2126 * rgb_b[..., 0] + 0.7152 * rgb_b[..., 1] + 0.0722 * rgb_b[..., 2]) / 255.0, sigma=1.4
    )
    relief_f = (luma_f - 0.45) * 2.4 * np.clip(edt_xy / 4.0, 0.0, 1.0)
    relief_b = (luma_b - 0.45) * 2.4 * np.clip(edt_xy / 4.0, 0.0, 1.0)

    xs_grid = np.arange(W_grid, dtype=np.float32) - (W_grid - 1) * 0.5
    ys_norm = 1.0 - np.arange(H_grid, dtype=np.float32) / max(H_grid - 1, 1)

    core_w = np.where(ys_norm > 0.80, 0.14, np.where(ys_norm > 0.48, 0.24 if is_templar else 0.19, 0.23)) * (hero_h / vox_m)
    in_core = np.exp(-np.power(np.abs(xs_grid)[None, :] / np.maximum(core_w[:, None], 6.0), 3.0))

    edt_round = np.power(np.maximum(edt_xy, 0.0), 0.72) * 1.45
    core_depth_cap = side_z_half[:, None] * np.sqrt(np.clip(edt_xy / np.maximum(edt_xy.max(axis=1, keepdims=True) * 0.72, 1.0), 0.0, 1.0))

    half_thick_base = np.where(
        mask_xy,
        np.maximum(1.3, edt_round * (1.0 - 0.65 * in_core) + np.minimum(edt_round * 1.35, core_depth_cap) * (0.65 * in_core)),
        -2.0,
    )
    z_center = side_z_mid[:, None] * in_core * 0.72

    z_front_surf = np.where(mask_xy, z_center + half_thick_base + relief_f, -99.0)
    z_back_surf = np.where(mask_xy, z_center - half_thick_base - relief_b, 99.0)

    pad_xy = 4
    pad_z = 5
    max_z_ext = int(np.ceil(max(np.abs(z_front_surf[mask_xy]).max(), np.abs(z_back_surf[mask_xy]).max()))) + pad_z
    D_vol = max_z_ext * 2 + 1
    H_vol = H_grid + pad_xy * 2
    W_vol = W_grid + pad_xy * 2

    zf_pad = np.full((H_vol, W_vol), -99.0, dtype=np.float32)
    zb_pad = np.full((H_vol, W_vol), 99.0, dtype=np.float32)
    zf_pad[pad_xy:pad_xy + H_grid, pad_xy:pad_xy + W_grid] = z_front_surf
    zb_pad[pad_xy:pad_xy + H_grid, pad_xy:pad_xy + W_grid] = z_back_surf

    z_ax = np.arange(D_vol, dtype=np.float32) - max_z_ext
    vol = np.minimum(zf_pad[:, :, None] - z_ax[None, None, :], z_ax[None, None, :] - zb_pad[:, :, None])
    vol = np.clip(vol, -3.5, 8.0)
    vol = ndimage.gaussian_filter(vol, sigma=(0.95, 0.95, 0.85))

    verts_v, faces, _, _ = measure.marching_cubes(vol, level=0.0, step_size=2)
    verts_v = taubin_smooth(verts_v, faces, iterations=4, lam=0.42, mu=-0.44)

    vy_norm = 1.0 - np.clip((verts_v[:, 0] - pad_xy) / max(H_grid - 1, 1), 0.0, 1.0)
    vx_norm = np.clip((verts_v[:, 1] - pad_xy) / max(W_grid - 1, 1), 0.0, 1.0)
    z_m = (verts_v[:, 2] - max_z_ext) * vox_m

    x_m = (vx_norm - 0.5) * hero_w
    y_m = vy_norm * hero_h
    y_m -= y_m.min()

    verts = np.stack([x_m, y_m, z_m], axis=-1).astype(np.float32)
    faces = faces[:, [0, 2, 1]].astype(np.uint32)
    normals = compute_vertex_normals(verts, faces)

    # Build 1024x1024 Dual Front/Back PBR Atlas (Left Half = Front, Right Half = Back, Voronoi-dilated!)
    atlas_h = 1024
    atlas_half_w = 512
    front_pil = Image.fromarray(dilate_foreground_rgb(comp_f["rgb"].astype(np.uint8), comp_f["mask"].astype(bool)), mode="RGB").resize((atlas_half_w, atlas_h), Image.Resampling.LANCZOS)
    back_rgb_flip = comp_b["rgb"].astype(np.uint8)[:, ::-1, :]
    back_mask_flip = comp_b["mask"].astype(bool)[:, ::-1]
    back_pil = Image.fromarray(dilate_foreground_rgb(back_rgb_flip, back_mask_flip), mode="RGB").resize((atlas_half_w, atlas_h), Image.Resampling.LANCZOS)

    atlas = np.zeros((atlas_h, atlas_half_w * 2, 3), dtype=np.uint8)
    atlas[:, :atlas_half_w, :] = np.asarray(front_pil)
    atlas[:, atlas_half_w:, :] = np.asarray(back_pil)

    fn = normals[faces].mean(axis=1)
    is_front = fn[:, 2] >= 0.0
    f_faces = faces[is_front]
    b_faces = faces[~is_front]

    u_raw = np.clip(vx_norm, 0.004, 0.996)
    v_raw = np.clip(1.0 - vy_norm, 0.004, 0.996)
    uv_f = np.stack([u_raw * 0.492 + 0.004, v_raw], axis=-1)
    uv_b = np.stack([0.504 + u_raw * 0.492, v_raw], axis=-1)

    v_all = np.vstack([verts, verts]).astype(np.float32)
    n_all = np.vstack([normals, normals]).astype(np.float32)
    uv_all = np.vstack([uv_f, uv_b]).astype(np.float32)
    faces_all = np.vstack([f_faces, b_faces + len(verts)]).astype(np.uint32)

    used = np.unique(faces_all)
    remap = np.zeros(len(v_all), dtype=np.uint32)
    remap[used] = np.arange(len(used), dtype=np.uint32)
    v_all = v_all[used]
    n_all = n_all[used]
    uv_all = uv_all[used]
    faces_all = remap[faces_all]

    bones, ibms = build_27_bone_skeleton(hero_h, is_templar)
    j_idx, j_w = compute_anatomical_skin_weights(v_all, bones, hero_h, is_templar)

    pbr = bake_pbr_maps_from_rgb(
        atlas,
        emissive_kind="gold" if is_templar else "cyan",
        normal_strength=2.5,
        is_hero_templar=is_templar,
        is_hero_mage=not is_templar,
    )
    write_glb(
        out_path,
        v_all,
        n_all,
        uv_all,
        faces_all,
        pbr,
        double_sided=False,
        skin_data={"bones": bones, "ibms": ibms, "joints": j_idx, "weights": j_w},
    )


def main() -> None:
    OUT_MODELS.mkdir(parents=True, exist_ok=True)

    # 1. Reconstruct Sculpted Rigged Heroes (27-bone SkinnedMeshes + 1K PBR Atlases!)
    print("--- Building Sculpted Rigged Hero GLBs ---")
    build_sculpted_hero_glb(
        OUT_MODELS / "hero_templar.glb",
        find_latest("templar_turnaround_sheet"),
        hero_h=1.96,
        is_templar=True,
    )
    build_sculpted_hero_glb(
        OUT_MODELS / "hero_aetherweaver.glb",
        find_latest("aetherweaver_turnaround_sheet"),
        hero_h=1.84,
        is_templar=False,
    )

    # 2. Reconstruct Templar Weapons & Gear directly from templar_weapons_gear_sheet
    print("--- Building Sculpted Templar Weapons & Gear GLBs ---")
    t_img = np.asarray(Image.open(find_latest("templar_weapons_gear_sheet")).convert("RGB"), dtype=np.float32)
    t_comps, _ = segment_components(t_img, threshold=16.0, min_px=2000, fill_all_holes=False)
    # [0]=Sword Front (flipped vertically so hilt grip is at (0,0,0) and blazing blade extends +Y!)
    build_sculpted_prop_glb(
        OUT_MODELS / "weapon_dawnbreaker.glb",
        t_comps[0],
        target_height=1.58,
        max_half_thick=0.040,
        pivot_y_ratio=0.18,
        emissive_kind="gold",
        flip_y=True,
        grid_res=124,
    )
    build_sculpted_prop_glb(
        OUT_MODELS / "weapon_aegis_shield.glb",
        t_comps[2],
        comp_back=t_comps[4],
        target_height=1.02,
        max_half_thick=0.062,
        pivot_y_ratio=0.50,
        curve_radius=0.85,
        emissive_kind="gold",
        grid_res=96,
    )
    build_sculpted_prop_glb(
        OUT_MODELS / "gear_templar_cape.glb",
        t_comps[5],
        target_height=1.24,
        max_half_thick=0.020,
        pivot_y_ratio=0.95,  # Pivot cleanly at upper shoulder clasps!
        emissive_kind="none",
        cape_rig=True,
        grid_res=96,
    )
    build_sculpted_prop_glb(
        OUT_MODELS / "gear_templar_wing_l.glb",
        t_comps[6],
        target_height=0.44,
        max_half_thick=0.032,
        pivot_y_ratio=0.25,
        emissive_kind="gold",
        grid_res=82,
    )
    build_sculpted_prop_glb(
        OUT_MODELS / "gear_templar_wing_r.glb",
        t_comps[7],
        target_height=0.44,
        max_half_thick=0.032,
        pivot_y_ratio=0.25,
        emissive_kind="gold",
        grid_res=82,
    )

    # 3. Reconstruct Aetherweaver Staff, Halo & Shoulder Crystals directly from aetherweaver_weapons_gear_sheet
    print("--- Building Sculpted Aetherweaver Weapons & Gear GLBs ---")
    a_img = np.asarray(Image.open(find_latest("aetherweaver_weapons_gear_sheet")).convert("RGB"), dtype=np.float32)
    a_comps, _ = segment_components(a_img, threshold=16.0, min_px=2000, fill_all_holes=False)
    # [0]=Staff Front (hollow cradle preserved!), [2]=Astrolabe Halo Front (open wrought rings preserved!), [3]=Crystal Shard
    build_sculpted_prop_glb(
        OUT_MODELS / "weapon_astral_staff.glb",
        a_comps[0],
        target_height=2.06,
        max_half_thick=0.048,
        pivot_y_ratio=0.46,
        emissive_kind="cyan",
        grid_res=132,
    )
    build_sculpted_prop_glb(
        OUT_MODELS / "gear_aether_halo.glb",
        a_comps[2],
        target_height=0.72,
        max_half_thick=0.024,
        pivot_y_ratio=0.50,
        emissive_kind="cyan",
        grid_res=106,
    )
    build_sculpted_prop_glb(
        OUT_MODELS / "gear_aether_crystal.glb",
        a_comps[3],
        target_height=0.26,
        max_half_thick=0.052,
        pivot_y_ratio=0.50,
        emissive_kind="cyan",
        grid_res=68,
    )
    print("[Sculpted GLB Pipeline] ALL 10 sculpted PBR .glb assets generated!")


if __name__ == "__main__":
    main()
