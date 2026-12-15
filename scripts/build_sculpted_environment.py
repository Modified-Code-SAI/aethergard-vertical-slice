#!/usr/bin/env python3
"""
Aethergard v3.0 — Sculpted Sunlit Citadel Full-PBR Environment GLB Builder.

Converts the 3 studio orthographic environment sheets (architecture kit, flora & heraldry,
and 3-view Winged Sun-Guardian statue turnaround) into 10 watertight, GPU-instanceable,
full-PBR binary glTF 2.0 (.glb) assets in public/models/env_*.glb, complete with:
  - Numbered sheet inspection overlays (--inspect-only or every run)
  - 360° Axial-Revolution + Azimuthal Relief SDF (brazier pillar, cypress urn)
  - Pierced Architectural & Botanical Relief SDF (Gothic arch, balustrade, spire, ivy, banners, sconce)
  - Full 3-View Multi-View SDF Sculpting (Winged Sun-Guardian marble & gold statue)
  - Voronoi foreground edge dilation + Scharr normal + HSV-calibrated ORM + selective HDR emissive
  - Pure-Python 4-angle QA turntable previews & strict binary glTF 2.0 + triangle budget verification
"""
from __future__ import annotations

import argparse
import io
import json
import math
import struct
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from scipy import ndimage
from skimage import measure


ARTIFACT_DIR = Path(
    "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/789bfd0f-95f5-44c5-83ed-81611150ea38"
)
REPO_ROOT = Path("/home/antigravity/aethergard")
MODELS_OUT = REPO_ROOT / "public" / "models"
QA_DIR = ARTIFACT_DIR / "scratch" / "env_v3_qa"

SHEET_ARCH = ARTIFACT_DIR / "env_architecture_kit_sheet_1797300286672.jpg"
SHEET_FLORA = ARTIFACT_DIR / "env_flora_heraldry_sheet_1797300289777.jpg"
SHEET_STATUE = ARTIFACT_DIR / "env_statuary_turnaround_sheet_1797300288551.jpg"


# =============================================================================
# 1. SEGMENTATION, EDGE DILATION & SHEET INSPECTION
# =============================================================================

def fill_tiny_holes(mask: np.ndarray, max_hole_px: int = 45) -> np.ndarray:
    """Fills tiny speckle noise holes while preserving open arches, balusters, and lacy ivy gaps."""
    inv = ~mask
    labeled, n = ndimage.label(inv)
    if n == 0:
        return mask
    border_labels = set(
        np.unique(np.concatenate([labeled[0, :], labeled[-1, :], labeled[:, 0], labeled[:, -1]]))
    )
    counts = np.bincount(labeled.ravel())
    out = mask.copy()
    for lbl in range(1, n + 1):
        if lbl not in border_labels and counts[lbl] <= max_hole_px:
            out[labeled == lbl] = True
    return out


def segment_components(
    img_rgb: np.ndarray,
    threshold: float = 16.0,
    min_px: int = 1800,
    fill_all_holes: bool = False,
    max_tiny_hole: int = 45,
    close_iters: int = 1,
) -> tuple[list[dict], np.ndarray]:
    """Segments isolated objects on a flat #808080 backdrop sorted left-to-right."""
    border = np.concatenate(
        [img_rgb[0, :, :], img_rgb[-1, :, :], img_rgb[:, 0, :], img_rgb[:, -1, :]],
        axis=0,
    )
    bg = np.median(border, axis=0)
    dist = np.linalg.norm(img_rgb - bg[None, None, :], axis=-1)
    mask = dist > threshold
    if close_iters > 0:
        mask = ndimage.binary_closing(mask, iterations=close_iters)
    mask = ndimage.binary_fill_holes(mask) if fill_all_holes else fill_tiny_holes(mask, max_tiny_hole)

    labeled, n = ndimage.label(mask)
    comps: list[dict] = []
    for idx in range(1, n + 1):
        comp_mask = labeled == idx
        cnt = int(comp_mask.sum())
        if cnt < min_px:
            continue
        ys, xs = np.where(comp_mask)
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        comps.append(
            {
                "box": (x0, y0, x1, y1),
                "mask": comp_mask[y0:y1, x0:x1],
                "rgb": img_rgb[y0:y1, x0:x1].copy(),
                "px": cnt,
            }
        )
    comps.sort(key=lambda c: c["box"][0])
    return comps, bg


def dilate_foreground_rgb(rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Voronoi-fills exterior pixels with nearest foreground RGB so UV mipmaps never bleed grey halos."""
    if mask.all():
        return rgb.copy()
    _, inds = ndimage.distance_transform_edt(~mask, return_indices=True)
    return rgb[inds[0], inds[1]]


def draw_inspect_overlay(img_u8: np.ndarray, comps: list[dict], out_path: Path) -> None:
    im = Image.fromarray(img_u8, mode="RGB")
    draw = ImageDraw.Draw(im)
    try:
        font = ImageFont.load_default(size=22)
    except TypeError:
        font = ImageFont.load_default()
    palette = [
        (56, 232, 130),
        (56, 189, 248),
        (251, 191, 36),
        (244, 114, 182),
        (168, 85, 247),
        (251, 146, 60),
    ]
    for i, c in enumerate(comps):
        x0, y0, x1, y1 = c["box"]
        col = palette[i % len(palette)]
        draw.rectangle([x0, y0, x1, y1], outline=col, width=4)
        label = f"[{i}] {x1 - x0}x{y1 - y0}"
        ty = max(4, y0 - 30)
        tx = max(4, x0)
        draw.rectangle([tx, ty, tx + len(label) * 13 + 12, ty + 28], fill=(16, 18, 26), outline=col, width=2)
        draw.text((tx + 6, ty + 2), label, fill=col, font=font)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    im.save(out_path)
    print(f"[EnvForge] Inspect overlay -> {out_path.name} ({len(comps)} components)")


# =============================================================================
# 2. ENVIRONMENT-TUNED PBR MAP BAKING
# =============================================================================

def rgb_to_hsv(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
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


def bake_env_pbr_maps(
    rgb_u8: np.ndarray,
    preset: str = "limestone",
    emissive_kind: str = "none",
    normal_strength: float = 2.6,
    albedo_max_dim: int = 1024,
    aux_max_dim: int = 512,
    jpeg_quality: int = 89,
) -> dict:
    """Bakes aligned Albedo, OpenGL Scharr Normal, ORM (AO/Rough/Metal), and optional HDR Emissive."""
    rgb = rgb_u8.astype(np.float32) / 255.0
    luma = 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
    h, s, v = rgb_to_hsv(rgb)

    h_img = Image.fromarray(np.clip(luma * 255, 0, 255).astype(np.uint8), mode="L")
    blur_s = np.asarray(h_img.filter(ImageFilter.GaussianBlur(radius=2)), dtype=np.float32) / 255.0
    blur_m = np.asarray(h_img.filter(ImageFilter.GaussianBlur(radius=6)), dtype=np.float32) / 255.0

    # Environment HSV material masks
    gold = ((h > 0.065) & (h < 0.165) & (s > 0.34) & (v > 0.32)).astype(np.float32)
    bronze = ((h > 0.045) & (h < 0.13) & (s > 0.28) & (v > 0.16) & (v < 0.62)).astype(np.float32)
    dark_iron = ((s < 0.24) & (v < 0.42)).astype(np.float32)
    foliage = ((h > 0.16) & (h < 0.44) & (s > 0.18)).astype(np.float32)
    royal_blue = ((h > 0.52) & (h < 0.74) & (s > 0.25)).astype(np.float32)
    royal_red = (((h < 0.04) | (h > 0.91)) & (s > 0.32)).astype(np.float32)

    # Scharr tangent-space normal map (+Y OpenGL)
    height = np.clip(luma * 0.78 + blur_s * 0.22 + (gold + bronze) * 0.08, 0.0, 1.0)
    p = np.pad(height, 1, mode="edge")
    gx = (
        3.0 * (p[:-2, 2:] - p[:-2, :-2])
        + 10.0 * (p[1:-1, 2:] - p[1:-1, :-2])
        + 3.0 * (p[2:, 2:] - p[2:, :-2])
    ) / 32.0
    gy = (
        3.0 * (p[2:, :-2] - p[:-2, :-2])
        + 10.0 * (p[2:, 1:-1] - p[:-2, 1:-1])
        + 3.0 * (p[2:, 2:] - p[:-2, 2:])
    ) / 32.0
    nx = -gx * normal_strength
    ny = gy * normal_strength
    nz = np.ones_like(height)
    inv_len = 1.0 / np.maximum(np.sqrt(nx * nx + ny * ny + nz * nz), 1e-6)
    normal_u8 = np.clip(
        np.dstack((nx * inv_len * 0.5 + 0.5, ny * inv_len * 0.5 + 0.5, nz * inv_len * 0.5 + 0.5)) * 255.0,
        0,
        255,
    ).astype(np.uint8)

    cavity = np.clip((luma - blur_m) * 1.45, -0.55, 0.18)
    ao = np.clip(0.92 + cavity, 0.28, 1.0)
    local_var = np.abs(luma - blur_s)

    if preset == "limestone":
        metalness = np.clip(bronze * 0.18 - foliage * 0.5, 0.0, 0.15)
        roughness = np.clip(0.84 - (luma - 0.5) * 0.10 + foliage * 0.08 + local_var * 0.30, 0.68, 0.96)
    elif preset == "brazier_pillar":
        metalness = np.clip(dark_iron * 0.82 + bronze * 0.72 + gold * 0.65 - (v > 0.62).astype(np.float32) * 0.55, 0.0, 0.88)
        roughness = np.clip(0.84 - dark_iron * 0.36 - bronze * 0.42 + local_var * 0.28, 0.30, 0.95)
    elif preset == "cypress_urn":
        metalness = np.zeros_like(luma)
        roughness = np.clip(0.82 + foliage * 0.08 + local_var * 0.25, 0.72, 0.96)
    elif preset == "ivy_foliage":
        metalness = np.zeros_like(luma)
        roughness = np.clip(0.70 - (luma - 0.45) * 0.16 + local_var * 0.22, 0.52, 0.88)
    elif preset == "banner_heraldry":
        cloth = np.clip(royal_blue + royal_red, 0.0, 1.0)
        metalness = np.clip(gold * 0.90 - cloth * 0.90, 0.0, 0.92)
        roughness = np.clip(0.82 - gold * 0.56 + cloth * 0.08 + local_var * 0.24, 0.22, 0.94)
    elif preset == "iron_sconce":
        metalness = np.clip(dark_iron * 0.84 + bronze * 0.70, 0.0, 0.88)
        roughness = np.clip(0.46 - dark_iron * 0.06 + local_var * 0.26, 0.28, 0.80)
    elif preset == "marble_statue":
        # Alabaster marble (low metal, semi-matte) + gleaming hammered antique gold trim
        gold_trim = ((h > 0.075) & (h < 0.155) & (s > 0.36) & (v > 0.36)).astype(np.float32)
        metalness = np.clip(gold_trim * 0.88 - foliage * 0.9, 0.0, 0.90)
        roughness = np.clip(0.68 - gold_trim * 0.38 + foliage * 0.24 + local_var * 0.28, 0.24, 0.94)
    else:
        metalness = np.zeros_like(luma)
        roughness = np.full_like(luma, 0.82)

    orm_u8 = np.clip(np.dstack((ao, roughness, metalness)) * 255.0, 0, 255).astype(np.uint8)

    if emissive_kind == "amber":
        # Selective warm glowing embers / candlelight / stained glass (never fires on warm sandstone!)
        gate = np.clip(((v - 0.66) * 3.8) * ((s - 0.44) * 3.2) * ((h > 0.03) & (h < 0.165)), 0.0, 1.0)
        em = rgb * gate[..., None] * 1.65
    elif emissive_kind == "brazier_top":
        # Restrict glow strictly to top 24% of pillar (ember bowl) so sandstone shaft never blooms!
        H_img = rgb.shape[0]
        y_gate = np.clip((0.26 - np.linspace(0.0, 1.0, H_img, dtype=np.float32)) * 10.0, 0.0, 1.0)[:, None]
        gate = np.clip(((v - 0.56) * 3.4) * ((s - 0.38) * 3.0) * ((h > 0.02) & (h < 0.17)), 0.0, 1.0) * y_gate
        em = rgb * gate[..., None] * 1.85
    else:
        em = np.zeros_like(rgb)

    em_u8 = np.clip(em * 255.0, 0, 255).astype(np.uint8)
    has_emissive = float(em_u8.max()) > 16.0

    def encode_img(arr: np.ndarray, max_dim: int, quality: int) -> bytes:
        buf = io.BytesIO()
        im = Image.fromarray(arr, mode="RGB")
        if max(im.size) > max_dim:
            scale = max_dim / max(im.size)
            im = im.resize(
                (max(32, int(round(im.size[0] * scale))), max(32, int(round(im.size[1] * scale)))),
                Image.Resampling.LANCZOS,
            )
        im.save(buf, format="JPEG", quality=quality, optimize=True)
        return buf.getvalue()

    return {
        "albedo": (encode_img(rgb_u8, albedo_max_dim, jpeg_quality), "image/jpeg"),
        "normal": (encode_img(normal_u8, aux_max_dim, jpeg_quality), "image/jpeg"),
        "orm": (encode_img(orm_u8, aux_max_dim, jpeg_quality), "image/jpeg"),
        "emissive": (encode_img(em_u8, aux_max_dim, jpeg_quality), "image/jpeg") if has_emissive else None,
        "atlas_rgb": rgb_u8,
    }


# =============================================================================
# 3. MESH SMOOTHING, NORMALS, GLB EXPORT & QA TURNTABLE RENDERER
# =============================================================================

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


def taubin_smooth(
    verts: np.ndarray,
    faces: np.ndarray,
    iterations: int = 3,
    lam: float = 0.40,
    mu: float = -0.42,
) -> np.ndarray:
    v = verts.copy()
    n = len(v)
    edges = np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    src = np.concatenate([edges[:, 0], edges[:, 1]])
    dst = np.concatenate([edges[:, 1], edges[:, 0]])
    deg = np.maximum(np.bincount(src, minlength=n).astype(np.float32), 1.0)[:, None]
    for _ in range(iterations):
        for w in (lam, mu):
            acc = np.zeros_like(v)
            np.add.at(acc, src, v[dst])
            v = v + w * (acc / deg - v)
    return v


def write_glb(
    out_path: Path,
    verts: np.ndarray,
    normals: np.ndarray,
    uvs: np.ndarray,
    faces: np.ndarray,
    pbr_maps: dict,
    double_sided: bool = False,
) -> float:
    assert np.isfinite(verts).all(), f"NaN/Inf in vertices of {out_path.name}"
    assert np.isfinite(normals).all(), f"NaN/Inf in normals of {out_path.name}"
    assert np.isfinite(uvs).all(), f"NaN/Inf in UVs of {out_path.name}"

    bin_chunks = bytearray()
    buffer_views: list[dict] = []
    accessors: list[dict] = []

    def append_bytes(raw: bytes, target: int | None = None) -> int:
        while len(bin_chunks) % 4 != 0:
            bin_chunks.append(0)
        offset = len(bin_chunks)
        bin_chunks.extend(raw)
        bv: dict = {"buffer": 0, "byteOffset": offset, "byteLength": len(raw)}
        if target is not None:
            bv["target"] = target
        idx = len(buffer_views)
        buffer_views.append(bv)
        return idx

    def add_accessor(
        arr: np.ndarray,
        comp_type: int,
        acc_type: str,
        target: int | None = None,
        with_minmax: bool = False,
    ) -> int:
        bv_idx = append_bytes(np.ascontiguousarray(arr).tobytes(), target)
        acc: dict = {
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
    idx_acc = add_accessor(faces.reshape(-1).astype(np.uint32), 5125, "SCALAR", 34963)

    attributes = {
        "POSITION": pos_acc,
        "NORMAL": norm_acc,
        "TEXCOORD_0": uv_acc,
        "TEXCOORD_1": uv_acc,
    }

    images: list[dict] = []
    textures: list[dict] = []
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

    material: dict = {
        "name": out_path.stem + "_PBR",
        "doubleSided": double_sided,
        "pbrMetallicRoughness": {
            "baseColorTexture": {"index": albedo_t},
            "metallicRoughnessTexture": {"index": orm_t},
            "metallicFactor": 1.0,
            "roughnessFactor": 1.0,
        },
        "normalTexture": {"index": normal_t, "scale": 1.2},
        "occlusionTexture": {"index": orm_t, "texCoord": 1, "strength": 0.92},
    }
    if emissive_t is not None:
        material["emissiveTexture"] = {"index": emissive_t}
        material["emissiveFactor"] = [1.0, 1.0, 1.0]

    while len(bin_chunks) % 4 != 0:
        bin_chunks.append(0)

    gltf = {
        "asset": {"version": "2.0", "generator": "Aethergard Environment Forge v3.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"name": out_path.stem, "mesh": 0}],
        "meshes": [
            {"name": out_path.stem, "primitives": [{"attributes": attributes, "indices": idx_acc, "material": 0}]}
        ],
        "materials": [material],
        "textures": textures,
        "images": images,
        "samplers": samplers,
        "accessors": accessors,
        "bufferViews": buffer_views,
        "buffers": [{"byteLength": len(bin_chunks)}],
    }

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
    print(f"[EnvForge] Exported {out_path.name:26s}: {len(verts):5d} verts, {len(faces):5d} tris, {kb:6.1f} KB")
    return kb


def render_turntable_preview(
    out_path: Path,
    verts: np.ndarray,
    uvs: np.ndarray,
    faces: np.ndarray,
    atlas_rgb: np.ndarray,
    title: str,
) -> None:
    pw, ph = 300, 380
    canvas = Image.new("RGB", (pw * 4, ph + 30), (24, 28, 36))
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.load_default(size=14)
    except TypeError:
        font = ImageFont.load_default()

    vmin = verts.min(axis=0)
    vmax = verts.max(axis=0)
    center = (vmin + vmax) * 0.5
    extent = np.maximum(vmax - vmin, 1e-4)
    scale = min((pw * 0.80) / max(extent[0], extent[2]), (ph * 0.84) / extent[1])

    ah, aw = atlas_rgb.shape[:2]
    f_uv = uvs[faces].mean(axis=1)
    fu = np.clip((f_uv[:, 0] * (aw - 1)).astype(np.int32), 0, aw - 1)
    fv = np.clip((f_uv[:, 1] * (ah - 1)).astype(np.int32), 0, ah - 1)
    f_albedo = atlas_rgb[fv, fu].astype(np.float32)

    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    fn /= np.maximum(np.linalg.norm(fn, axis=-1, keepdims=True), 1e-7)

    key_dir = np.array([0.48, 0.58, 0.66], dtype=np.float32)
    key_dir /= np.linalg.norm(key_dir)

    views = [("FRONT (+Z)", 0.0), ("3/4 HERO", 0.62), ("SIDE (+X)", math.pi * 0.5), ("BACK (-Z)", math.pi)]
    v_rel = verts - center[None, :]
    for vi, (label, yaw) in enumerate(views):
        ox = vi * pw
        bg_col = (34, 38, 48) if vi % 2 == 0 else (30, 34, 44)
        draw.rectangle([ox, 0, ox + pw - 1, ph - 1], fill=bg_col)
        draw.line([(ox, 0), (ox, ph)], fill=(54, 62, 76), width=1)

        c, s = math.cos(yaw), math.sin(yaw)
        rx = v_rel[:, 0] * c + v_rel[:, 2] * s
        ry = v_rel[:, 1]
        rz = -v_rel[:, 0] * s + v_rel[:, 2] * c
        nx = fn[:, 0] * c + fn[:, 2] * s
        ny = fn[:, 1]
        nz = -fn[:, 0] * s + fn[:, 2] * c

        vis = np.where(nz > -0.18)[0]
        fz = (rz[faces[vis, 0]] + rz[faces[vis, 1]] + rz[faces[vis, 2]]) / 3.0
        order = vis[np.argsort(fz)]

        px = ox + pw * 0.5 + rx * scale
        py = ph * 0.52 - ry * scale

        ndotl = np.clip(nx[order] * key_dir[0] + ny[order] * key_dir[1] + nz[order] * key_dir[2], 0.0, 1.0)
        rim = np.power(np.clip(1.0 - np.abs(nz[order]), 0.0, 1.0), 2.2) * 0.22
        hemi = 0.34 + 0.16 * np.clip(ny[order] * 0.5 + 0.5, 0.0, 1.0)

        lit_r = np.clip(f_albedo[order, 0] * (hemi + ndotl * 0.85) + rim * 180.0, 0, 255).astype(np.uint8)
        lit_g = np.clip(f_albedo[order, 1] * (hemi + ndotl * 0.82) + rim * 155.0, 0, 255).astype(np.uint8)
        lit_b = np.clip(f_albedo[order, 2] * (hemi + ndotl * 0.76) + rim * 120.0, 0, 255).astype(np.uint8)

        f_sub = faces[order]
        for k in range(len(order)):
            i0, i1, i2 = int(f_sub[k, 0]), int(f_sub[k, 1]), int(f_sub[k, 2])
            draw.polygon(
                [(float(px[i0]), float(py[i0])), (float(px[i1]), float(py[i1])), (float(px[i2]), float(py[i2]))],
                fill=(int(lit_r[k]), int(lit_g[k]), int(lit_b[k])),
            )
        draw.text((ox + 10, 8), label, fill=(226, 232, 240), font=font)

    footer = f"{title}  |  {len(verts):,} verts · {len(faces):,} tris"
    draw.rectangle([0, ph, pw * 4, ph + 30], fill=(15, 19, 28))
    draw.text((12, ph + 6), footer, fill=(148, 163, 184), font=font)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


# =============================================================================
# 4. RECONSTRUCTION ALGORITHMS (PIERCED RELIEF, 360° AXIAL REV, 3-VIEW STATUE)
# =============================================================================

def filter_small_mesh_islands(verts: np.ndarray, faces: np.ndarray, min_faces: int = 24) -> tuple[np.ndarray, np.ndarray]:
    """Drops tiny detached voxel specks (< min_faces) after marching cubes while keeping genuine details."""
    n = len(verts)
    parent = np.arange(n, dtype=np.int32)

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b, c in faces:
        ra, rb, rc = find(int(a)), find(int(b)), find(int(c))
        if ra != rb:
            parent[rb] = ra
        if ra != rc:
            parent[rc] = ra

    roots = np.array([find(i) for i in range(n)], dtype=np.int32)
    f_roots = roots[faces[:, 0]]
    uniq, counts = np.unique(f_roots, return_counts=True)
    max_cnt = int(counts.max())
    keep_roots = set(int(u) for u, c in zip(uniq, counts) if c >= min_faces or c == max_cnt)
    keep_mask = np.array([int(r) in keep_roots for r in f_roots], dtype=bool)
    f_kept = faces[keep_mask]
    used = np.unique(f_kept)
    remap = np.zeros(n, dtype=np.uint32)
    remap[used] = np.arange(len(used), dtype=np.uint32)
    return verts[used], remap[f_kept]


def keep_largest_component(mask: np.ndarray) -> np.ndarray:
    """Removes tiny stray disconnected specks after downsampling so zero floating triangles occur."""
    labeled, n = ndimage.label(mask)
    if n <= 1:
        return mask
    counts = np.bincount(labeled.ravel())
    counts[0] = 0
    return labeled == int(np.argmax(counts))


def _poly_signed_area(pts: np.ndarray) -> float:
    x = pts[:, 0]
    y = pts[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def _point_in_poly(px: float, py: float, poly: np.ndarray) -> bool:
    inside = False
    n = len(poly)
    j = n - 1
    for i in range(n):
        xi, yi = float(poly[i, 0]), float(poly[i, 1])
        xj, yj = float(poly[j, 0]), float(poly[j, 1])
        if ((yi > py) != (yj > py)) and (px < (xj - xi) * (py - yi) / ((yj - yi) + 1e-12) + xi):
            inside = not inside
        j = i
    return inside


def _point_in_tri_2d(p: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> bool:
    # Assumes CCW triangle (a, b, c)
    def cross(u: np.ndarray, v: np.ndarray, w: np.ndarray) -> float:
        return float((v[0] - u[0]) * (w[1] - u[1]) - (v[1] - u[1]) * (w[0] - u[0]))
    return cross(a, b, p) >= -1e-7 and cross(b, c, p) >= -1e-7 and cross(c, a, p) >= -1e-7


def _clean_ring(pts: np.ndarray, eps: float = 1e-4) -> np.ndarray:
    """Removes consecutive duplicate or strictly collinear points from a closed ring."""
    out: list[np.ndarray] = []
    for p in pts:
        if not out or float(np.linalg.norm(p - out[-1])) > eps:
            out.append(p)
    if len(out) > 1 and float(np.linalg.norm(out[0] - out[-1])) <= eps:
        out.pop()
    # Remove near-collinear redundant vertices
    changed = True
    while changed and len(out) > 3:
        changed = False
        nxt: list[np.ndarray] = []
        n = len(out)
        for i in range(n):
            a = out[(i - 1) % n]
            b = out[i]
            c = out[(i + 1) % n]
            area = abs(float((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])))
            if area < 1e-5:
                changed = True
                continue
            nxt.append(b)
        out = nxt
    return np.asarray(out, dtype=np.float64)


def _bridge_hole(outer: list[tuple[float, float, int]], hole: list[tuple[float, float, int]]) -> list[tuple[float, float, int]]:
    """Standard Eberly rightmost-vertex hole bridging splicing a CW hole cleanly into a CCW outer loop."""
    # Find rightmost vertex M in hole
    m_idx = max(range(len(hole)), key=lambda i: (hole[i][0], -hole[i][1]))
    mx, my, _ = hole[m_idx]

    # Ray cast +X from M against all edges of outer polygon
    best_ix = float("inf")
    best_edge = -1
    n_out = len(outer)
    for i in range(n_out):
        ax, ay, _ = outer[i]
        bx, by, _ = outer[(i + 1) % n_out]
        if (ay <= my <= by) or (by <= my <= ay):
            if abs(by - ay) < 1e-10:
                if abs(ay - my) < 1e-10 and max(ax, bx) >= mx:
                    ix = max(mx, min(ax, bx))
                    if ix < best_ix:
                        best_ix = ix
                        best_edge = i
            else:
                t = (my - ay) / (by - ay)
                if 0.0 <= t <= 1.0:
                    ix = ax + t * (bx - ax)
                    if ix >= mx - 1e-9 and ix < best_ix:
                        best_ix = ix
                        best_edge = i

    if best_edge == -1:
        # Fallback: nearest vertex on outer loop
        p_idx = min(range(n_out), key=lambda i: (outer[i][0] - mx) ** 2 + (outer[i][1] - my) ** 2)
    else:
        a = outer[best_edge]
        b = outer[(best_edge + 1) % n_out]
        p_idx = best_edge if a[0] >= b[0] else (best_edge + 1) % n_out
        px, py, _ = outer[p_idx]

        # Check for reflex vertices inside triangle (M, I, P)
        m_pt = np.array([mx, my])
        i_pt = np.array([best_ix, my])
        p_pt = np.array([px, py])
        tri_area = (i_pt[0] - m_pt[0]) * (p_pt[1] - m_pt[1]) - (i_pt[1] - m_pt[1]) * (p_pt[0] - m_pt[0])
        if abs(tri_area) > 1e-9:
            ta, tb, tc = (m_pt, i_pt, p_pt) if tri_area > 0 else (m_pt, p_pt, i_pt)
            best_angle = float("inf")
            best_dist = float("inf")
            cand_idx = p_idx
            for k in range(n_out):
                if k == p_idx:
                    continue
                v_prev = outer[(k - 1) % n_out]
                v_curr = outer[k]
                v_next = outer[(k + 1) % n_out]
                # Reflex test on CCW polygon: cross < 0
                c_ref = (v_curr[0] - v_prev[0]) * (v_next[1] - v_prev[1]) - (v_curr[1] - v_prev[1]) * (v_next[0] - v_prev[0])
                if c_ref >= -1e-9:
                    continue
                kp = np.array([v_curr[0], v_curr[1]])
                if _point_in_tri_2d(kp, ta, tb, tc):
                    dx = v_curr[0] - mx
                    dy = abs(v_curr[1] - my)
                    ang = math.atan2(dy, max(dx, 1e-9))
                    dist2 = dx * dx + dy * dy
                    if ang < best_angle - 1e-7 or (abs(ang - best_angle) <= 1e-7 and dist2 < best_dist):
                        best_angle = ang
                        best_dist = dist2
                        cand_idx = k
            p_idx = cand_idx

    # Reorder hole starting from m_idx and splice into outer at p_idx
    hole_rot = hole[m_idx:] + hole[:m_idx]
    return outer[: p_idx + 1] + hole_rot + [hole_rot[0], outer[p_idx]] + outer[p_idx + 1 :]


def earclip_polygon_with_holes(outer_xy: np.ndarray, holes_xy: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """
    Exact 2D Ear-Clipping triangulation for a CCW outer polygon with any number of CW holes.
    Returns (all_pts_xy [N, 2], ccw_triangles [T, 3]). 100% watertight, zero dropped faces!
    """
    outer_ccw = outer_xy.copy()
    if _poly_signed_area(outer_ccw) < 0:
        outer_ccw = outer_ccw[::-1].copy()

    pts_flat: list[np.ndarray] = [outer_ccw]
    outer_ring: list[tuple[float, float, int]] = [(float(p[0]), float(p[1]), i) for i, p in enumerate(outer_ccw)]
    cursor = len(outer_ccw)

    hole_rings: list[list[tuple[float, float, int]]] = []
    for h in holes_xy:
        hcw = h.copy()
        if _poly_signed_area(hcw) > 0:
            hcw = hcw[::-1].copy()
        pts_flat.append(hcw)
        hole_rings.append([(float(p[0]), float(p[1]), cursor + i) for i, p in enumerate(hcw)])
        cursor += len(hcw)

    # Bridge holes sorted rightmost-first
    hole_rings.sort(key=lambda hr: max(v[0] for v in hr), reverse=True)
    merged = outer_ring
    for hr in hole_rings:
        merged = _bridge_hole(merged, hr)

    all_pts = np.vstack(pts_flat).astype(np.float64)
    tris: list[tuple[int, int, int]] = []
    poly = list(merged)

    max_iters = len(poly) * len(poly) + 64
    iters = 0
    while len(poly) > 3 and iters < max_iters:
        iters += 1
        n = len(poly)
        ear_found = False

        # Drop zero-length consecutive duplicates produced by bridging once resolved
        for i in range(n):
            if poly[i][2] == poly[(i + 1) % n][2]:
                poly.pop(i)
                ear_found = True
                break
        if ear_found:
            continue

        for i in range(n):
            prev_v = poly[(i - 1) % n]
            curr_v = poly[i]
            next_v = poly[(i + 1) % n]
            a = np.array([prev_v[0], prev_v[1]])
            b = np.array([curr_v[0], curr_v[1]])
            c = np.array([next_v[0], next_v[1]])
            cross = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
            if cross <= 1e-8:
                continue

            # Ensure no other distinct vertex lies inside triangle (a, b, c)
            blocked = False
            tri_ids = {prev_v[2], curr_v[2], next_v[2]}
            for k in range(n):
                vk = poly[k]
                if vk[2] in tri_ids:
                    continue
                if _point_in_tri_2d(np.array([vk[0], vk[1]]), a, b, c):
                    blocked = True
                    break
            if not blocked:
                tris.append((prev_v[2], curr_v[2], next_v[2]))
                poly.pop(i)
                ear_found = True
                break

        if not ear_found:
            # Degeneracy fallback: pick sharpest convex corner (or smallest positive cross)
            best_i = -1
            best_cross = -1e18
            for i in range(n):
                prev_v = poly[(i - 1) % n]
                curr_v = poly[i]
                next_v = poly[(i + 1) % n]
                cross = (curr_v[0] - prev_v[0]) * (next_v[1] - prev_v[1]) - (curr_v[1] - prev_v[1]) * (next_v[0] - prev_v[0])
                if cross > best_cross:
                    best_cross = cross
                    best_i = i
            if best_i >= 0 and best_cross > -1e-6:
                tris.append((poly[(best_i - 1) % n][2], poly[best_i][2], poly[(best_i + 1) % n][2]))
                poly.pop(best_i)
            else:
                break

    if len(poly) == 3:
        tris.append((poly[0][2], poly[1][2], poly[2][2]))

    return all_pts.astype(np.float32), np.asarray(tris, dtype=np.uint32)


def _slice_triangles_y(pts_xy: np.ndarray, faces: np.ndarray, y_cuts: list[float]) -> tuple[np.ndarray, np.ndarray]:
    """Cleanly slices 2D triangles along horizontal Y cut lines so tall banners/ivy bend smoothly in wind."""
    verts = pts_xy.tolist()
    cur_faces = faces.tolist()

    for yc in y_cuts:
        next_faces: list[list[int]] = []
        edge_cache: dict[tuple[int, int], int] = {}

        def get_cut_vert(i0: int, i1: int) -> int:
            key = (i0, i1) if i0 < i1 else (i1, i0)
            if key in edge_cache:
                return edge_cache[key]
            x0, y0 = verts[i0]
            x1, y1 = verts[i1]
            t = (yc - y0) / ((y1 - y0) + 1e-12)
            idx = len(verts)
            verts.append([x0 + t * (x1 - x0), yc])
            edge_cache[key] = idx
            return idx

        for f in cur_faces:
            ys = [verts[i][1] for i in f]
            above = [i for i in range(3) if ys[i] > yc + 1e-5]
            below = [i for i in range(3) if ys[i] < yc - 1e-5]
            if not above or not below:
                next_faces.append(f)
                continue
            # Rotate triangle so single vertex on one side is index 0
            if len(above) == 1 and len(below) == 2:
                solo = above[0]
            elif len(below) == 1 and len(above) == 2:
                solo = below[0]
            else:
                # One vertex lies directly on yc -> split opposite edge into 2 triangles
                on_i = [i for i in range(3) if i not in above and i not in below][0]
                v_on = f[on_i]
                v_a = f[(on_i + 1) % 3]
                v_b = f[(on_i + 2) % 3]
                vm = get_cut_vert(v_a, v_b)
                next_faces.append([v_on, v_a, vm])
                next_faces.append([v_on, vm, v_b])
                continue
            v0 = f[solo]
            v1 = f[(solo + 1) % 3]
            v2 = f[(solo + 2) % 3]
            m01 = get_cut_vert(v0, v1)
            m02 = get_cut_vert(v0, v2)
            next_faces.append([v0, m01, m02])
            next_faces.append([m01, v1, v2])
            next_faces.append([m01, v2, m02])
        cur_faces = next_faces

    return np.asarray(verts, dtype=np.float32), np.asarray(cur_faces, dtype=np.uint32)


def build_contour_extruded_kit(
    comp: dict,
    out_path: Path,
    target_w: float | None,
    target_h: float,
    thickness: float,
    contour_tol_px: float,
    preset: str,
    emissive: str = "none",
    pivot_y: float = 0.0,
    pivot_x: float = 0.5,
    wind_slices_y: int = 0,
    pleat_amp: float = 0.0,
    ivy_curve: float = 0.0,
    double_sided: bool = False,
    normal_strength: float = 2.7,
    albedo_max_dim: int = 1024,
    min_loop_px: float = 18.0,
    preview_name: str | None = None,
) -> tuple[int, float]:
    """
    Exact Watertight 2D Contour-Extruded 3D Architectural & Botanical Relief Sculptor:
      - Extracts outer + inner pierced hole contours from the full-res segmented mask.
      - Simplifies smoothly with Douglas-Peucker for razor-sharp Gothic/classical silhouettes.
      - Triangulates 100% water-tightly using David Eberly ear-clipping with hole bridging (zero missing wedges!).
      - Optional horizontal Y-plane slicing for silky-smooth GPU wind-bending on banners & ivy.
    """
    mask = keep_largest_component(comp["mask"].astype(bool))
    rgb = comp["rgb"].astype(np.uint8)
    h_px, w_px = mask.shape
    aspect = w_px / max(1, h_px)
    actual_w = target_w if target_w is not None else (target_h * aspect)

    dil_rgb = dilate_foreground_rgb(rgb, mask)
    tex_h = min(albedo_max_dim, max(512, h_px))
    tex_w = max(256, min(albedo_max_dim, int(round(tex_h * aspect))))
    tex_img = Image.fromarray(dil_rgb, mode="RGB").resize((tex_w, tex_h), Image.Resampling.LANCZOS)
    atlas = np.asarray(tex_img, dtype=np.uint8)

    # Pad mask by 2 px so border-touching contours close cleanly
    pad = 2
    mask_pad = np.pad(mask.astype(np.float32), pad, mode="constant", constant_values=0.0)
    raw_contours = measure.find_contours(mask_pad, 0.5)

    # Convert (row, col) -> 3D-oriented 2D space (x_px, h_px - 1 - y_px) so +Y is UP!
    parsed_loops: list[tuple[float, np.ndarray]] = []
    for c in raw_contours:
        c = c - pad
        diffs = np.diff(c, axis=0)
        perim = float(np.linalg.norm(diffs, axis=1).sum())
        if perim < min_loop_px or len(c) < 6:
            continue
        simp = measure.approximate_polygon(c, tolerance=contour_tol_px)
        if len(simp) > 2 and np.linalg.norm(simp[0] - simp[-1]) < 1e-3:
            simp = simp[:-1]
        xy = np.stack([np.clip(simp[:, 1], 0.0, w_px - 1.0), np.clip(h_px - 1.0 - simp[:, 0], 0.0, h_px - 1.0)], axis=-1)
        xy = _clean_ring(xy, eps=0.5)
        if len(xy) >= 3:
            area = abs(_poly_signed_area(xy))
            if area > 20.0:
                parsed_loops.append((area, xy))

    assert parsed_loops, f"No valid contours extracted for {out_path.name}"
    parsed_loops.sort(key=lambda item: item[0], reverse=True)

    outer_loop = parsed_loops[0][1]
    if _poly_signed_area(outer_loop) < 0:
        outer_loop = outer_loop[::-1].copy()

    # Keep genuine holes strictly inside the outer contour
    hole_loops: list[np.ndarray] = []
    for _, h_xy in parsed_loops[1:]:
        if _point_in_poly(float(h_xy[0, 0]), float(h_xy[0, 1]), outer_loop):
            if _poly_signed_area(h_xy) > 0:
                h_xy = h_xy[::-1].copy()
            hole_loops.append(h_xy)

    cap_pts_xy, cap_faces = earclip_polygon_with_holes(outer_loop, hole_loops)

    # Optional horizontal Y-plane slices for silky-smooth vertex wind animation (banners & ivy)
    if wind_slices_y > 1:
        y_cuts = [float(y) for y in np.linspace(h_px * 0.12, h_px * 0.88, wind_slices_y)]
        cap_pts_xy, cap_faces = _slice_triangles_y(cap_pts_xy, cap_faces, y_cuts)

    def xy_to_world_uv(pts_xy: np.ndarray, z_sign: float) -> tuple[np.ndarray, np.ndarray]:
        vx_n = np.clip(pts_xy[:, 0] / max(w_px - 1.0, 1.0), 0.0, 1.0)
        vy_n = np.clip(pts_xy[:, 1] / max(h_px - 1.0, 1.0), 0.0, 1.0)
        xm = (vx_n - pivot_x) * actual_w
        ym = (vy_n - pivot_y) * target_h
        z_off = np.zeros_like(xm)
        if pleat_amp > 0.0:
            hang = np.clip((0.84 - vy_n) / 0.84, 0.0, 1.0)
            z_off += np.sin((vx_n - 0.5) * math.pi * 6.0) * pleat_amp * hang
        if ivy_curve > 0.0:
            drop = 1.0 - vy_n
            z_off += np.sin(np.clip(drop * math.pi, 0.0, math.pi)) * ivy_curve + 0.04
        zm = z_off + z_sign * (thickness * 0.5)
        v3 = np.stack([xm, ym, zm], axis=-1).astype(np.float32)
        uv = np.stack([np.clip(vx_n, 0.003, 0.997), np.clip(1.0 - vy_n, 0.003, 0.997)], axis=-1).astype(np.float32)
        return v3, uv

    n_cap = len(cap_pts_xy)
    verts_f, uvs_cap = xy_to_world_uv(cap_pts_xy, +1.0)
    verts_b, _ = xy_to_world_uv(cap_pts_xy, -1.0)

    all_verts = [verts_f, verts_b]
    all_uvs = [uvs_cap, uvs_cap]
    all_faces = [cap_faces.astype(np.uint32), (cap_faces[:, [0, 2, 1]] + n_cap).astype(np.uint32)]

    # Extrude crisp outward-normal side walls around outer loop (CCW) and every inner hole (CW)!
    # Because outer is CCW and holes are CW in 3D (+X right, +Y up):
    # edge (p0 -> p1) ALWAYS has its interior on the LEFT and exterior on the RIGHT -> (f0, b0, b1) + (f0, b1, f1) is ALWAYS outward!
    if thickness >= 0.05:
        side_verts_list: list[np.ndarray] = []
        side_uvs_list: list[np.ndarray] = []
        side_faces_list: list[list[int]] = []
        cursor = 2 * n_cap

        for loop_xy in [outer_loop] + hole_loops:
            vf_lp, _ = xy_to_world_uv(loop_xy.astype(np.float32), +1.0)
            vb_lp, _ = xy_to_world_uv(loop_xy.astype(np.float32), -1.0)
            m = len(loop_xy)
            # Inset rim UV 5 px strictly inside the painted interior so top handrails & arch soffits never sample dark border ink!
            inset_pts = loop_xy.astype(np.float32).copy()
            for k in range(m):
                p_prev = loop_xy[(k - 1) % m]
                p_curr = loop_xy[k]
                p_next = loop_xy[(k + 1) % m]
                t1 = p_curr - p_prev
                t2 = p_next - p_curr
                t1 = t1 / max(float(np.linalg.norm(t1)), 1e-5)
                t2 = t2 / max(float(np.linalg.norm(t2)), 1e-5)
                # Interior lies strictly to the LEFT of CCW outer / CW hole edges -> (-ty, +tx)
                in_n = np.array([-(t1[1] + t2[1]), t1[0] + t2[0]], dtype=np.float32)
                in_len = float(np.linalg.norm(in_n))
                if in_len > 1e-5:
                    in_n /= in_len
                    cand = p_curr + in_n * 5.0
                    inset_pts[k, 0] = np.clip(cand[0], 2.0, w_px - 3.0)
                    inset_pts[k, 1] = np.clip(cand[1], 2.0, h_px - 3.0)
            _, uv_lp = xy_to_world_uv(inset_pts, 0.0)

            f_base = cursor
            b_base = cursor + m
            side_verts_list.append(vf_lp)
            side_verts_list.append(vb_lp)
            side_uvs_list.append(uv_lp)
            side_uvs_list.append(uv_lp)
            for k in range(m):
                kn = (k + 1) % m
                f0, f1 = f_base + k, f_base + kn
                b0, b1 = b_base + k, b_base + kn
                side_faces_list.append([f0, b0, b1])
                side_faces_list.append([f0, b1, f1])
            cursor += 2 * m

        if side_faces_list:
            all_verts.append(np.vstack(side_verts_list))
            all_uvs.append(np.vstack(side_uvs_list))
            all_faces.append(np.asarray(side_faces_list, dtype=np.uint32))

    verts = np.vstack(all_verts).astype(np.float32)
    uvs = np.vstack(all_uvs).astype(np.float32)
    faces = np.vstack(all_faces).astype(np.uint32)
    normals = compute_vertex_normals(verts, faces)

    pbr = bake_env_pbr_maps(
        atlas,
        preset=preset,
        emissive_kind=emissive,
        normal_strength=normal_strength,
        albedo_max_dim=albedo_max_dim,
    )
    kb = write_glb(out_path, verts, normals, uvs, faces, pbr, double_sided=double_sided)
    if preview_name:
        render_turntable_preview(QA_DIR / preview_name, verts, uvs, faces, pbr["atlas_rgb"], out_path.name)
    return int(len(faces)), kb


def build_axial_revolution_kit(
    comp: dict,
    out_path: Path,
    target_h: float,
    mode: str,
    n_rings: int,
    n_segs: int,
    preset: str,
    emissive: str = "none",
    crop_top_frac: float = 0.0,
    normal_strength: float = 2.6,
    preview_name: str | None = None,
) -> tuple[int, float]:
    mask = comp["mask"].astype(bool)
    rgb = comp["rgb"].astype(np.uint8)
    h_px, w_px = mask.shape

    if crop_top_frac > 0.0:
        cut_y = int(round(h_px * crop_top_frac))
        mask = mask[cut_y:, :]
        rgb = rgb[cut_y:, :, :]
        h_px, w_px = mask.shape

    aspect = w_px / max(1, h_px)
    max_w_m = target_h * aspect
    dil_rgb = dilate_foreground_rgb(rgb, mask)
    tex_h = min(1024, max(512, h_px))
    tex_w = max(256, min(768, int(round(tex_h * aspect))))
    atlas = np.asarray(
        Image.fromarray(dil_rgb, mode="RGB").resize((tex_w, tex_h), Image.Resampling.LANCZOS),
        dtype=np.uint8,
    )

    row_r = np.zeros(h_px, dtype=np.float32)
    row_ul = np.full(h_px, 0.45, dtype=np.float32)
    row_ur = np.full(h_px, 0.55, dtype=np.float32)
    for r in range(h_px):
        xs = np.where(mask[r])[0]
        if len(xs) >= 2:
            x0, x1 = float(xs.min()), float(xs.max())
            span = max(2.0, x1 - x0)
            row_r[r] = (span * 0.5 / max(1, w_px)) * max_w_m
            pad_u = min(3.0, span * 0.06)
            row_ul[r] = np.clip((x0 + pad_u) / max(1, w_px - 1), 0.005, 0.990)
            row_ur[r] = np.clip((x1 - pad_u) / max(1, w_px - 1), row_ul[r] + 0.005, 0.995)

    row_r_s = ndimage.gaussian_filter1d(row_r, sigma=1.8 if mode == "pillar" else 2.5)
    luma_atlas = (0.2126 * atlas[..., 0] + 0.7152 * atlas[..., 1] + 0.0722 * atlas[..., 2]) / 255.0

    ys_t = np.linspace(0.0, 1.0, n_rings, dtype=np.float32)
    thetas = np.linspace(0.0, 2.0 * math.pi, n_segs + 1, dtype=np.float32)

    verts_list: list[list[float]] = []
    uvs_list: list[list[float]] = []

    for ri, t in enumerate(ys_t):
        y_m = float(t * target_h)
        src_r = int(np.clip(round((1.0 - t) * (h_px - 1)), 0, h_px - 1))
        base_r = max(0.03, float(row_r_s[src_r]))
        ul = float(row_ul[src_r])
        ur = float(row_ur[src_r])
        v_uv = float(np.clip(1.0 - t, 0.004, 0.996))
        v_idx = int(np.clip(round(v_uv * (tex_h - 1)), 0, tex_h - 1))

        if mode == "pillar":
            if t < 0.095 or (0.71 <= t <= 0.795):
                p_exp = 5.5
                sq_scale = 0.96
            else:
                p_exp = 2.0
                sq_scale = 1.0
        else:
            if t < 0.055:
                p_exp = 5.5
                sq_scale = 0.96
            else:
                p_exp = 2.0
                sq_scale = 1.0

        for si, th in enumerate(thetas):
            phase = ((th / math.pi) + 0.5) % 2.0
            tri = abs(phase - 1.0)
            u_uv = float(np.clip(ul + tri * (ur - ul), 0.004, 0.996))
            u_idx = int(np.clip(round(u_uv * (tex_w - 1)), 0, tex_w - 1))
            lum_val = float(luma_atlas[v_idx, u_idx])

            c_th = math.cos(float(th))
            s_th = math.sin(float(th))
            if p_exp > 2.05:
                denom = (abs(c_th) ** p_exp + abs(s_th) ** p_exp) ** (1.0 / p_exp)
                rad = (base_r * sq_scale) / max(denom, 1e-4)
            else:
                rad = base_r

            if mode == "pillar":
                if 0.14 < t < 0.58:
                    flute = math.cos(16.0 * float(th))
                    rad *= 1.0 + 0.036 * flute
                elif 0.58 <= t < 0.72:
                    rad *= 1.0 + (lum_val - 0.45) * 0.09
                elif t >= 0.80:
                    rad *= 1.0 + 0.025 * math.cos(12.0 * float(th)) + (lum_val - 0.42) * 0.05
            else:
                if 0.12 < t < 0.27:
                    rad *= 1.0 + 0.032 * math.cos(16.0 * float(th))
                elif t >= 0.30:
                    ruffle = (
                        0.095 * math.sin(5.0 * float(th) + t * 18.0)
                        + 0.060 * math.cos(3.0 * float(th) - t * 26.0)
                        + 0.040 * math.sin(7.0 * float(th) + t * 11.0)
                    )
                    tip_fade = math.sin(min(1.0, (1.0 - t) / 0.14) * math.pi * 0.5) if t > 0.86 else 1.0
                    rad *= 1.0 + ruffle * tip_fade

            if ri == n_rings - 1 and mode == "cypress":
                rad = 0.015

            verts_list.append([rad * s_th, y_m, rad * c_th])
            uvs_list.append([u_uv, v_uv])

    stride = n_segs + 1
    faces_list: list[list[int]] = []
    for ri in range(n_rings - 1):
        for si in range(n_segs):
            a = ri * stride + si
            b = ri * stride + (si + 1)
            c = (ri + 1) * stride + si
            d = (ri + 1) * stride + (si + 1)
            faces_list.append([a, b, d])
            faces_list.append([a, d, c])

    bot_center_idx = len(verts_list)
    verts_list.append([0.0, 0.0, 0.0])
    uvs_list.append([0.5, 0.99])
    for si in range(n_segs):
        faces_list.append([bot_center_idx, si + 1, si])

    top_center_idx = len(verts_list)
    top_y = target_h + (0.08 if mode == "pillar" else 0.03)
    verts_list.append([0.0, top_y, 0.0])
    uvs_list.append([0.5, 0.05 if mode == "pillar" else 0.015])
    top_ring_start = (n_rings - 1) * stride
    for si in range(n_segs):
        faces_list.append([top_center_idx, top_ring_start + si, top_ring_start + si + 1])

    verts = np.array(verts_list, dtype=np.float32)
    uvs = np.array(uvs_list, dtype=np.float32)
    faces = np.array(faces_list, dtype=np.uint32)
    normals = compute_vertex_normals(verts, faces)

    pbr = bake_env_pbr_maps(
        atlas,
        preset=preset,
        emissive_kind=emissive,
        normal_strength=normal_strength,
        albedo_max_dim=1024,
    )
    kb = write_glb(out_path, verts, normals, uvs, faces, pbr, double_sided=False)
    if preview_name:
        render_turntable_preview(QA_DIR / preview_name, verts, uvs, faces, pbr["atlas_rgb"], out_path.name)
    return int(len(faces)), kb


def build_multiview_statue(
    comp_f: dict,
    comp_s: dict,
    comp_b: dict,
    out_path: Path,
    target_h: float = 4.65,
    grid_h: int = 84,
    step_size: int = 3,
    flip_side_x: bool = True,
    preview_name: str | None = None,
) -> tuple[int, float]:
    aspect_fb = comp_f["mask"].shape[1] / max(comp_f["mask"].shape[0], 1)
    H_grid = grid_h
    W_grid = int(round(H_grid * aspect_fb))
    statue_w = target_h * aspect_fb

    def resize_pair(comp: dict, w_out: int, h_out: int, flip_x: bool = False):
        m = comp["mask"].astype(np.uint8) * 255
        r = comp["rgb"].astype(np.uint8)
        if flip_x:
            m = m[:, ::-1]
            r = r[:, ::-1, :]
        r_dil = dilate_foreground_rgb(r, m > 127)
        m_img = np.asarray(Image.fromarray(m, mode="L").resize((w_out, h_out), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
        r_img = np.asarray(Image.fromarray(r_dil, mode="RGB").resize((w_out, h_out), Image.Resampling.LANCZOS), dtype=np.uint8)
        return m_img > 0.44, r_img

    mask_f, rgb_f = resize_pair(comp_f, W_grid, H_grid, flip_x=False)
    mask_b, rgb_b = resize_pair(comp_b, W_grid, H_grid, flip_x=True)

    mask_xy = ndimage.binary_closing(mask_f | mask_b, iterations=1)
    mask_xy = mask_xy & ndimage.binary_dilation(mask_xy[:, ::-1], iterations=2)
    mask_xy = keep_largest_component(mask_xy)
    edt_xy = ndimage.distance_transform_edt(mask_xy).astype(np.float32)

    aspect_s = comp_s["mask"].shape[1] / max(comp_s["mask"].shape[0], 1)
    D_grid = max(36, int(round(H_grid * aspect_s)))
    mask_s, _ = resize_pair(comp_s, D_grid, H_grid, flip_x=flip_side_x)

    vox_m = target_h / H_grid
    side_z_front = np.zeros(H_grid, dtype=np.float32)
    side_z_back = np.zeros(H_grid, dtype=np.float32)
    for r in range(H_grid):
        xs = np.where(mask_s[r])[0]
        if len(xs) > 2:
            side_z_front[r] = xs.max() - D_grid * 0.5
            side_z_back[r] = xs.min() - D_grid * 0.5
        else:
            side_z_front[r] = 4.0
            side_z_back[r] = -4.0

    side_z_front = ndimage.gaussian_filter1d(side_z_front, sigma=1.4)
    side_z_back = ndimage.gaussian_filter1d(side_z_back, sigma=1.4)
    side_z_mid = (side_z_front + side_z_back) * 0.5
    side_z_half = np.maximum((side_z_front - side_z_back) * 0.5, 2.2)

    luma_f = ndimage.gaussian_filter((0.2126 * rgb_f[..., 0] + 0.7152 * rgb_f[..., 1] + 0.0722 * rgb_f[..., 2]) / 255.0, sigma=1.2)
    luma_b = ndimage.gaussian_filter((0.2126 * rgb_b[..., 0] + 0.7152 * rgb_b[..., 1] + 0.0722 * rgb_b[..., 2]) / 255.0, sigma=1.2)
    relief_f = (luma_f - 0.46) * 1.9 * np.clip(edt_xy / 2.8, 0.0, 1.0)
    relief_b = (luma_b - 0.46) * 1.9 * np.clip(edt_xy / 2.8, 0.0, 1.0)

    xs_grid = np.arange(W_grid, dtype=np.float32) - (W_grid - 1) * 0.5
    ys_norm = 1.0 - np.arange(H_grid, dtype=np.float32) / max(H_grid - 1, 1)
    is_pedestal = (ys_norm < 0.145)[:, None]
    core_w = np.where(ys_norm < 0.16, 0.48, 0.22) * W_grid
    in_core = np.exp(-np.power(np.abs(xs_grid)[None, :] / np.maximum(core_w[:, None], 4.5), 3.0))
    is_wing = (1.0 - in_core) * (ys_norm[:, None] > 0.18).astype(np.float32)

    edt_round = np.power(np.maximum(edt_xy, 0.0), 0.70) * 1.38
    core_depth_cap = side_z_half[:, None] * np.sqrt(
        np.clip(edt_xy / np.maximum(edt_xy.max(axis=1, keepdims=True) * 0.72, 1.0), 0.0, 1.0)
    )
    ped_half_w = np.maximum(W_grid * 0.34, 1.0)
    ped_x_profile = np.clip(1.0 - np.power(np.abs(xs_grid)[None, :] / ped_half_w, 4.0), 0.18, 1.0)
    ped_depth = side_z_half[:, None] * np.sqrt(ped_x_profile) * 0.92

    body_half_thick = np.maximum(
        1.2,
        edt_round * (1.0 - 0.65 * in_core) + np.minimum(edt_round * 1.32, core_depth_cap) * (0.65 * in_core),
    )
    half_thick_base = np.where(
        mask_xy,
        np.where(is_pedestal, np.maximum(ped_depth, 2.3), body_half_thick),
        -2.0,
    )
    wing_sweep = -is_wing * (np.abs(xs_grid)[None, :] / max(W_grid * 0.5, 1.0)) * (D_grid * 0.34)
    z_center = np.where(is_pedestal, 0.0, side_z_mid[:, None] * in_core * 0.55 + wing_sweep)

    z_front_surf = np.where(mask_xy, z_center + half_thick_base + relief_f, -99.0)
    z_back_surf = np.where(mask_xy, z_center - half_thick_base - relief_b, 99.0)

    pad_xy, pad_z = 4, 5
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
    vol = ndimage.gaussian_filter(vol, sigma=(0.78, 0.78, 0.70))

    verts_v, faces, _, _ = measure.marching_cubes(vol, level=0.0, step_size=step_size)
    verts_v, faces = filter_small_mesh_islands(verts_v, faces, min_faces=50)
    verts_v = taubin_smooth(verts_v, faces, iterations=3, lam=0.40, mu=-0.42)

    vy_norm = 1.0 - np.clip((verts_v[:, 0] - pad_xy) / max(H_grid - 1, 1), 0.0, 1.0)
    vx_norm = np.clip((verts_v[:, 1] - pad_xy) / max(W_grid - 1, 1), 0.0, 1.0)
    z_m = (verts_v[:, 2] - max_z_ext) * vox_m
    x_m = (vx_norm - 0.5) * statue_w
    y_m = vy_norm * target_h
    y_m -= y_m.min()

    verts = np.stack([x_m, y_m, z_m], axis=-1).astype(np.float32)
    faces = faces[:, [0, 2, 1]].astype(np.uint32)
    normals = compute_vertex_normals(verts, faces)

    atlas_h, atlas_half_w = 1024, 512
    front_pil = Image.fromarray(
        dilate_foreground_rgb(comp_f["rgb"].astype(np.uint8), comp_f["mask"].astype(bool)), mode="RGB"
    ).resize((atlas_half_w, atlas_h), Image.Resampling.LANCZOS)
    back_pil = Image.fromarray(
        dilate_foreground_rgb(comp_b["rgb"].astype(np.uint8)[:, ::-1, :], comp_b["mask"].astype(bool)[:, ::-1]),
        mode="RGB",
    ).resize((atlas_half_w, atlas_h), Image.Resampling.LANCZOS)

    atlas = np.zeros((atlas_h, atlas_half_w * 2, 3), dtype=np.uint8)
    atlas[:, :atlas_half_w, :] = np.asarray(front_pil)
    atlas[:, atlas_half_w:, :] = np.asarray(back_pil)

    fn = normals[faces].mean(axis=1)
    is_front = fn[:, 2] >= 0.0
    u_raw = np.clip(vx_norm, 0.004, 0.996)
    v_raw = np.clip(1.0 - vy_norm, 0.004, 0.996)
    uv_f = np.stack([u_raw * 0.492 + 0.004, v_raw], axis=-1)
    uv_b = np.stack([0.504 + u_raw * 0.492, v_raw], axis=-1)

    v_all = np.vstack([verts, verts]).astype(np.float32)
    n_all = np.vstack([normals, normals]).astype(np.float32)
    uv_all = np.vstack([uv_f, uv_b]).astype(np.float32)
    faces_all = np.vstack([faces[is_front], faces[~is_front] + len(verts)]).astype(np.uint32)

    used = np.unique(faces_all)
    remap = np.zeros(len(v_all), dtype=np.uint32)
    remap[used] = np.arange(len(used), dtype=np.uint32)
    v_all, n_all, uv_all, faces_all = v_all[used], n_all[used], uv_all[used], remap[faces_all]

    pbr = bake_env_pbr_maps(atlas, preset="marble_statue", emissive_kind="none", normal_strength=2.8, albedo_max_dim=1024)
    kb = write_glb(out_path, v_all, n_all, uv_all, faces_all, pbr, double_sided=False)
    if preview_name:
        render_turntable_preview(QA_DIR / preview_name, v_all, uv_all, faces_all, pbr["atlas_rgb"], out_path.name)
    return int(len(faces_all)), kb


# =============================================================================
# 5. MAIN ENTRYPOINT & BUDGET ASSERTION
# =============================================================================

def main() -> None:
    parser = argparse.ArgumentParser(description="Build all 10 Aethergard v3.0 sculpted PBR environment GLBs.")
    parser.add_argument("--inspect-only", action="store_true", help="Only segment sheets and write numbered box overlays.")
    args = parser.parse_args()

    QA_DIR.mkdir(parents=True, exist_ok=True)

    arch_u8 = np.asarray(Image.open(SHEET_ARCH).convert("RGB"), dtype=np.uint8)
    arch_comps, _ = segment_components(arch_u8.astype(np.float32), threshold=17.0, min_px=2500, fill_all_holes=False, max_tiny_hole=35, close_iters=1)
    draw_inspect_overlay(arch_u8, arch_comps, QA_DIR / "inspect_architecture.png")

    flora_u8 = np.asarray(Image.open(SHEET_FLORA).convert("RGB"), dtype=np.uint8)
    flora_comps, _ = segment_components(flora_u8.astype(np.float32), threshold=16.5, min_px=2000, fill_all_holes=False, max_tiny_hole=25, close_iters=1)
    draw_inspect_overlay(flora_u8, flora_comps, QA_DIR / "inspect_flora_heraldry.png")

    statue_u8 = np.asarray(Image.open(SHEET_STATUE).convert("RGB"), dtype=np.uint8)
    statue_comps, _ = segment_components(statue_u8.astype(np.float32), threshold=16.0, min_px=3000, fill_all_holes=True, close_iters=2)
    draw_inspect_overlay(statue_u8, statue_comps, QA_DIR / "inspect_statue.png")

    print(f"[EnvForge] Detected counts -> arch={len(arch_comps)}, flora={len(flora_comps)}, statue={len(statue_comps)}")
    if args.inspect_only:
        return

    assert len(arch_comps) == 4, f"Expected 4 arch components, got {len(arch_comps)}"
    assert len(flora_comps) == 5, f"Expected 5 flora/heraldry components, got {len(flora_comps)}"
    assert len(statue_comps) == 3, f"Expected 3 statue turnaround views, got {len(statue_comps)}"

    report: list[tuple[str, int, int, float]] = []

    # 1. Pointed Gothic Cloister Archway Bay (watertight exact contour extrusion 5.2m x 5.2m x 0.92m!)
    tris, kb = build_contour_extruded_kit(
        arch_comps[0],
        MODELS_OUT / "env_gothic_arch.glb",
        target_w=5.2,
        target_h=5.2,
        thickness=0.92,
        contour_tol_px=3.0,
        preset="limestone",
        emissive="none",
        pivot_y=0.0,
        normal_strength=2.9,
        preview_name="qa_env_gothic_arch.png",
    )
    report.append(("env_gothic_arch.glb", tris, 38, kb))

    # 2. Fluted Gothic Brazier Pillar (360° Axial Revolution + 16 Flutes + Glowing Ember Bowl)
    tris, kb = build_axial_revolution_kit(
        arch_comps[1],
        MODELS_OUT / "env_brazier_pillar.glb",
        target_h=6.85,
        mode="pillar",
        n_rings=22,
        n_segs=20,
        preset="brazier_pillar",
        emissive="brazier_top",
        crop_top_frac=0.11,
        normal_strength=2.8,
        preview_name="qa_env_brazier_pillar.png",
    )
    report.append(("env_brazier_pillar.glb", tris, 8, kb))  # 4 pillars x 2 (main + shadow)

    # 3. Carved Classical Stone Balustrade (watertight exact 7-hole contour extrusion 4.4m x 1.24m!)
    tris, kb = build_contour_extruded_kit(
        arch_comps[2],
        MODELS_OUT / "env_balustrade.glb",
        target_w=4.4,
        target_h=1.24,
        thickness=0.46,
        contour_tol_px=4.0,
        preset="limestone",
        emissive="none",
        pivot_y=0.0,
        normal_strength=2.7,
        albedo_max_dim=768,
        min_loop_px=24.0,
        preview_name="qa_env_balustrade.png",
    )
    report.append(("env_balustrade.glb", tris, 30, kb))

    # 4. Soaring Gothic Flying-Buttress Cathedral Spire (36m tall x 5.6m thick distant horizon monument!)
    tris, kb = build_contour_extruded_kit(
        arch_comps[3],
        MODELS_OUT / "env_cathedral_spire.glb",
        target_w=None,
        target_h=36.0,
        thickness=5.6,
        contour_tol_px=3.8,
        preset="limestone",
        emissive="amber",
        pivot_y=0.0,
        normal_strength=2.6,
        min_loop_px=26.0,
        preview_name="qa_env_cathedral_spire.png",
    )
    report.append(("env_cathedral_spire.glb", tris, 11, kb))

    # 5. Mediterranean Italian Cypress in Carved Fluted Sandstone Urn (360° Axial Revolution + Bough Ruffle!)
    tris, kb = build_axial_revolution_kit(
        flora_comps[0],
        MODELS_OUT / "env_cypress_urn.glb",
        target_h=5.8,
        mode="cypress",
        n_rings=16,
        n_segs=12,
        preset="cypress_urn",
        emissive="none",
        crop_top_frac=0.0,
        normal_strength=2.5,
        preview_name="qa_env_cypress_urn.png",
    )
    report.append(("env_cypress_urn.glb", tris, 16, kb))

    # 6. Cascading Emerald Ivy Vine Garland (watertight lacy ivy with smooth wind-bend slices!)
    tris, kb = build_contour_extruded_kit(
        flora_comps[1],
        MODELS_OUT / "env_ivy_drape.glb",
        target_w=3.2,
        target_h=3.2,
        thickness=0.04,
        contour_tol_px=10.5,
        preset="ivy_foliage",
        emissive="none",
        pivot_y=1.0,
        wind_slices_y=3,
        ivy_curve=0.14,
        double_sided=True,
        normal_strength=2.3,
        albedo_max_dim=768,
        min_loop_px=55.0,
        preview_name="qa_env_ivy_drape.png",
    )
    report.append(("env_ivy_drape.glb", tris, 20, kb))

    # 7. Sapphire & Gold Vanguard Heraldic Banner (razor-sharp crossbar + silky wind-bend cloth!)
    tris, kb = build_contour_extruded_kit(
        flora_comps[2],
        MODELS_OUT / "env_banner_ally.glb",
        target_w=None,
        target_h=4.6,
        thickness=0.04,
        contour_tol_px=3.6,
        preset="banner_heraldry",
        emissive="none",
        pivot_y=0.84,
        wind_slices_y=7,
        pleat_amp=0.045,
        double_sided=True,
        normal_strength=2.7,
        albedo_max_dim=768,
        min_loop_px=32.0,
        preview_name="qa_env_banner_ally.png",
    )
    report.append(("env_banner_ally.glb", tris, 4, kb))

    # 8. Crimson & Gold Dominion Heraldic Banner (razor-sharp crossbar + silky wind-bend cloth!)
    tris, kb = build_contour_extruded_kit(
        flora_comps[3],
        MODELS_OUT / "env_banner_enemy.glb",
        target_w=None,
        target_h=4.6,
        thickness=0.04,
        contour_tol_px=3.6,
        preset="banner_heraldry",
        emissive="none",
        pivot_y=0.84,
        wind_slices_y=7,
        pleat_amp=0.045,
        double_sided=True,
        normal_strength=2.7,
        albedo_max_dim=768,
        min_loop_px=32.0,
        preview_name="qa_env_banner_enemy.png",
    )
    report.append(("env_banner_enemy.glb", tris, 4, kb))

    # 9. Wrought-Iron & Glowing Amber Wall Sconce Lantern (watertight scrolled iron bracket + glowing glass!)
    tris, kb = build_contour_extruded_kit(
        flora_comps[4],
        MODELS_OUT / "env_wall_sconce.glb",
        target_w=None,
        target_h=1.28,
        thickness=0.20,
        contour_tol_px=4.8,
        preset="iron_sconce",
        emissive="amber",
        pivot_y=0.55,
        pivot_x=0.05,
        normal_strength=2.6,
        albedo_max_dim=512,
        min_loop_px=30.0,
        preview_name="qa_env_wall_sconce.png",
    )
    report.append(("env_wall_sconce.glb", tris, 10, kb))

    # 10. Winged Sun-Guardian Marble & Gold Statue (Full 3-View Multi-View SDF Sculpt!)
    tris, kb = build_multiview_statue(
        statue_comps[0],
        statue_comps[1],
        statue_comps[2],
        MODELS_OUT / "env_guardian_statue.glb",
        target_h=4.65,
        grid_h=78,
        step_size=3,
        flip_side_x=True,
        preview_name="qa_env_guardian_statue.png",
    )
    report.append(("env_guardian_statue.glb", tris, 4, kb))

    print("\n" + "=" * 80)
    print(f"{'GLB Asset':26s} | {'Tris/Inst':>9s} | {'Est Inst':>8s} | {'Total Tris':>10s} | {'Size KB':>8s}")
    print("-" * 80)
    total_tris = 0
    total_kb = 0.0
    for name, t, inst, kb in report:
        tot = t * inst
        total_tris += tot
        total_kb += kb
        print(f"{name:26s} | {t:9,d} | {inst:8d} | {tot:10,d} | {kb:8.1f}")
    print("-" * 80)
    print(f"{'TOTAL (10 Kits)':26s} | {'':9s} | {sum(r[2] for r in report):8d} | {total_tris:10,d} | {total_kb/1024:.2f} MB")
    print("=" * 80)

    assert total_tris <= 66000, f"Total estimated instanced triangles ({total_tris:,}) exceeds 66,000 budget!"


if __name__ == "__main__":
    main()
