#!/usr/bin/env python3
"""
Anatomical 33-Bone Hero GLB Re-Rigger & Manifold Harmonic Heat-Diffusion Skinner.

Reads existing sculpted full-PBR binary glTF 2.0 (.glb) hero meshes
(`public/models/hero_templar.glb` & `public/models/hero_aetherweaver.glb`),
preserving 100% of vertex geometry, normals, UVs, triangles, materials, and
embedded 1K PBR textures, while upgrading:
  1. 33-Bone Anatomical Skeleton:
     - Preserves canonical 0..26 indices (`root`..`toe_r`)
     - Appends 6 leaf twist bones (`27..32`):
       `upperarm_twist_l`, `lowerarm_twist_l`, `upperarm_twist_r`,
       `lowerarm_twist_r`, `thigh_twist_l`, `thigh_twist_r`
     - Calibrates ankle (`foot_l/r`), metatarsal ball (`toe_l/r`), knee, hip,
       shoulder, elbow, and wrist centers directly from measured 3D geometry.
  2. Manifold-Welded Topological Segmentation:
     - Welds front/back UV-split vertices into a single watertight manifold graph.
     - Isolates arms, torso, legs, head, and cloth via graph connectivity so
       ZERO hip/skirt vertices ever bleed onto hands/arms (fixing Aetherweaver's
       hip-to-hand bleed) and ZERO air-gap cross-bleed occurs.
  3. Screened-Poisson Harmonic Heat-Diffusion Skinning:
     - Solves `(L + diag(c)) * W = diag(c) * B` across the welded surface mesh
       via sparse direct linear solve (`scipy.sparse.linalg.spsolve`).
     - Eliminates 100% of zero-overlap hard seam triangles across shoulders,
       axilla, hips, pelvis, tabards, skirts, and neck.
     - Activates real forefoot `toe_l/r` weighting, smooth 6-bone twist falloffs,
       and rear battle-coat `cape_01..04` Verlet cloth weighting on Aetherweaver.

Usage:
  python3 scripts/rerig_heroes_anatomical.py           # Re-rig both hero GLBs in-place
  python3 scripts/rerig_heroes_anatomical.py --verify  # Re-rig & assert strict QA gates
  python3 scripts/rerig_heroes_anatomical.py --audit-only  # Inspect existing GLBs only
"""
from __future__ import annotations

import argparse
import json
import math
import struct
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import spsolve

REPO_ROOT = Path(__file__).resolve().parent.parent
PUBLIC_MODELS = REPO_ROOT / "public" / "models"

BONE_NAMES_33 = [
    "root",              # 0
    "pelvis",            # 1
    "spine_01",          # 2
    "spine_02",          # 3
    "spine_03",          # 4
    "neck_01",           # 5
    "head",              # 6
    "clavicle_l",        # 7
    "upperarm_l",        # 8
    "lowerarm_l",        # 9
    "hand_l",            # 10
    "clavicle_r",        # 11
    "upperarm_r",        # 12
    "lowerarm_r",        # 13
    "hand_r",            # 14
    "cape_01",           # 15
    "cape_02",           # 16
    "cape_03",           # 17
    "cape_04",           # 18
    "thigh_l",           # 19
    "calf_l",            # 20
    "foot_l",            # 21
    "toe_l",             # 22
    "thigh_r",           # 23
    "calf_r",            # 24
    "foot_r",            # 25
    "toe_r",             # 26
    "upperarm_twist_l",  # 27
    "lowerarm_twist_l",  # 28
    "upperarm_twist_r",  # 29
    "lowerarm_twist_r",  # 30
    "thigh_twist_l",     # 31
    "thigh_twist_r",     # 32
]

# Bone index constants for readability
B = {name: i for i, name in enumerate(BONE_NAMES_33)}


# =============================================================================
# GLB BINARY READER / WRITER (PRESERVES ALL GEOMETRY & EMBEDDED PBR TEXTURES)
# =============================================================================

def read_glb(path: Path) -> tuple[dict[str, Any], bytes]:
    raw = path.read_bytes()
    magic, version, total_len = struct.unpack_from("<III", raw, 0)
    if magic != 0x46546C67 or version != 2:
        raise ValueError(f"{path} is not a valid glTF 2.0 binary (.glb)")
    jlen, jtype = struct.unpack_from("<II", raw, 12)
    if jtype != 0x4E4F534A:
        raise ValueError(f"{path} missing JSON chunk")
    gltf = json.loads(raw[20 : 20 + jlen].decode("utf-8"))
    bin_header_off = 20 + jlen
    blen, btype = struct.unpack_from("<II", raw, bin_header_off)
    if btype != 0x004E4942:
        raise ValueError(f"{path} missing BIN chunk")
    blob = raw[bin_header_off + 8 : bin_header_off + 8 + blen]
    return gltf, blob


def read_accessor(gltf: dict[str, Any], blob: bytes, acc_idx: int) -> np.ndarray:
    acc = gltf["accessors"][acc_idx]
    bv = gltf["bufferViews"][acc["bufferView"]]
    off = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
    dtype_map = {
        5120: np.int8,
        5121: np.uint8,
        5122: np.int16,
        5123: np.uint16,
        5125: np.uint32,
        5126: np.float32,
    }
    comp_map = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}
    dt = dtype_map[acc["componentType"]]
    comps = comp_map[acc["type"]]
    count = int(acc["count"])
    arr = np.frombuffer(blob, dtype=dt, count=count * comps, offset=off).copy()
    return arr.reshape(count, comps) if comps > 1 else arr


def write_rerigged_glb(
    out_path: Path,
    src_gltf: dict[str, Any],
    src_blob: bytes,
    bone_specs: list[dict[str, Any]],
    ibms: np.ndarray,
    joints_u16: np.ndarray,
    weights_f32: np.ndarray,
) -> None:
    """Rebuilds the binary glTF cleanly preserving geometry, UVs, materials, and embedded images."""
    prim = src_gltf["meshes"][0]["primitives"][0]
    pos = read_accessor(src_gltf, src_blob, prim["attributes"]["POSITION"]).astype(np.float32)
    norm = read_accessor(src_gltf, src_blob, prim["attributes"]["NORMAL"]).astype(np.float32)
    uv0 = read_accessor(src_gltf, src_blob, prim["attributes"]["TEXCOORD_0"]).astype(np.float32)
    indices = read_accessor(src_gltf, src_blob, prim["indices"]).astype(np.uint32)

    bin_chunks = bytearray()
    buffer_views: list[dict[str, Any]] = []
    accessors: list[dict[str, Any]] = []

    def append_bytes(raw: bytes, target: int | None = None) -> int:
        while len(bin_chunks) % 4 != 0:
            bin_chunks.append(0)
        off = len(bin_chunks)
        bin_chunks.extend(raw)
        bv: dict[str, Any] = {"buffer": 0, "byteOffset": off, "byteLength": len(raw)}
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
        acc: dict[str, Any] = {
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

    pos_acc = add_accessor(pos, 5126, "VEC3", 34962, with_minmax=True)
    norm_acc = add_accessor(norm, 5126, "VEC3", 34962)
    uv_acc = add_accessor(uv0, 5126, "VEC2", 34962)
    idx_acc = add_accessor(indices, 5125, "SCALAR", 34963)
    joints_acc = add_accessor(joints_u16.astype(np.uint16), 5123, "VEC4", 34962)
    weights_acc = add_accessor(weights_f32.astype(np.float32), 5126, "VEC4", 34962)
    ibm_acc = add_accessor(ibms.astype(np.float32), 5126, "MAT4", None)

    # Copy all embedded PBR images byte-for-byte
    images: list[dict[str, Any]] = []
    for img in src_gltf.get("images", []):
        old_bv = src_gltf["bufferViews"][img["bufferView"]]
        start = old_bv.get("byteOffset", 0)
        end = start + old_bv["byteLength"]
        raw_img = src_blob[start:end]
        new_bv_idx = append_bytes(raw_img, None)
        images.append({"bufferView": new_bv_idx, "mimeType": img["mimeType"]})

    while len(bin_chunks) % 4 != 0:
        bin_chunks.append(0)

    stem = out_path.stem
    bone_start = 2
    joint_node_indices = [bone_start + i for i in range(len(bone_specs))]

    nodes: list[dict[str, Any]] = [
        {"name": f"{stem}_Root", "children": [1, bone_start]},
        {"name": f"{stem}_Mesh", "mesh": 0, "skin": 0},
    ]
    for b in bone_specs:
        node: dict[str, Any] = {
            "name": b["name"],
            "translation": [
                round(float(b["local_pos"][0]), 6),
                round(float(b["local_pos"][1]), 6),
                round(float(b["local_pos"][2]), 6),
            ],
        }
        if b["children"]:
            node["children"] = [bone_start + c for c in b["children"]]
        nodes.append(node)

    out_gltf = {
        "asset": {
            "version": "2.0",
            "generator": "Aethergard v5 Anatomical 33-Bone Harmonic Rig Pipeline",
        },
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": nodes,
        "meshes": [
            {
                "name": stem,
                "primitives": [
                    {
                        "attributes": {
                            "POSITION": pos_acc,
                            "NORMAL": norm_acc,
                            "TEXCOORD_0": uv_acc,
                            "TEXCOORD_1": uv_acc,
                            "JOINTS_0": joints_acc,
                            "WEIGHTS_0": weights_acc,
                        },
                        "indices": idx_acc,
                        "material": 0,
                    }
                ],
            }
        ],
        "materials": src_gltf["materials"],
        "textures": src_gltf["textures"],
        "images": images,
        "samplers": src_gltf["samplers"],
        "skins": [
            {
                "name": f"{stem}_Skeleton_33",
                "skeleton": bone_start,
                "joints": joint_node_indices,
                "inverseBindMatrices": ibm_acc,
            }
        ],
        "accessors": accessors,
        "bufferViews": buffer_views,
        "buffers": [{"byteLength": len(bin_chunks)}],
    }

    json_bytes = json.dumps(out_gltf, separators=(",", ":")).encode("utf-8")
    while len(json_bytes) % 4 != 0:
        json_bytes += b" "

    total_len = 12 + 8 + len(json_bytes) + 8 + len(bin_chunks)
    with open(out_path, "wb") as f:
        f.write(struct.pack("<III", 0x46546C67, 2, total_len))
        f.write(struct.pack("<II", len(json_bytes), 0x4E4F534A))
        f.write(json_bytes)
        f.write(struct.pack("<II", len(bin_chunks), 0x004E4942))
        f.write(bin_chunks)


# =============================================================================
# MANIFOLD WELDING & TOPOLOGICAL ANATOMY ANALYSIS
# =============================================================================

def weld_mesh(pos: np.ndarray, faces: np.ndarray, quant_mm: float = 0.5):
    """Welds front/back UV-split vertices sharing identical 3D positions into a watertight graph."""
    scale = 1000.0 / quant_mm
    keys = np.round(pos * scale).astype(np.int64)
    # Lexicographic unique rows
    uniq, inv = np.unique(keys, axis=0, return_inverse=True)
    m = len(uniq)
    w_pos = np.zeros((m, 3), dtype=np.float64)
    counts = np.bincount(inv, minlength=m).astype(np.float64)
    for ax in range(3):
        np.add.at(w_pos[:, ax], inv, pos[:, ax])
    w_pos /= np.maximum(counts[:, None], 1.0)
    w_faces = inv[faces]

    # Build undirected edge graph (symmetrized, deduplicated)
    e01 = w_faces[:, [0, 1]]
    e12 = w_faces[:, [1, 2]]
    e20 = w_faces[:, [2, 0]]
    edges = np.vstack([e01, e12, e20])
    # Drop degenerate self-loops
    edges = edges[edges[:, 0] != edges[:, 1]]
    src = np.concatenate([edges[:, 0], edges[:, 1]])
    dst = np.concatenate([edges[:, 1], edges[:, 0]])
    dists = np.linalg.norm(w_pos[src] - w_pos[dst], axis=-1)
    # Use inverse-length cotangent-like positive diffusion weights
    w_edge = 1.0 / np.maximum(dists, 1e-4)

    # Deduplicate by taking mean weight per undirected edge
    adj_dist = sparse.coo_matrix((dists, (src, dst)), shape=(m, m)).tocsr()
    adj_count = sparse.coo_matrix((np.ones_like(dists), (src, dst)), shape=(m, m)).tocsr()
    adj_dist.data = adj_dist.data / np.maximum(adj_count.data, 1.0)

    adj_diff = sparse.coo_matrix((w_edge, (src, dst)), shape=(m, m)).tocsr()
    adj_diff.data = adj_diff.data / np.maximum(adj_count.data, 1.0)
    # Normalize rows scale so Laplacian is dimensionless
    deg = np.asarray(adj_diff.sum(axis=1)).ravel()
    mean_deg = float(np.median(deg[deg > 0])) if np.any(deg > 0) else 1.0
    adj_diff.data /= max(mean_deg, 1e-6)

    return w_pos.astype(np.float32), w_faces.astype(np.int32), inv.astype(np.int32), adj_dist, adj_diff


def find_arm_and_leg_components(
    w_pos: np.ndarray,
    adj_dist: sparse.csr_matrix,
    is_templar: bool,
):
    """
    Topologically isolates hanging arms below the axilla and separated legs below
    the crotch/skirt split using mesh-graph connected components (ZERO hip-to-hand bleed!).
    """
    m = len(w_pos)
    vx, vy, vz = w_pos[:, 0], w_pos[:, 1], w_pos[:, 2]

    # 1. Locate exact axilla height (highest Y where left & right arms are cleanly separated from torso)
    y_axilla = 1.22
    for y_probe in np.linspace(1.02, 1.38, 37):
        sl = np.where(np.abs(vy - y_probe) < 0.018)[0]
        if len(sl) < 12:
            continue
        xs = np.sort(vx[sl])
        gaps = np.diff(xs)
        big_gaps = np.where(gaps > 0.032)[0]
        if len(big_gaps) >= 2:
            y_axilla = float(y_probe)

    # Cut graph at y_axilla + 0.015 so left arm, right arm, and main body become disconnected subgraphs!
    below_ax = vy < (y_axilla + 0.015)
    sub_idx = np.where(below_ax)[0]
    sub_adj = adj_dist[sub_idx][:, sub_idx]
    n_comp, labels = connected_components(sub_adj, directed=False)

    arm_l_mask = np.zeros(m, dtype=bool)
    arm_r_mask = np.zeros(m, dtype=bool)
    body_below_ax = np.zeros(m, dtype=bool)

    # Identify components by X-centroid & Y-range
    for c_id in range(n_comp):
        c_verts = sub_idx[labels == c_id]
        if len(c_verts) < 15:
            continue
        cx = float(vx[c_verts].mean())
        ymin = float(vy[c_verts].min())
        ymax = float(vy[c_verts].max())
        # Hanging arms have ymin > 0.65 and |cx| > 0.25!
        if ymin > 0.62 and ymax > 1.05 and cx > 0.24:
            arm_l_mask[c_verts] = True
        elif ymin > 0.62 and ymax > 1.05 and cx < -0.24:
            arm_r_mask[c_verts] = True
        else:
            body_below_ax[c_verts] = True

    # 2. Locate exact lower-leg topological split height (highest Y where 2 leg islands exist)
    y_leg_split = 0.20
    for y_probe in np.linspace(0.10, 0.78, 69):
        sl = np.where((np.abs(vy - y_probe) < 0.018) & (~arm_l_mask) & (~arm_r_mask))[0]
        if len(sl) < 10:
            continue
        xs = np.sort(vx[sl])
        # Check gap straddling x = 0
        pos_x = xs[xs > 0]
        neg_x = xs[xs < 0]
        if len(pos_x) > 3 and len(neg_x) > 3 and (pos_x[0] - neg_x[-1]) > 0.025:
            y_leg_split = float(y_probe)

    # Isolate cleanly separated lower-leg components below y_leg_split
    below_split = (vy < y_leg_split + 0.01) & (~arm_l_mask) & (~arm_r_mask)
    leg_sub = np.where(below_split)[0]
    leg_adj = adj_dist[leg_sub][:, leg_sub]
    n_lc, l_labels = connected_components(leg_adj, directed=False)
    leg_l_sep = np.zeros(m, dtype=bool)
    leg_r_sep = np.zeros(m, dtype=bool)
    for c_id in range(n_lc):
        c_verts = leg_sub[l_labels == c_id]
        if len(c_verts) < 15:
            continue
        cx = float(vx[c_verts].mean())
        if cx > 0.02:
            leg_l_sep[c_verts] = True
        elif cx < -0.02:
            leg_r_sep[c_verts] = True

    return {
        "y_axilla": y_axilla,
        "y_leg_split": y_leg_split,
        "arm_l_below": arm_l_mask,
        "arm_r_below": arm_r_mask,
        "leg_l_sep": leg_l_sep,
        "leg_r_sep": leg_r_sep,
    }


def calibrate_33_bone_skeleton(
    w_pos: np.ndarray,
    topo: dict[str, Any],
    is_templar: bool,
):
    """
    Measures anatomical joint centers directly from the actual 3D hero geometry
    and builds the canonical 33-bone hierarchy (0..26 core + 27..32 twist bones).
    """
    vx, vy, vz = w_pos[:, 0], w_pos[:, 1], w_pos[:, 2]
    h_max = float(vy.max())
    arm_l = topo["arm_l_below"]
    leg_l = topo["leg_l_sep"]

    def band_centroid(mask: np.ndarray, y0: float, y1: float, fallback: tuple[float, float, float]):
        sel = mask & (vy >= y0) & (vy <= y1)
        if sel.sum() < 5:
            return np.array(fallback, dtype=np.float32)
        return w_pos[sel].mean(axis=0).astype(np.float32)

    # --- Feet & Toes (calibrated inside actual boot volume!) ---
    boot_l = leg_l & (vy <= 0.13)
    if boot_l.sum() > 10:
        b_pts = w_pos[boot_l]
        z_heel = float(b_pts[:, 2].min())
        z_tip = float(b_pts[:, 2].max())
        ankle_slice = leg_l & (vy >= 0.065) & (vy <= 0.115)
        x_ankle = float(vx[ankle_slice].mean()) if ankle_slice.sum() > 4 else float(b_pts[:, 0].mean())
        # Talocrural ankle joint sits ~34% forward from heel toward toe tip
        z_ankle = z_heel + 0.34 * (z_tip - z_heel)
        y_ankle = 0.085
        # Metatarsal ball/toe break sits ~62% forward from heel toward toe tip (inside the boot!)
        z_toe = z_heel + 0.62 * (z_tip - z_heel)
        fore_slice = boot_l & (vz >= z_toe - 0.015)
        x_toe = float(vx[fore_slice].mean()) if fore_slice.sum() > 4 else x_ankle
        y_toe = 0.026
    else:
        x_ankle, y_ankle, z_ankle = (0.17, 0.085, 0.018) if is_templar else (0.15, 0.085, 0.032)
        x_toe, y_toe, z_toe = (0.17, 0.026, 0.056) if is_templar else (0.15, 0.026, 0.068)

    # --- Knees & Hips ---
    y_pelvis = 0.94 if is_templar else 0.90
    y_hip = y_pelvis - 0.035
    y_knee = 0.50 if is_templar else 0.48

    # Measure knee (x, z) from separated leg if split is above knee, else from outer leg band
    knee_mask = leg_l if topo["y_leg_split"] >= y_knee - 0.03 else ((vx > 0.05) & (vx < 0.26) & (~arm_l))
    knee_c = band_centroid(knee_mask, y_knee - 0.04, y_knee + 0.04, (x_ankle, y_knee, z_ankle * 0.4))
    x_knee = float(np.clip(knee_c[0], 0.11, 0.19))
    z_knee = float(np.clip(knee_c[2], -0.02, 0.03))

    # Hip acetabulum sits cleanly slightly inward of knee X, centered in torso Z
    torso_pelv = (vy >= y_pelvis - 0.05) & (vy <= y_pelvis + 0.06) & (np.abs(vx) < 0.24) & (~arm_l)
    z_pelvis = float(np.clip(vz[torso_pelv].mean(), -0.02, 0.03)) if torso_pelv.sum() > 10 else 0.0
    x_hip = float(np.clip(x_knee * 0.88, 0.105, 0.150))

    # --- Arms (traced strictly along topologically isolated left arm!) ---
    arm_y_min = float(vy[arm_l].min()) if arm_l.sum() > 10 else (0.785 if is_templar else 0.781)
    y_wrist = arm_y_min + (0.100 if is_templar else 0.095)
    y_shoulder = 1.43 if is_templar else 1.36
    y_elbow = 0.5 * (y_shoulder + y_wrist) - 0.015

    wrist_c = band_centroid(arm_l, y_wrist - 0.035, y_wrist + 0.035, (0.43 if is_templar else 0.39, y_wrist, 0.01))
    elbow_c = band_centroid(arm_l, y_elbow - 0.045, y_elbow + 0.045, (0.37 if is_templar else 0.31, y_elbow, 0.01))

    # Extrapolate arm medial line cleanly up to shoulder glenohumeral joint
    upper_arm_band = arm_l & (vy >= topo["y_axilla"] - 0.08) & (vy <= topo["y_axilla"] + 0.015)
    if upper_arm_band.sum() > 10:
        ua_c = w_pos[upper_arm_band].mean(axis=0)
        slope_x = (ua_c[0] - elbow_c[0]) / max(ua_c[1] - elbow_c[1], 0.05)
        slope_z = (ua_c[2] - elbow_c[2]) / max(ua_c[1] - elbow_c[1], 0.05)
        x_shoulder = float(np.clip(ua_c[0] + slope_x * (y_shoulder - ua_c[1]), 0.18, 0.275))
        z_shoulder = float(np.clip(ua_c[2] + slope_z * (y_shoulder - ua_c[1]), -0.02, 0.03))
    else:
        x_shoulder = 0.26 if is_templar else 0.21
        z_shoulder = 0.0

    # --- Spine, Neck, Head ---
    if is_templar:
        y_s1, y_s2, y_s3, y_neck, y_head = 1.07, 1.24, 1.41, 1.56, 1.66
        x_clav, y_clav = 0.105, 1.455
    else:
        y_s1, y_s2, y_s3, y_neck, y_head = 1.03, 1.18, 1.33, 1.46, 1.56
        x_clav, y_clav = 0.085, 1.375

    torso_upper = (vy >= y_s3 - 0.05) & (vy <= y_s3 + 0.06) & (np.abs(vx) < 0.16)
    z_chest = float(np.clip(vz[torso_upper].mean(), -0.02, 0.03)) if torso_upper.sum() > 10 else 0.0
    head_band = (vy >= y_head) & (vy <= h_max) & (np.abs(vx) < 0.18)
    z_head = float(np.clip(vz[head_band].mean(), -0.01, 0.04)) if head_band.sum() > 10 else 0.015

    # Cape / Battle-coat back anchor directly behind spine_03 (Templar) or pelvis/mid-back (Aetherweaver)
    if is_templar:
        cape_world = [
            np.array([0.0, y_s3 + 0.08, -0.17], dtype=np.float32),
            np.array([0.0, y_s3 - 0.23, -0.205], dtype=np.float32),
            np.array([0.0, y_s3 - 0.54, -0.240], dtype=np.float32),
            np.array([0.0, y_s3 - 0.85, -0.270], dtype=np.float32),
        ]
    else:
        # Positioned right along Aetherweaver's sculpted rear battle-coat tail (y=0.92 down to 0.24, z=-0.09..-0.13)!
        rear_coat = (vy >= 0.22) & (vy <= 0.88) & (vz < -0.04)
        z_coat_top = float(np.percentile(vz[rear_coat & (vy > 0.72)], 25)) if (rear_coat & (vy > 0.72)).sum() > 8 else -0.09
        z_coat_bot = float(np.percentile(vz[rear_coat & (vy < 0.42)], 25)) if (rear_coat & (vy < 0.42)).sum() > 8 else -0.11
        cape_world = [
            np.array([0.0, 0.92, z_coat_top], dtype=np.float32),
            np.array([0.0, 0.70, (z_coat_top * 0.67 + z_coat_bot * 0.33) - 0.01], dtype=np.float32),
            np.array([0.0, 0.48, (z_coat_top * 0.33 + z_coat_bot * 0.67) - 0.015], dtype=np.float32),
            np.array([0.0, 0.26, z_coat_bot - 0.02], dtype=np.float32),
        ]

    # Exact symmetric world positions for all 33 joints
    sh_l = np.array([x_shoulder, y_shoulder, z_shoulder], dtype=np.float32)
    el_l = np.array([float(elbow_c[0]), y_elbow, float(elbow_c[2])], dtype=np.float32)
    wr_l = np.array([float(wrist_c[0]), y_wrist, float(wrist_c[2])], dtype=np.float32)

    sh_r = np.array([-sh_l[0], sh_l[1], sh_l[2]], dtype=np.float32)
    el_r = np.array([-el_l[0], el_l[1], el_l[2]], dtype=np.float32)
    wr_r = np.array([-wr_l[0], wr_l[1], wr_l[2]], dtype=np.float32)

    hip_l = np.array([x_hip, y_hip, z_pelvis], dtype=np.float32)
    kn_l = np.array([x_knee, y_knee, z_knee], dtype=np.float32)
    an_l = np.array([x_ankle, y_ankle, z_ankle], dtype=np.float32)
    to_l = np.array([x_toe, y_toe, z_toe], dtype=np.float32)

    hip_r = np.array([-hip_l[0], hip_l[1], hip_l[2]], dtype=np.float32)
    kn_r = np.array([-kn_l[0], kn_l[1], kn_l[2]], dtype=np.float32)
    an_r = np.array([-an_l[0], an_l[1], an_l[2]], dtype=np.float32)
    to_r = np.array([-to_l[0], to_l[1], to_l[2]], dtype=np.float32)

    # Twist helper world positions (leaf side-branches!)
    ua_tw_l = sh_l + 0.18 * (el_l - sh_l)
    la_tw_l = el_l + 0.54 * (wr_l - el_l)
    ua_tw_r = sh_r + 0.18 * (el_r - sh_r)
    la_tw_r = el_r + 0.54 * (wr_r - el_r)
    th_tw_l = hip_l + 0.20 * (kn_l - hip_l)
    th_tw_r = hip_r + 0.20 * (kn_r - hip_r)

    world_defs: list[tuple[str, int | None, np.ndarray]] = [
        ("root", None, np.array([0.0, 0.0, 0.0], dtype=np.float32)),
        ("pelvis", 0, np.array([0.0, y_pelvis, z_pelvis], dtype=np.float32)),
        ("spine_01", 1, np.array([0.0, y_s1, z_pelvis * 0.6 + z_chest * 0.4], dtype=np.float32)),
        ("spine_02", 2, np.array([0.0, y_s2, z_pelvis * 0.25 + z_chest * 0.75], dtype=np.float32)),
        ("spine_03", 3, np.array([0.0, y_s3, z_chest], dtype=np.float32)),
        ("neck_01", 4, np.array([0.0, y_neck, z_chest * 0.4 + z_head * 0.6], dtype=np.float32)),
        ("head", 5, np.array([0.0, y_head, z_head], dtype=np.float32)),
        ("clavicle_l", 4, np.array([x_clav, y_clav, z_chest], dtype=np.float32)),
        ("upperarm_l", 7, sh_l),
        ("lowerarm_l", 8, el_l),
        ("hand_l", 9, wr_l),
        ("clavicle_r", 4, np.array([-x_clav, y_clav, z_chest], dtype=np.float32)),
        ("upperarm_r", 11, sh_r),
        ("lowerarm_r", 12, el_r),
        ("hand_r", 13, wr_r),
        ("cape_01", 4 if is_templar else 1, cape_world[0]),
        ("cape_02", 15, cape_world[1]),
        ("cape_03", 16, cape_world[2]),
        ("cape_04", 17, cape_world[3]),
        ("thigh_l", 1, hip_l),
        ("calf_l", 19, kn_l),
        ("foot_l", 20, an_l),
        ("toe_l", 21, to_l),
        ("thigh_r", 1, hip_r),
        ("calf_r", 23, kn_r),
        ("foot_r", 24, an_r),
        ("toe_r", 25, to_r),
        # 6 Anatomical Leaf Twist Bones (indices 27..32)
        ("upperarm_twist_l", 8, ua_tw_l),
        ("lowerarm_twist_l", 9, la_tw_l),
        ("upperarm_twist_r", 12, ua_tw_r),
        ("lowerarm_twist_r", 13, la_tw_r),
        ("thigh_twist_l", 19, th_tw_l),
        ("thigh_twist_r", 23, th_tw_r),
    ]

    bones: list[dict[str, Any]] = []
    for i, (name, parent, wp) in enumerate(world_defs):
        loc = wp.copy() if parent is None else (wp - world_defs[parent][2])
        bones.append(
            {
                "name": name,
                "parent": parent,
                "local_pos": loc.astype(np.float32),
                "world_pos": wp.astype(np.float32),
                "children": [],
            }
        )
    for i, b in enumerate(bones):
        if b["parent"] is not None:
            bones[b["parent"]]["children"].append(i)

    # Column-major 4x4 Inverse Bind Matrices (translation-only bind frames)
    ibms = np.zeros((len(bones), 16), dtype=np.float32)
    for i, b in enumerate(bones):
        m = np.eye(4, dtype=np.float32)
        m[0, 3] = -b["world_pos"][0]
        m[1, 3] = -b["world_pos"][1]
        m[2, 3] = -b["world_pos"][2]
        ibms[i] = m.T.reshape(16)

    return bones, ibms


# =============================================================================
# SCREENED-POISSON HARMONIC HEAT-DIFFUSION ANATOMICAL SKINNING (33 BONES)
# =============================================================================

def smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    span = edge1 - edge0
    if abs(span) < 1e-6:
        return (x >= edge1).astype(np.float64)
    t = np.clip((x - edge0) / span, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def seg_projection_t(pts: np.ndarray, a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ab = b - a
    len2 = float(np.dot(ab, ab)) + 1e-8
    t = np.clip(np.dot(pts - a, ab) / len2, 0.0, 1.0)
    proj = a[None, :] + t[:, None] * ab[None, :]
    dist = np.linalg.norm(pts - proj, axis=-1)
    return t, dist


def compute_harmonic_33_bone_weights(
    w_pos: np.ndarray,
    adj_diff: sparse.csr_matrix,
    bones: list[dict[str, Any]],
    topo: dict[str, Any],
    is_templar: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Computes smooth, tear-free 33-bone anatomical skin weights via:
      1. Topologically isolated limb assignment (0 hip-to-hand bleed, 0 air-gap jump)
      2. Anatomical twist-bone longitudinal blending (upperarm/lowerarm/thigh twist)
      3. Real metatarsal forefoot toe weighting + Aetherweaver rear coat Verlet cloth binding
      4. Screened-Poisson manifold Laplacian heat diffusion `(L + diag(c)) * W = diag(c) * B`
         which mathematically eliminates all hard zero-overlap seam triangles!
    """
    m = len(w_pos)
    n_bones = len(bones)
    vx, vy, vz = w_pos[:, 0], w_pos[:, 1], w_pos[:, 2]

    wp = [b["world_pos"] for b in bones]
    y_axilla = topo["y_axilla"]
    y_leg_split = topo["y_leg_split"]
    arm_l_below = topo["arm_l_below"]
    arm_r_below = topo["arm_r_below"]
    leg_l_sep = topo["leg_l_sep"]
    leg_r_sep = topo["leg_r_sep"]

    # Target boundary weights B[m, 33] and per-vertex confidence c[m]
    # High confidence locks interior segments; low confidence in shoulder/hip/neck/knee/elbow
    # creases lets harmonic diffusion create silky-smooth C^inf transitions across the surface!
    B_mat = np.zeros((m, n_bones), dtype=np.float64)
    conf = np.zeros(m, dtype=np.float64)

    # Helper to populate an arm chain (hanging component + shoulder cap)
    def assign_arm(side: str, arm_below_mask: np.ndarray):
        s = 1.0 if side == "l" else -1.0
        b_cl = B[f"clavicle_{side}"]
        b_ua = B[f"upperarm_{side}"]
        b_ut = B[f"upperarm_twist_{side}"]
        b_la = B[f"lowerarm_{side}"]
        b_lt = B[f"lowerarm_twist_{side}"]
        b_ha = B[f"hand_{side}"]
        b_s3 = B["spine_03"]

        p_cl = wp[b_cl]
        p_sh = wp[b_ua]
        p_el = wp[b_la]
        p_wr = wp[b_ha]

        # 1. Hanging arm strictly below axilla (100% pure arm vertices, zero torso!)
        idx = np.where(arm_below_mask)[0]
        if len(idx) > 0:
            pts = w_pos[idx]
            # Project onto shoulder->elbow and elbow->wrist
            t_u, d_u = seg_projection_t(pts, p_sh, p_el)
            t_f, d_f = seg_projection_t(pts, p_el, p_wr)
            below_el = pts[:, 1] < p_el[1]

            # Upper arm section (above elbow): upperarm_twist (proximal) -> upperarm (distal)
            u_mask = ~below_el
            if np.any(u_mask):
                ui = idx[u_mask]
                tu = t_u[u_mask]
                # Proximal deltoid (tu in 0..0.55) carries upperarm_twist; distal humerus carries upperarm
                w_ut = 1.0 - smoothstep(0.18, 0.72, tu)
                w_ua = 1.0 - w_ut
                # Near elbow crease (tu > 0.82), pre-blend gently toward lowerarm
                el_bleed = smoothstep(0.84, 1.0, tu) * 0.25
                B_mat[ui, b_ut] = w_ut * (1.0 - el_bleed)
                B_mat[ui, b_ua] = w_ua * (1.0 - el_bleed)
                B_mat[ui, b_la] = el_bleed
                # Moderate confidence near axilla/elbow so Laplacian smooths seams seamlessly
                c_u = 1.2 + 3.5 * smoothstep(0.08, 0.35, tu) * (1.0 - 0.7 * smoothstep(0.76, 1.0, tu))
                conf[ui] = c_u

            # Forearm + hand section (below elbow): lowerarm -> lowerarm_twist -> hand
            f_mask = below_el
            if np.any(f_mask):
                fi = idx[f_mask]
                fpts = pts[f_mask]
                tf = t_f[f_mask]
                # Hand begins smoothly right around wrist height p_wr[1]
                hand_w = smoothstep(p_wr[1] + 0.032, p_wr[1] - 0.020, fpts[:, 1])
                # Forearm twist peaks in mid-to-distal forearm (tf in 0.30..0.92)
                lt_w = smoothstep(0.22, 0.65, tf) * (1.0 - hand_w)
                la_w = (1.0 - smoothstep(0.22, 0.65, tf)) * (1.0 - hand_w)
                B_mat[fi, b_la] = la_w
                B_mat[fi, b_lt] = lt_w
                B_mat[fi, b_ha] = hand_w
                # High confidence on forearm & palm (strictly isolated from body!)
                conf[fi] = 4.5 - 2.6 * (1.0 - smoothstep(0.0, 0.22, tf))

        # 2. Pauldron / Deltoid / Shoulder cap above axilla (smooth harmonic blend across torso<->clavicle<->upperarm!)
        sx = s * vx
        sh_cap = (
            (~arm_below_mask)
            & (vy >= y_axilla - 0.01)
            & (vy <= p_sh[1] + 0.22)
            & (sx > abs(p_cl[0]) * 1.15)
        )
        cap_idx = np.where(sh_cap)[0]
        if len(cap_idx) > 0:
            c_sx = sx[cap_idx]
            c_vy = vy[cap_idx]
            # Outer pauldron/deltoid blends clavicle -> upperarm_twist
            t_out = smoothstep(abs(p_cl[0]) * 1.15, abs(p_sh[0]) + 0.06, c_sx)
            # Upper trapezius near neck favors clavicle + spine_03
            t_top = smoothstep(p_sh[1] + 0.04, p_sh[1] + 0.18, c_vy)
            w_ut = t_out * (1.0 - 0.55 * t_top) * 0.72
            w_cl = (1.0 - w_ut) * smoothstep(abs(p_cl[0]) * 1.05, abs(p_sh[0]) - 0.02, c_sx) * 0.78
            w_s3 = np.maximum(0.0, 1.0 - w_ut - w_cl)
            B_mat[cap_idx, b_ut] = w_ut
            B_mat[cap_idx, b_cl] = w_cl
            B_mat[cap_idx, b_s3] = w_s3
            # Gentle confidence in shoulder crease -> harmonic diffusion makes silky smooth armpit/pauldron blend!
            conf[cap_idx] = 0.45 + 1.6 * t_out

    assign_arm("l", arm_l_below)
    assign_arm("r", arm_r_below)

    # Helper to populate a separated lower leg + foot + real toe-break!
    def assign_separated_leg(side: str, sep_mask: np.ndarray):
        b_th = B[f"thigh_{side}"]
        b_tt = B[f"thigh_twist_{side}"]
        b_ca = B[f"calf_{side}"]
        b_fo = B[f"foot_{side}"]
        b_to = B[f"toe_{side}"]

        p_hip = wp[b_th]
        p_kn = wp[b_ca]
        p_an = wp[b_fo]
        p_to = wp[b_to]

        idx = np.where(sep_mask)[0]
        if len(idx) == 0:
            return
        pts = w_pos[idx]
        py = pts[:, 1]
        pz = pts[:, 2]

        # On Aetherweaver, coat hems hang laterally around y=0.24..0.38 outside the actual boots/calves!
        # Keep legs/boots strictly inside anatomical leg cylinder and blend outer rear coat to cape!
        above_knee = py >= p_kn[1]
        between_kn_an = (py < p_kn[1]) & (py >= p_an[1])
        foot_zone = py < p_an[1] + 0.025

        # Above knee (separated upper thigh)
        if np.any(above_knee):
            ti = idx[above_knee]
            t_th = np.clip((p_hip[1] - py[above_knee]) / max(p_hip[1] - p_kn[1], 0.1), 0.0, 1.0)
            w_tt = 1.0 - smoothstep(0.18, 0.62, t_th)
            B_mat[ti, b_tt] = w_tt
            B_mat[ti, b_th] = 1.0 - w_tt
            conf[ti] = 1.8 + 1.8 * smoothstep(0.15, 0.50, t_th) * (1.0 - 0.65 * smoothstep(0.78, 1.0, t_th))

        # Shin / calf between knee and ankle
        if np.any(between_kn_an):
            ci = idx[between_kn_an]
            t_ca = np.clip((p_kn[1] - py[between_kn_an]) / max(p_kn[1] - p_an[1], 0.1), 0.0, 1.0)
            B_mat[ci, b_ca] = 1.0
            # Lower confidence right near knee & ankle joints so diffusion bends creases cleanly!
            conf[ci] = 0.8 + 3.8 * smoothstep(0.0, 0.22, t_ca) * (1.0 - 0.72 * smoothstep(0.78, 1.0, t_ca))

        # Boot & Real Metatarsal Toe Break!
        if np.any(foot_zone):
            fi = idx[foot_zone]
            fy = py[foot_zone]
            fz = pz[foot_zone]
            # Transition calf -> foot cleanly across ankle height p_an[1] +/- 0.025m
            w_not_calf = smoothstep(p_an[1] + 0.028, p_an[1] - 0.018, fy)
            # Transition foot -> toe cleanly across metatarsal crease p_to[2] +/- 0.018m
            w_toe_frac = smoothstep(p_to[2] - 0.018, p_to[2] + 0.014, fz) * smoothstep(0.095, 0.045, fy)
            B_mat[fi, b_ca] = 1.0 - w_not_calf
            B_mat[fi, b_fo] = w_not_calf * (1.0 - w_toe_frac)
            B_mat[fi, b_to] = w_not_calf * w_toe_frac
            conf[fi] = 4.2 - 2.4 * (1.0 - w_not_calf)

    assign_separated_leg("l", leg_l_sep)
    assign_separated_leg("r", leg_r_sep)

    # --- Mid-Body Bridging Region: Upper Thighs + Tabard / Battle-Coat + Pelvis ---
    pelvis_y = wp[B["pelvis"]][1]
    hip_y = wp[B["thigh_l"]][1]
    knee_y = wp[B["calf_l"]][1]
    mid_lower_mask = (
        (~arm_l_below)
        & (~arm_r_below)
        & (~leg_l_sep)
        & (~leg_r_sep)
        & (vy < pelvis_y + 0.03)
    )
    ml_idx = np.where(mid_lower_mask)[0]
    if len(ml_idx) > 0:
        pts = w_pos[ml_idx]
        px, py, pz = pts[:, 0], pts[:, 1], pts[:, 2]
        # Smooth continuous left-vs-right thigh ownership across x=0 (NEVER a hard x>=0 cliff!)
        # At x=0, center tabard/robe carries strong pelvis weight + symmetric thigh blend!
        lr_t = smoothstep(-0.085, 0.085, px)  # 0 on right, 0.5 at exact midline, 1 on left
        center_bell = np.exp(-np.square(px / (0.095 if is_templar else 0.115)))
        # Height factor: 1 near pelvis_y, 0 down at knee
        h_pelv = smoothstep(hip_y - 0.14, pelvis_y + 0.01, py)
        # Depth below knee -> blend thigh toward calf on Aetherweaver's lower robe panel
        t_knee_blend = smoothstep(knee_y + 0.08, knee_y - 0.10, py)

        # Pelvis weight dominates waist & central tabard/robe midline so crotch/tabard never tears!
        w_pelv = np.clip(h_pelv * 0.85 + center_bell * (0.62 if is_templar else 0.52) * (1.0 - 0.35 * t_knee_blend), 0.0, 0.96)
        rem = 1.0 - w_pelv

        # Left & right thigh + thigh_twist + calf split
        t_th_prox = smoothstep(knee_y + 0.10, hip_y - 0.02, py)
        w_l_tot = rem * lr_t
        w_r_tot = rem * (1.0 - lr_t)

        # Left side distribution
        B_mat[ml_idx, B["pelvis"]] = w_pelv
        B_mat[ml_idx, B["thigh_twist_l"]] = w_l_tot * (1.0 - t_knee_blend) * (0.65 * t_th_prox)
        B_mat[ml_idx, B["thigh_l"]] = w_l_tot * (1.0 - t_knee_blend) * (1.0 - 0.65 * t_th_prox)
        B_mat[ml_idx, B["calf_l"]] = w_l_tot * t_knee_blend

        # Right side distribution
        B_mat[ml_idx, B["thigh_twist_r"]] = w_r_tot * (1.0 - t_knee_blend) * (0.65 * t_th_prox)
        B_mat[ml_idx, B["thigh_r"]] = w_r_tot * (1.0 - t_knee_blend) * (1.0 - 0.65 * t_th_prox)
        B_mat[ml_idx, B["calf_r"]] = w_r_tot * t_knee_blend

        # On Aetherweaver, bind her flowing REAR battle-coat tail (behind legs, z < -0.045, y in 0.24..0.84)
        # smoothly to cape_01..04 so Verlet cloth physics flows her robe naturally!
        if not is_templar:
            coat_back = smoothstep(-0.030, -0.075, pz) * smoothstep(0.88, 0.72, py) * smoothstep(0.18, 0.28, py)
            # Keep cape_01..04 influence modest-to-strong (up to 78% at trailing hem) for natural drape
            coat_w = coat_back * (0.35 + 0.45 * smoothstep(0.76, 0.30, py))
            if np.any(coat_w > 0.02):
                # Scale down existing leg/pelvis weights proportionally
                B_mat[ml_idx] *= (1.0 - coat_w)[:, None]
                # Distribute along cape_01..04 by height
                cy0, cy1, cy2, cy3 = wp[B["cape_01"]][1], wp[B["cape_02"]][1], wp[B["cape_03"]][1], wp[B["cape_04"]][1]
                c_ys = np.array([cy0, cy1, cy2, cy3], dtype=np.float64)
                c_dists = np.abs(py[:, None] - c_ys[None, :])
                c_raw = np.exp(-c_dists * 9.0)
                c_raw /= np.maximum(c_raw.sum(axis=-1, keepdims=True), 1e-8)
                for ci in range(4):
                    B_mat[ml_idx, B["cape_01"] + ci] += coat_w * c_raw[:, ci]

        # Moderate confidence lets Laplacian diffusion polish hip/pelvis/tabard continuity cleanly!
        conf[ml_idx] = 0.85 + 1.4 * smoothstep(0.06, 0.18, np.abs(px)) * (1.0 - h_pelv * 0.5)

    # Also blend Aetherweaver's lower rear coat hem inside leg_l_sep / leg_r_sep (y in 0.22..0.38, outer/rear panels)
    if not is_templar:
        hem_mask = (leg_l_sep | leg_r_sep) & (vy >= 0.20) & (vy <= 0.44) & (vz < -0.045)
        h_idx = np.where(hem_mask)[0]
        if len(h_idx) > 0:
            # Outer/rear flowing coat flaps beyond calf radius -> smooth blend onto cape_03/cape_04
            px_h = np.abs(vx[h_idx])
            pz_h = vz[h_idx]
            py_h = vy[h_idx]
            coat_flap = smoothstep(-0.042, -0.080, pz_h) * smoothstep(0.16, 0.26, px_h) * smoothstep(0.20, 0.28, py_h)
            cw = coat_flap * 0.72
            if np.any(cw > 0.02):
                B_mat[h_idx] *= (1.0 - cw)[:, None]
                t_c4 = smoothstep(0.42, 0.28, py_h)
                B_mat[h_idx, B["cape_03"]] += cw * (1.0 - t_c4)
                B_mat[h_idx, B["cape_04"]] += cw * t_c4
                conf[h_idx] = np.minimum(conf[h_idx], 1.6)

    # --- Torso, Spine, Neck, and Rigid-Cranium Head ---
    spine_ids = [B["pelvis"], B["spine_01"], B["spine_02"], B["spine_03"], B["neck_01"], B["head"]]
    spine_ys = np.array([wp[bi][1] for bi in spine_ids], dtype=np.float64)
    neck_y = wp[B["neck_01"]][1]
    head_y = wp[B["head"]][1]

    # Torso & head vertices not yet assigned (everything above pelvis_y outside shoulder caps & hanging arms)
    torso_mask = conf < 1e-6
    t_idx = np.where(torso_mask)[0]
    if len(t_idx) > 0:
        py = vy[t_idx]
        px = vx[t_idx]
        # Smooth Gaussian-like height interpolation along spine_01..head
        dists = np.abs(py[:, None] - spine_ys[None, :])
        w_sp = np.exp(-np.square(dists / 0.115))
        # Above jawline (head_y + 0.015), ramp smoothly to rigid 100% head so helmets/faces never distort!
        rigid_head = smoothstep(neck_y + 0.035, head_y + 0.025, py) * (1.0 - smoothstep(0.17, 0.24, np.abs(px)))
        w_sp /= np.maximum(w_sp.sum(axis=-1, keepdims=True), 1e-8)
        for k, bi in enumerate(spine_ids):
            B_mat[t_idx, bi] = w_sp[:, k] * (1.0 - rigid_head)
        B_mat[t_idx, B["head"]] += rigid_head
        # High confidence on spine center & rigid cranium; gentler near shoulder edges for seamless clavicle blend
        edge_soft = smoothstep(0.10, 0.22, np.abs(px)) * smoothstep(y_axilla - 0.06, y_axilla + 0.18, py) * (1.0 - rigid_head)
        conf[t_idx] = 2.6 * (1.0 - 0.72 * edge_soft) + 12.0 * rigid_head

    # Normalize every row of B_mat strictly before harmonic solve
    row_sum = B_mat.sum(axis=1, keepdims=True)
    bad = row_sum[:, 0] < 1e-6
    if np.any(bad):
        B_mat[bad, B["pelvis"]] = 1.0
        conf[bad] = 0.5
        row_sum = B_mat.sum(axis=1, keepdims=True)
    B_mat /= row_sum

    # =========================================================================
    # SCREENED-POISSON HARMONIC DIFFUSION: (alpha * L + diag(conf)) * W = diag(conf) * B
    # =========================================================================
    # Build symmetric combinatorial-weighted graph Laplacian L = D - A
    deg = np.asarray(adj_diff.sum(axis=1)).ravel()
    L = sparse.diags(deg, format="csr") - adj_diff
    # Diffusion strength controls smoothness width across joint transitions (~3-5 cm!)
    alpha = 1.85
    A_sys = (alpha * L + sparse.diags(conf, format="csr")).tocsc()
    RHS = conf[:, None] * B_mat

    W_smooth = spsolve(A_sys, RHS)
    W_smooth = np.clip(W_smooth, 0.0, 1.0)

    # Re-lock rigid helmet/cranium strictly above head_y + 0.045 so face/helm never warps when turning head
    cranium = (vy >= head_y + 0.045) & (np.abs(vx) < 0.22)
    if np.any(cranium):
        blend_c = smoothstep(head_y + 0.035, head_y + 0.075, vy[cranium])
        W_smooth[cranium] *= (1.0 - blend_c)[:, None]
        W_smooth[cranium, B["head"]] += blend_c

    # Prune cleanly to top-4 bone influences per vertex & normalize strictly to 1.000000
    top4_idx = np.argsort(-W_smooth, axis=-1)[:, :4]
    rows = np.arange(m)[:, None]
    top4_w = W_smooth[rows, top4_idx]
    # Drop microscopic numerical dust < 0.008 so GPU skinning stays crisp
    top4_w = np.where(top4_w >= 0.008, top4_w, 0.0)
    # Guarantee at least dominant bone kept
    zero_rows = top4_w.sum(axis=-1) < 1e-6
    if np.any(zero_rows):
        top4_w[zero_rows, 0] = 1.0
    top4_w /= top4_w.sum(axis=-1, keepdims=True)

    return top4_idx.astype(np.uint16), top4_w.astype(np.float32)


# =============================================================================
# DIAGNOSTIC & QA AUDIT
# =============================================================================

def audit_glb(path: Path) -> dict[str, Any]:
    gltf, blob = read_glb(path)
    prim = gltf["meshes"][0]["primitives"][0]
    pos = read_accessor(gltf, blob, prim["attributes"]["POSITION"])
    jnt = read_accessor(gltf, blob, prim["attributes"]["JOINTS_0"])
    wgt = read_accessor(gltf, blob, prim["attributes"]["WEIGHTS_0"])
    idx = read_accessor(gltf, blob, prim["indices"])

    skin = gltf["skins"][0]
    nodes = gltf["nodes"]
    bnames = [nodes[ji]["name"] for ji in skin["joints"]]
    n_bones = len(bnames)
    ibms = read_accessor(gltf, blob, skin["inverseBindMatrices"])

    # 1. Check weight normalization error
    w_sums = wgt.sum(axis=1)
    max_w_err = float(np.max(np.abs(w_sums - 1.0)))

    # 2. Check zero-overlap seam triangles across ALL triangles!
    tris = idx.reshape(-1, 3)
    zero_overlap = 0
    arm_torso_seam = 0
    leg_pelvis_seam = 0
    leg_leg_seam = 0

    def chain_of(b_id: int) -> str:
        bn = bnames[b_id]
        if bn in ("pelvis", "spine_01", "spine_02", "spine_03", "neck_01", "head", "cape_01", "cape_02", "cape_03", "cape_04"):
            return "spine"
        if bn.endswith("_l") and ("arm" in bn or "clav" in bn or "hand" in bn):
            return "arm_l"
        if bn.endswith("_r") and ("arm" in bn or "clav" in bn or "hand" in bn):
            return "arm_r"
        if bn.endswith("_l"):
            return "leg_l"
        if bn.endswith("_r"):
            return "leg_r"
        return "other"

    bone_sets = [
        {int(jnt[v, k]) for k in range(4) if wgt[v, k] > 0.03}
        for v in range(len(pos))
    ]
    for a, b, c in tris:
        sa, sb, sc = bone_sets[a], bone_sets[b], bone_sets[c]
        if not (sa & sb) or not (sb & sc) or not (sc & sa):
            zero_overlap += 1
            chs = {chain_of(int(jnt[a, 0])), chain_of(int(jnt[b, 0])), chain_of(int(jnt[c, 0]))}
            if "spine" in chs and ("arm_l" in chs or "arm_r" in chs):
                arm_torso_seam += 1
            if "spine" in chs and ("leg_l" in chs or "leg_r" in chs):
                leg_pelvis_seam += 1
            if "leg_l" in chs and "leg_r" in chs:
                leg_leg_seam += 1

    # 3. Check hip-to-hand bleed (hand_l / hand_r having vertices inside torso |x| < 0.30!)
    hand_l_id = bnames.index("hand_l")
    hand_r_id = bnames.index("hand_r")
    hand_bleed = 0
    for v in range(len(pos)):
        for k in range(4):
            if wgt[v, k] > 0.05 and jnt[v, k] in (hand_l_id, hand_r_id):
                if abs(float(pos[v, 0])) < 0.30:
                    hand_bleed += 1
                    break

    # 4. Count weighted vertices (w > 0.05) per critical bone
    weighted_counts = {}
    for bi, bn in enumerate(bnames):
        mask = np.any((jnt == bi) & (wgt > 0.05), axis=1)
        weighted_counts[bn] = int(mask.sum())

    # 5. Measure arm A-pose tilt from bind positions
    bpos = {bn: (-float(ibms[i, 12]), -float(ibms[i, 13]), -float(ibms[i, 14])) for i, bn in enumerate(bnames)}
    dx = bpos["lowerarm_l"][0] - bpos["upperarm_l"][0]
    dy = bpos["lowerarm_l"][1] - bpos["upperarm_l"][1]
    arm_tilt_deg = math.degrees(math.atan2(dx, -dy))

    return {
        "file": path.name,
        "verts": int(len(pos)),
        "tris": int(len(tris)),
        "bones": n_bones,
        "max_weight_err": max_w_err,
        "zero_overlap_seam_tris": zero_overlap,
        "arm_torso_seam": arm_torso_seam,
        "leg_pelvis_seam": leg_pelvis_seam,
        "leg_leg_seam": leg_leg_seam,
        "hip_to_hand_bleed": hand_bleed,
        "toe_l_weighted": weighted_counts.get("toe_l", 0),
        "toe_r_weighted": weighted_counts.get("toe_r", 0),
        "cape_weighted": sum(weighted_counts.get(f"cape_0{i}", 0) for i in range(1, 5)),
        "twist_weighted": {
            bn: weighted_counts.get(bn, 0)
            for bn in ("upperarm_twist_l", "lowerarm_twist_l", "upperarm_twist_r", "lowerarm_twist_r", "thigh_twist_l", "thigh_twist_r")
        },
        "arm_tilt_deg": round(arm_tilt_deg, 2),
        "foot_l_bind": tuple(round(x, 4) for x in bpos["foot_l"]),
        "toe_l_bind": tuple(round(x, 4) for x in bpos["toe_l"]),
        "hand_l_bind": tuple(round(x, 4) for x in bpos["hand_l"]),
    }


def rerig_hero(glb_path: Path, is_templar: bool) -> dict[str, Any]:
    src_gltf, src_blob = read_glb(glb_path)
    prim = src_gltf["meshes"][0]["primitives"][0]
    pos = read_accessor(src_gltf, src_blob, prim["attributes"]["POSITION"]).astype(np.float32)
    indices = read_accessor(src_gltf, src_blob, prim["indices"]).astype(np.uint32)
    faces = indices.reshape(-1, 3)

    w_pos, w_faces, weld_inv, adj_dist, adj_diff = weld_mesh(pos, faces)
    topo = find_arm_and_leg_components(w_pos, adj_dist, is_templar)
    bones, ibms = calibrate_33_bone_skeleton(w_pos, topo, is_templar)
    w_joints, w_weights = compute_harmonic_33_bone_weights(w_pos, adj_diff, bones, topo, is_templar)

    # Map welded manifold weights identically back to front/back UV-split vertices!
    raw_joints = w_joints[weld_inv]
    raw_weights = w_weights[weld_inv]

    write_rerigged_glb(glb_path, src_gltf, src_blob, bones, ibms, raw_joints, raw_weights)
    return audit_glb(glb_path)


def main() -> int:
    parser = argparse.ArgumentParser(description="Anatomical 33-Bone Harmonic Hero GLB Re-Rigger")
    parser.add_argument("--verify", action="store_true", help="Assert strict anatomical QA gates after re-rigging")
    parser.add_argument("--audit-only", action="store_true", help="Audit existing hero GLBs without modifying")
    args = parser.parse_args()

    targets = [
        (PUBLIC_MODELS / "hero_templar.glb", True),
        (PUBLIC_MODELS / "hero_aetherweaver.glb", False),
    ]

    all_ok = True
    for glb_path, is_templar in targets:
        if not glb_path.exists():
            print(f"[ERROR] Missing {glb_path}", file=sys.stderr)
            return 2

        before = audit_glb(glb_path)
        if args.audit_only:
            print(json.dumps({"before": before}, indent=2))
            continue

        after = rerig_hero(glb_path, is_templar)
        print(f"\n=== Re-Rigged {glb_path.name} ({glb_path.stat().st_size / 1024:.1f} KB) ===")
        print(f"  Bones:              {before['bones']} -> {after['bones']}")
        print(f"  Zero-Overlap Seams: {before['zero_overlap_seam_tris']} -> {after['zero_overlap_seam_tris']} "
              f"(arm-torso={after['arm_torso_seam']}, leg-pelvis={after['leg_pelvis_seam']}, leg-leg={after['leg_leg_seam']})")
        print(f"  Hip-to-Hand Bleed:  {before['hip_to_hand_bleed']} -> {after['hip_to_hand_bleed']}")
        print(f"  Toe Weighted L/R:   {before['toe_l_weighted']}/{before['toe_r_weighted']} -> {after['toe_l_weighted']}/{after['toe_r_weighted']}")
        print(f"  Cape/Coat Weighted: {before['cape_weighted']} -> {after['cape_weighted']}")
        print(f"  Twist Weighted:     {after['twist_weighted']}")
        print(f"  Calibrated Binds:   foot_l={after['foot_l_bind']} toe_l={after['toe_l_bind']} hand_l={after['hand_l_bind']} arm_tilt={after['arm_tilt_deg']} deg")
        print(f"  Max Weight Err:     {after['max_weight_err']:.2e}")

        if args.verify:
            checks = [
                ("bones == 33", after["bones"] == 33),
                ("zero_overlap_seam_tris == 0", after["zero_overlap_seam_tris"] == 0),
                ("hip_to_hand_bleed == 0", after["hip_to_hand_bleed"] == 0),
                ("toe_l_weighted >= 60", after["toe_l_weighted"] >= 60),
                ("toe_r_weighted >= 60", after["toe_r_weighted"] >= 60),
                ("all twist bones weighted >= 80", all(v >= 80 for v in after["twist_weighted"].values())),
                ("max_weight_err < 1e-5", after["max_weight_err"] < 1e-5),
            ]
            if not is_templar:
                checks.append(("aetherweaver coat cape_weighted >= 150", after["cape_weighted"] >= 150))
            for label, ok in checks:
                status = "PASS" if ok else "FAIL"
                print(f"  [QA {status}] {label}")
                if not ok:
                    all_ok = False

    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
