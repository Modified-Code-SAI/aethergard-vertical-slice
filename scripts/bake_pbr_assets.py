#!/usr/bin/env python3
"""
High-Resolution Hand-Painted -> PBR Texture Stack Baker for Aethergard.
Converts studio-grade generated albedo images into pixel-aligned:
  - albedo.webp   (sRGB)
  - normal.webp   (Linear OpenGL +Y tangent-space multi-scale Scharr normal)
  - orm.webp      (Linear: R=Multi-Radius Cavity AO, G=Material Roughness, B=Material Metalness)
  - emissive.webp (sRGB selective glowing rune / crystal mask when enabled)
"""
import json
import os
from pathlib import Path
import numpy as np
from PIL import Image, ImageFilter

ART_DIR = Path("/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/789bfd0f-95f5-44c5-83ed-81611150ea38")
OUT_DIR = Path("/home/antigravity/aethergard/public/textures")


def find_latest(prefix: str) -> Path:
    matches = sorted(ART_DIR.glob(f"{prefix}*.jpg")) + sorted(ART_DIR.glob(f"{prefix}*.png"))
    if not matches:
        raise FileNotFoundError(f"Missing generated image matching {prefix}* in {ART_DIR}")
    return matches[-1]


def rgb_to_hsv(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    maxc = np.maximum(np.maximum(r, g), b)
    minc = np.minimum(np.minimum(r, g), b)
    v = maxc
    deltac = maxc - minc
    s = np.where(maxc > 1e-5, deltac / np.maximum(maxc, 1e-5), 0.0)

    h = np.zeros_like(maxc)
    mask = deltac > 1e-5
    rc = np.where(mask, (maxc - r) / np.maximum(deltac, 1e-5), 0.0)
    gc = np.where(mask, (maxc - g) / np.maximum(deltac, 1e-5), 0.0)
    bc = np.where(mask, (maxc - b) / np.maximum(deltac, 1e-5), 0.0)
    h = np.where(r == maxc, bc - gc, np.where(g == maxc, 2.0 + rc - bc, 4.0 + gc - rc))
    h = np.where(mask, (h / 6.0) % 1.0, 0.0)
    return h, s, v


def bake_stack(
    src_path: Path,
    name: str,
    size: int = 1024,
    normal_strength: float = 2.6,
    material_mode: str = "stone",
    tileable: bool = True,
    emissive_mode: str = "none",
) -> None:
    out_sub = OUT_DIR / name
    out_sub.mkdir(parents=True, exist_ok=True)

    img = Image.open(src_path).convert("RGB").resize((size, size), Image.Resampling.LANCZOS)
    img.save(out_sub / "albedo.webp", quality=90)

    rgb = np.asarray(img, dtype=np.float32) / 255.0
    luma = 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
    h, s, v = rgb_to_hsv(rgb)

    # Multi-scale height estimation (preserves macro stone slabs + micro filigree relief)
    h_u8 = np.clip(luma * 255.0, 0, 255).astype(np.uint8)
    h_img = Image.fromarray(h_u8, mode="L")
    blur_s = np.asarray(h_img.filter(ImageFilter.GaussianBlur(radius=2)), dtype=np.float32) / 255.0
    blur_m = np.asarray(h_img.filter(ImageFilter.GaussianBlur(radius=7)), dtype=np.float32) / 255.0
    blur_l = np.asarray(h_img.filter(ImageFilter.GaussianBlur(radius=18)), dtype=np.float32) / 255.0

    # Emphasize embossed gold/carved relief slightly higher than surrounding background
    gold_mask = ((h > 0.07) & (h < 0.16) & (s > 0.28) & (v > 0.34)).astype(np.float32)
    height = np.clip(luma * 0.78 + blur_s * 0.22 + (gold_mask * 0.14 if material_mode in ("armor", "cloth", "medallion") else 0.0), 0.0, 1.0)

    pad_mode = "wrap" if tileable else "edge"
    p = np.pad(height, 1, mode=pad_mode)
    gx = (3.0 * (p[:-2, 2:] - p[:-2, :-2]) + 10.0 * (p[1:-1, 2:] - p[1:-1, :-2]) + 3.0 * (p[2:, 2:] - p[2:, :-2])) / 32.0
    gy = (3.0 * (p[2:, :-2] - p[:-2, :-2]) + 10.0 * (p[2:, 1:-1] - p[:-2, 1:-1]) + 3.0 * (p[2:, 2:] - p[:-2, 2:])) / 32.0

    # Blend broad curvature normal with fine Scharr detail
    p2 = np.pad(blur_m, 1, mode=pad_mode)
    gx2 = (p2[1:-1, 2:] - p2[1:-1, :-2]) * 0.5
    gy2 = (p2[2:, 1:-1] - p2[:-2, 1:-1]) * 0.5

    nx = -(gx * 0.72 + gx2 * 0.55) * normal_strength
    ny = (gy * 0.72 + gy2 * 0.55) * normal_strength  # OpenGL +Y convention
    nz = np.ones_like(height)
    inv_len = 1.0 / np.maximum(np.sqrt(nx * nx + ny * ny + nz * nz), 1e-6)
    normal_rgb = np.dstack(((nx * inv_len * 0.5 + 0.5), (ny * inv_len * 0.5 + 0.5), (nz * inv_len * 0.5 + 0.5)))
    Image.fromarray((np.clip(normal_rgb, 0.0, 1.0) * 255.0).astype(np.uint8), mode="RGB").save(
        out_sub / "normal.webp", quality=92
    )

    # Multi-radius Cavity Ambient Occlusion (R)
    cavity = np.clip((luma - blur_m) * 1.55 + (luma - blur_l) * 0.95, -0.65, 0.22)
    ao = np.clip(0.90 + cavity, 0.22, 1.0)

    # Material-Aware Perceptual Roughness (G) & Metalness (B)
    local_var = np.abs(luma - blur_s)
    if material_mode == "stone":
        moss_mask = ((h > 0.18) & (h < 0.44) & (s > 0.22)).astype(np.float32)
        roughness = np.clip(0.84 - (luma - 0.45) * 0.24 + moss_mask * 0.14 + local_var * 0.55, 0.52, 0.98)
        metalness = np.zeros_like(luma)
    elif material_mode == "medallion":
        bronze_mask = ((h > 0.06) & (h < 0.16) & (s > 0.20) & (v > 0.25)).astype(np.float32)
        cyan_rune = ((h > 0.48) & (h < 0.64) & (s > 0.25) & (v > 0.48)).astype(np.float32)
        roughness = np.clip(0.46 - bronze_mask * 0.18 - cyan_rune * 0.26 + local_var * 0.45, 0.14, 0.88)
        metalness = np.clip(bronze_mask * 0.88, 0.0, 1.0)
    elif material_mode == "armor":
        # Gold filigree = lustrous conductor; Ivory enamel = satin metallic-clearcoat feel
        roughness = np.clip(0.36 - gold_mask * 0.13 + local_var * 0.55, 0.18, 0.72)
        metalness = np.clip(0.28 + gold_mask * 0.66, 0.0, 0.96)
    elif material_mode == "cloth":
        # Rich matte royal velvet cloth with metallic embroidered gold filigree threads!
        roughness = np.clip(0.88 - gold_mask * 0.56 + local_var * 0.35, 0.24, 0.96)
        metalness = np.clip(gold_mask * 0.88, 0.0, 0.92)
    elif material_mode == "leather_mail":
        # Dark leather straps (warm hue, matte) vs interlocking steel chainmail rings (low sat, metallic)!
        leather_mask = ((h > 0.02) & (h < 0.14) & (s > 0.26)).astype(np.float32)
        steel_mask = np.clip(1.0 - leather_mask, 0.0, 1.0)
        roughness = np.clip(0.36 * steel_mask + 0.74 * leather_mask + local_var * 0.45, 0.24, 0.92)
        metalness = np.clip(steel_mask * 0.86, 0.0, 0.92)
    elif material_mode == "foliage":
        roughness = np.clip(0.68 - (luma - 0.3) * 0.22 + local_var * 0.4, 0.48, 0.92)
        metalness = np.zeros_like(luma)
    else:
        roughness = np.clip(0.65 + local_var * 0.5, 0.2, 0.95)
        metalness = np.zeros_like(luma)

    orm_rgb = np.dstack((ao, roughness, metalness))
    Image.fromarray((np.clip(orm_rgb, 0.0, 1.0) * 255.0).astype(np.uint8), mode="RGB").save(
        out_sub / "orm.webp", quality=92
    )

    if emissive_mode == "azure_runes":
        rune_gate = np.clip(((rgb[..., 2] - rgb[..., 0] * 0.82) * 3.2 - 0.12) * np.clip((v - 0.42) * 3.0, 0, 1), 0, 1)
        em = rgb * rune_gate[..., None] * 1.35
        Image.fromarray((np.clip(em, 0.0, 1.0) * 255.0).astype(np.uint8), mode="RGB").save(
            out_sub / "emissive.webp", quality=90
        )

    print(f"[PBR Baker] Baked {name} ({size}x{size}, mode={material_mode}) -> {out_sub}")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    bake_stack(find_latest("pbr_citadel_sandstone"), "sandstone", size=1024, normal_strength=2.8, material_mode="stone")
    bake_stack(find_latest("pbr_mossy_flagstones"), "flagstones", size=1024, normal_strength=3.2, material_mode="stone")
    bake_stack(find_latest("pbr_sanctum_medallion"), "medallion", size=1024, normal_strength=2.6, material_mode="medallion", tileable=False, emissive_mode="azure_runes")
    bake_stack(find_latest("pbr_gilded_armor_atlas"), "gilded_armor", size=1024, normal_strength=2.8, material_mode="armor")
    bake_stack(find_latest("pbr_sapphire_brocade"), "sapphire_brocade", size=1024, normal_strength=2.4, material_mode="cloth")
    bake_stack(find_latest("pbr_crimson_velvet_cape"), "crimson_velvet", size=1024, normal_strength=2.2, material_mode="cloth")
    bake_stack(find_latest("pbr_dark_leather_mail"), "leather_mail", size=1024, normal_strength=3.0, material_mode="leather_mail")
    bake_stack(find_latest("pbr_ivy_foliage_atlas"), "foliage", size=1024, normal_strength=2.4, material_mode="foliage")
    print("[PBR Baker] All 8 high-resolution PBR texture stacks complete!")


if __name__ == "__main__":
    main()
