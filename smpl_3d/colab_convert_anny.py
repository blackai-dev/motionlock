#!/usr/bin/env python3
"""
MotionLock v0.6 — 2026 NAVER ANNY (Apache 2.0) Next-Gen Body Backend.

Converts any MotionLock world-grounded SMPL-X motion `.npz` (`verts (T,10475,3)`,
`faces`, `joints`, `rw_rot`) into a cleaner, denser, Apache-2.0 licensed
NAVER ANNY v0.6 mesh (`13,718` verts / `27,420` triangles, nipple-free default)
with semantic body-shape presets and per-slider overrides, while preserving
GVHMR's floor-contact lock and drop-in `.npz` schema for Blender / local renderers.

Usage (on Colab T4/L4 GPU or local CUDA):
  python3 smpl_3d/colab_convert_anny.py \
    --input /content/smpl_motion_gvhmr.npz \
    --output /content/smpl_motion_anny.npz \
    --preset fitted

  # Retarget exact same choreography onto a tall slim K-pop dancer physique:
  python3 smpl_3d/colab_convert_anny.py \
    --input /content/smpl_motion_gvhmr.npz \
    --output /content/smpl_motion_anny_idol.npz \
    --preset idol_slim

  # Override individual semantic sliders (0.0 to 1.0):
  python3 smpl_3d/colab_convert_anny.py \
    --input /content/smpl_motion_gvhmr.npz \
    --output /content/smpl_motion_anny_custom.npz \
    --preset fitted --height 0.78 --weight 0.25 --muscle 0.45
"""

import argparse
import gc
import json
import os
import subprocess
import sys
import time
from typing import Dict, Optional, Tuple

import numpy as np

PHENOTYPE_KEYS = ("gender", "age", "muscle", "weight", "height", "proportions")

# Semantic phenotype presets in [0.0, 1.0] (NAVER ANNY v0.6 convention:
# gender: 0.0 = masculine, 1.0 = feminine; age: ~0.55 = young adult)
PRESETS: Dict[str, Dict[str, float]] = {
    "fitted": {
        "gender": 0.50,
        "age": 0.55,
        "muscle": 0.35,
        "weight": 0.40,
        "height": 0.55,
        "proportions": 0.50,
    },
    "idol_slim": {
        "gender": 1.00,
        "age": 0.52,
        "muscle": 0.32,
        "weight": 0.20,
        "height": 0.74,
        "proportions": 0.66,
    },
    "athletic_female": {
        "gender": 1.00,
        "age": 0.55,
        "muscle": 0.62,
        "weight": 0.34,
        "height": 0.64,
        "proportions": 0.58,
    },
    "athletic_male": {
        "gender": 0.00,
        "age": 0.58,
        "muscle": 0.72,
        "weight": 0.44,
        "height": 0.76,
        "proportions": 0.58,
    },
    "stylized_teen": {
        "gender": 0.85,
        "age": 0.40,
        "muscle": 0.28,
        "weight": 0.24,
        "height": 0.46,
        "proportions": 0.56,
    },
}


def clamp01(val: float) -> float:
    return float(max(0.0, min(1.0, val)))


def resolve_phenotypes(
    preset: str,
    fitted_pheno: Optional[Dict[str, float]] = None,
    overrides: Optional[Dict[str, Optional[float]]] = None,
) -> Dict[str, float]:
    """Compute final ANNY semantic phenotype dict from preset + optional fitted dict + CLI overrides."""
    if preset not in PRESETS:
        raise ValueError(f"Unknown preset '{preset}'. Choose from: {', '.join(sorted(PRESETS))}")

    if preset == "fitted" and fitted_pheno:
        base = {k: clamp01(fitted_pheno.get(k, PRESETS["fitted"][k])) for k in PHENOTYPE_KEYS}
    else:
        base = {k: clamp01(PRESETS[preset][k]) for k in PHENOTYPE_KEYS}

    if overrides:
        for k, v in overrides.items():
            if v is not None:
                if k not in PHENOTYPE_KEYS:
                    raise ValueError(f"Unknown phenotype key '{k}'. Expected one of {PHENOTYPE_KEYS}")
                base[k] = clamp01(float(v))
    return base


def triangulate_faces(faces: np.ndarray) -> np.ndarray:
    """Convert quad faces (F, 4) into triangles (2F, 3); pass through triangles (F, 3) unchanged."""
    arr = np.asarray(faces, dtype=np.int32)
    if arr.ndim != 2 or arr.shape[1] not in (3, 4):
        raise ValueError(f"Expected faces shape (F, 3) or (F, 4), got {arr.shape}")
    if arr.shape[1] == 3:
        return arr
    f1 = arr[:, [0, 1, 2]]
    f2 = arr[:, [0, 2, 3]]
    return np.concatenate([f1, f2], axis=0).astype(np.int32)


def is_z_up_vertices(verts_frame: np.ndarray) -> bool:
    """Detect whether a single frame (V, 3) is Z-up (Blender convention) vs Y-up."""
    span = verts_frame.max(axis=0) - verts_frame.min(axis=0)
    return bool(span[2] > span[1])


def convert_up_axis(verts: np.ndarray, src_z_up: bool, dst_z_up: bool) -> np.ndarray:
    """Losslessly rotate vertices between Z-up and Y-up via +/-90 deg X rotation."""
    if src_z_up == dst_z_up:
        return verts.astype(np.float32, copy=True)
    if src_z_up and not dst_z_up:
        # Z-up -> Y-up: (x, y, z) -> (x, z, -y)
        return np.stack([verts[..., 0], verts[..., 2], -verts[..., 1]], axis=-1).astype(np.float32)
    # Y-up -> Z-up: (x, y, z) -> (x, -z, y)
    return np.stack([verts[..., 0], -verts[..., 2], verts[..., 1]], axis=-1).astype(np.float32)


def align_to_reference_floor_and_xy(
    anny_verts: np.ndarray,
    ref_verts: np.ndarray,
    z_up: bool = True,
    percentile: float = 0.5,
) -> np.ndarray:
    """
    Preserve exact floor contact and world XY trajectory from GVHMR reference vertices,
    even when semantic body sliders change height/weight/proportions.
    """
    out = anny_verts.astype(np.float32, copy=True)
    up_ax = 2 if z_up else 1
    horiz_axes = [0, 1] if z_up else [0, 2]

    n = min(out.shape[0], ref_verts.shape[0])
    for f in range(n):
        ref_floor = float(np.percentile(ref_verts[f, :, up_ax], percentile))
        cur_floor = float(np.percentile(out[f, :, up_ax], percentile))
        out[f, :, up_ax] += (ref_floor - cur_floor)

        for ax in horiz_axes:
            ref_c = float(ref_verts[f, :, ax].mean())
            cur_c = float(out[f, :, ax].mean())
            out[f, :, ax] += (ref_c - cur_c)
    return out


def ensure_anny_installed():
    try:
        import anny  # noqa: F401
        return
    except ImportError:
        pass
    print(">>> [ANNY] Installing naver/anny >= 0.6.0 (Apache 2.0)...", flush=True)
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "anny>=0.6.0", "roma", "trimesh"],
        check=True,
    )


def convert_npz_to_anny(
    input_npz: str,
    output_npz: str,
    preset: str = "fitted",
    overrides: Optional[Dict[str, Optional[float]]] = None,
    chunk_size: int = 36,
    post_gd_steps: int = 35,
    max_n_iters: int = 5,
    max_frames: int = 0,
    install_deps: bool = True,
) -> Tuple[str, dict]:
    if install_deps:
        ensure_anny_installed()

    import torch
    import anny

    t0 = time.time()
    d = np.load(input_npz, allow_pickle=True)
    smplx_verts = d["verts"].astype(np.float32)
    if max_frames > 0:
        smplx_verts = smplx_verts[:max_frames]

    n_frames = smplx_verts.shape[0]
    if smplx_verts.shape[1] != 10475:
        raise ValueError(
            f"Expected SMPL-X 10,475-vertex mesh in {input_npz}, got shape {smplx_verts.shape}."
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float32
    print(f"[ANNY] Converting {n_frames} frames on {device} | preset={preset}", flush=True)

    # 1. Fit against SMPL-X topology (10,475 verts) to extract ANNY rig pose & fitted identity
    anny_smplx = anny.Anny(
        rig="anny",
        topology="smplx",
        local_changes="default",
        facial_actions="none",
    ).to(device=device, dtype=dtype)

    fitter = anny.AnnyInverter(
        anny_smplx,
        verbose=False,
        max_n_iters=max_n_iters,
    )

    input_z_up = is_z_up_vertices(smplx_verts[0])
    with torch.no_grad():
        rest_v = anny_smplx()["vertices"][0].cpu().numpy()
        anny_z_up = is_z_up_vertices(rest_v)

    verts_work = convert_up_axis(smplx_verts, src_z_up=input_z_up, dst_z_up=anny_z_up)

    # Seed fitter with sensible initial phenotype
    init_pheno = dict(PRESETS["fitted"])
    if preset in ("idol_slim", "athletic_female"):
        init_pheno["gender"] = 0.95
    elif preset == "athletic_male":
        init_pheno["gender"] = 0.05

    all_poses = []
    fitted_pheno = None
    pves_mm = []

    for start in range(0, n_frames, chunk_size):
        end = min(start + chunk_size, n_frames)
        vt = torch.from_numpy(verts_work[start:end]).to(device=device, dtype=dtype)
        opt_pheno = fitted_pheno is None
        pose, shape, v_hat = fitter(
            vertices_target=vt,
            initial_phenotype_kwargs=init_pheno if fitted_pheno is None else fitted_pheno,
            shared_phenotypes=True,
            optimize_phenotypes=opt_pheno,
            excluded_phenotypes=["age"],
            post_gd=True,
            post_gd_steps=post_gd_steps,
        )
        pve = (1000.0 * torch.norm(v_hat - vt, dim=-1).mean(dim=1)).detach().cpu().numpy()
        pves_mm.extend(pve.tolist())
        all_poses.append(pose.detach().cpu())
        if fitted_pheno is None:
            pheno_dict = shape[0] if isinstance(shape, tuple) else shape
            fitted_pheno = {k: float(v[0].detach().cpu().item()) for k, v in pheno_dict.items()}
            print(
                f"[ANNY] Fitted source identity: { {k: round(v, 3) for k, v in fitted_pheno.items()} }",
                flush=True,
            )
        print(f"[ANNY] Fitted frames {start:04d}-{end-1:04d}: mean PVE = {pve.mean():.2f} mm", flush=True)

    target_pheno = resolve_phenotypes(preset, fitted_pheno=fitted_pheno, overrides=overrides)
    print(
        f"[ANNY] Rendering Apache-2.0 native ANNY mesh with phenotypes: "
        f"{ {k: round(v, 3) for k, v in target_pheno.items()} }",
        flush=True,
    )

    # 2. Evaluate pure Apache-2.0 native ANNY topology (13,718 verts, nipple-free default)
    anny_native = anny.Anny(
        rig="anny",
        topology="anny",
        local_changes="default",
        facial_actions="none",
    ).to(device=device, dtype=dtype)

    all_poses_cat = torch.cat(all_poses, dim=0)
    out_verts_chunks = []
    with torch.no_grad():
        for start in range(0, n_frames, chunk_size):
            end = min(start + chunk_size, n_frames)
            b = end - start
            p_batch = all_poses_cat[start:end].to(device=device, dtype=dtype)
            pheno_batch = {
                k: torch.full((b,), v, device=device, dtype=dtype)
                for k, v in target_pheno.items()
            }
            out = anny_native(pose_parameters=p_batch, phenotype_kwargs=pheno_batch)
            out_verts_chunks.append(out["vertices"].detach().cpu().numpy())

    anny_verts = np.concatenate(out_verts_chunks, axis=0).astype(np.float32)
    anny_verts = convert_up_axis(anny_verts, src_z_up=anny_z_up, dst_z_up=input_z_up)
    anny_verts = align_to_reference_floor_and_xy(anny_verts, smplx_verts, z_up=input_z_up)

    raw_faces = (
        anny_native.faces.detach().cpu().numpy()
        if hasattr(anny_native.faces, "detach")
        else np.asarray(anny_native.faces)
    )
    tri_faces = triangulate_faces(raw_faces)

    meta = {
        "model": "NAVER ANNY v0.6 (Apache-2.0)",
        "preset": preset,
        "n_frames": int(n_frames),
        "n_verts": int(anny_verts.shape[1]),
        "n_faces": int(tri_faces.shape[0]),
        "mean_pve_mm": round(float(np.mean(pves_mm)), 2),
        "fitted_phenotypes": {k: round(v, 3) for k, v in (fitted_pheno or {}).items()},
        "target_phenotypes": {k: round(v, 3) for k, v in target_pheno.items()},
        "elapsed_s": round(time.time() - t0, 1),
    }

    # Preserve joints & rw_rot from source GVHMR .npz for 100% drop-in renderer compatibility
    save_payload = {
        "verts": anny_verts,
        "faces": tri_faces,
        "meta": json.dumps(meta),
    }
    if "joints" in d:
        save_payload["joints"] = d["joints"][:n_frames].astype(np.float32)
    if "rw_rot" in d:
        save_payload["rw_rot"] = d["rw_rot"][:n_frames].astype(np.float32)

    os.makedirs(os.path.dirname(os.path.abspath(output_npz)), exist_ok=True)
    np.savez_compressed(output_npz, **save_payload)
    print(f"[ANNY] Saved {output_npz}: {meta}", flush=True)

    del anny_smplx, anny_native, fitter
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return output_npz, meta


def parse_args():
    p = argparse.ArgumentParser(description="Convert MotionLock SMPL-X .npz to 2026 NAVER ANNY (Apache 2.0).")
    p.add_argument("--input", default=os.environ.get("INPUT_NPZ", "/content/smpl_motion_gvhmr.npz"))
    p.add_argument("--output", default=os.environ.get("OUT_NPZ", "/content/smpl_motion_anny.npz"))
    p.add_argument(
        "--preset",
        default=os.environ.get("ANNY_PRESET", "fitted"),
        choices=sorted(PRESETS.keys()),
        help="Semantic body shape preset (default: fitted)",
    )
    for k in PHENOTYPE_KEYS:
        p.add_argument(f"--{k}", type=float, default=None, help=f"Optional override for {k} in [0.0, 1.0]")
    p.add_argument("--chunk-size", type=int, default=36)
    p.add_argument("--post-gd-steps", type=int, default=35)
    p.add_argument("--max-frames", type=int, default=0, help="Optional frame cap (0 = all frames)")
    p.add_argument("--no-install", action="store_true", help="Skip auto pip install of anny")
    return p.parse_args()


def main():
    args = parse_args()
    overrides = {k: getattr(args, k) for k in PHENOTYPE_KEYS}
    convert_npz_to_anny(
        input_npz=args.input,
        output_npz=args.output,
        preset=args.preset,
        overrides=overrides,
        chunk_size=args.chunk_size,
        post_gd_steps=args.post_gd_steps,
        max_frames=args.max_frames,
        install_deps=not args.no_install,
    )


if __name__ == "__main__":
    main()
