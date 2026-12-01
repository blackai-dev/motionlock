#!/usr/bin/env python3
"""
MotionLock v0.2 — Colab GPU SMPL Extractor (NeurIPS 2024 NLF TorchScript)
Extracts a temporally smoothed, floor-aligned (Z=0, Blender Z-up meters) 3D SMPL sequence
from any static-camera real video clip.

Env vars:
  INPUT_VIDEO : path to input clip (default: /content/input_clip.mp4)
  OUT_NPZ     : output .npz path (default: /content/smpl_motion.npz)
  FPS         : extraction frame rate (default: 24)
"""

import os
import subprocess
import sys
import time

t0 = time.time()
INPUT_VIDEO = os.environ.get("INPUT_VIDEO", "/content/input_clip.mp4")
OUT_NPZ = os.environ.get("OUT_NPZ", "/content/smpl_motion.npz")
FPS = int(os.environ.get("FPS", "24"))


def run(cmd, tag):
    print(f"\n>>> [{tag}] {cmd}", flush=True)
    ts = time.time()
    p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in p.stdout:
        print(line, end="", flush=True)
    p.wait()
    dt = time.time() - ts
    print(f"<<< [{tag}] exit={p.returncode} elapsed={dt:.1f}s", flush=True)
    if p.returncode != 0:
        sys.exit(p.returncode)


run("nvidia-smi", "gpu-check")

nlf_ts = "/content/nlf_l_multi.torchscript"
if not os.path.exists(nlf_ts):
    run(
        "curl -fSL --retry 3 -o /content/nlf_l_multi.torchscript "
        "https://github.com/isarandi/nlf/releases/download/v0.3.2/nlf_l_multi_0.3.2.torchscript",
        "download-nlf-torchscript",
    )

# Fetch SMPL_NEUTRAL.pkl solely for face topology (13,776 triangles)
smpl_pkl = "/content/SMPL_NEUTRAL.pkl"
if not os.path.exists(smpl_pkl):
    run(
        "curl -fSL --retry 3 -o /content/SMPL_NEUTRAL.pkl "
        "https://huggingface.co/vsadhu1/MotionGPT-smpl-models/resolve/main/smpl/SMPL_NEUTRAL.pkl",
        "download-smpl-neutral",
    )

extract_py = rf'''
import os, pickle, subprocess, sys, types
import numpy as np
import torch
import torchvision

in_vid = {INPUT_VIDEO!r}
out_npz = {OUT_NPZ!r}
fps = {FPS}

if not os.path.exists(in_vid):
    raise FileNotFoundError(f"Input video not found: {{in_vid}}")

# 1. Extract all frames @ target fps
os.makedirs("/content/vid_frames", exist_ok=True)
for old in os.listdir("/content/vid_frames"):
    if old.endswith(".png"):
        os.remove(os.path.join("/content/vid_frames", old))

subprocess.run([
    "ffmpeg", "-y", "-i", in_vid,
    "-vf", f"fps={{fps}}",
    "/content/vid_frames/f_%04d.png",
], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

frame_files = sorted(f for f in os.listdir("/content/vid_frames") if f.endswith(".png"))
print(f"[NLF] Extracted {{len(frame_files)}} frames @ {{fps}}fps", flush=True)

# 2. Load NLF TorchScript model on CUDA
model = torch.jit.load("/content/nlf_l_multi.torchscript").cuda().eval()
print("[NLF] Loaded TorchScript model on CUDA", flush=True)

verts_list, joints_list, poses_list = [], [], []
BATCH = 8
with torch.inference_mode(), torch.device("cuda"):
    for i in range(0, len(frame_files), BATCH):
        batch_files = frame_files[i:i + BATCH]
        imgs = [torchvision.io.read_image(os.path.join("/content/vid_frames", f)) for f in batch_files]
        frame_batch = torch.stack(imgs, dim=0).cuda()
        pred = model.detect_smpl_batched(frame_batch)

        for b in range(len(batch_files)):
            v_b = pred["vertices3d"][b]
            j_b = pred["joints3d"][b]
            p_b = pred["pose"][b]
            if v_b.shape[0] == 0:
                if not verts_list:
                    raise RuntimeError("No person detected on first frame — trim black/intro frames first!")
                verts_list.append(verts_list[-1].copy())
                joints_list.append(joints_list[-1].copy())
                poses_list.append(poses_list[-1].copy())
                continue
            if v_b.shape[0] > 1:
                dists = torch.abs(j_b[:, 0, 0]) + 0.2 * j_b[:, 0, 2]
                pid = int(torch.argmin(dists).item())
            else:
                pid = 0
            verts_list.append(v_b[pid].float().cpu().numpy() / 1000.0)
            joints_list.append(j_b[pid].float().cpu().numpy() / 1000.0)
            poses_list.append(p_b[pid].float().cpu().numpy())

        if (i + BATCH) % 32 == 0 or i + BATCH >= len(frame_files):
            print(f"[NLF] Processed {{min(i + BATCH, len(frame_files))}}/{{len(frame_files)}} frames", flush=True)

verts_cam = np.stack(verts_list, axis=0).astype(np.float32)
joints_cam = np.stack(joints_list, axis=0).astype(np.float32)
poses_cam = np.stack(poses_list, axis=0).astype(np.float32)
T = verts_cam.shape[0]

# 3. Load SMPL triangle topology
class _FakeCh(object):
    def __setstate__(self, state):
        self.__dict__.update(state)

for modname in ["chumpy", "chumpy.ch", "chumpy.reordering", "chumpy.utils", "chumpy.logic"]:
    m = types.ModuleType(modname)
    m.Ch = _FakeCh
    sys.modules[modname] = m

with open("/content/SMPL_NEUTRAL.pkl", "rb") as f:
    raw_smpl = pickle.load(f, encoding="latin1")
faces = np.asarray(raw_smpl["f"], dtype=np.int32)

# 4. Right-wrist global rotation matrix from SMPL pose chain
def rodrigues(aa):
    theta = float(np.linalg.norm(aa))
    if theta < 1e-8:
        return np.eye(3, dtype=np.float32)
    k = aa / theta
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]], dtype=np.float32)
    return np.eye(3, dtype=np.float32) + np.sin(theta) * K + (1.0 - np.cos(theta)) * (K @ K)

chain = [0, 3, 6, 9, 14, 17, 19, 21]
full_pose = poses_cam.reshape(T, 24, 3)
rw_rot_cam = np.zeros((T, 3, 3), dtype=np.float32)
for f in range(T):
    R = np.eye(3, dtype=np.float32)
    for j in chain:
        R = R @ rodrigues(full_pose[f, j])
    rw_rot_cam[f] = R

# 5. OpenCV camera space (X right, Y down, Z forward) -> Blender Z-up (X right, Y forward, Z up)
M_cam2z = np.array([
    [1.0,  0.0, 0.0],
    [0.0,  0.0, 1.0],
    [0.0, -1.0, 0.0],
], dtype=np.float32)

verts_z = np.einsum("ij,tnj->tni", M_cam2z, verts_cam)
joints_z = np.einsum("ij,tnj->tni", M_cam2z, joints_cam)
rw_rot_z = np.einsum("ij,tjk->tik", M_cam2z, rw_rot_cam)

# 6. Light Gaussian temporal smoothing (removes micro-jitter while preserving crisp stops)
def smooth_seq(arr, sigma=0.9):
    rad = 3
    xs = np.arange(-rad, rad + 1, dtype=np.float32)
    ker = np.exp(-0.5 * (xs / sigma) ** 2)
    ker /= ker.sum()
    flat = arr.reshape(T, -1)
    out = np.empty_like(flat)
    for c in range(flat.shape[1]):
        pad = np.pad(flat[:, c], rad, mode="edge")
        out[:, c] = np.convolve(pad, ker, mode="valid")
    return out.reshape(arr.shape)

verts_z = smooth_seq(verts_z, sigma=0.9)
joints_z = smooth_seq(joints_z, sigma=0.9)

# 7. Center XY and plant lowest foot on Z=0
mean_x = float(np.mean(joints_z[:, 0, 0]))
mean_y = float(np.mean(joints_z[:, 0, 1]))
verts_z[:, :, 0] -= mean_x
verts_z[:, :, 1] -= mean_y
joints_z[:, :, 0] -= mean_x
joints_z[:, :, 1] -= mean_y

min_z_per_frame = np.percentile(verts_z[:, :, 2], 0.3, axis=1)
floor_z = float(np.median(min_z_per_frame))
verts_z[:, :, 2] -= floor_z
joints_z[:, :, 2] -= floor_z
min_z_after = np.percentile(verts_z[:, :, 2], 0.3, axis=1)
dz_fix = smooth_seq(min_z_after[:, None], sigma=3.0)[:, 0]
verts_z[:, :, 2] -= dz_fix[:, None]
joints_z[:, :, 2] -= dz_fix[:, None]

os.makedirs(os.path.dirname(os.path.abspath(out_npz)), exist_ok=True)
np.savez_compressed(out_npz, verts=verts_z, faces=faces, joints=joints_z, rw_rot=rw_rot_z)
print(f"[NLF] Saved {{out_npz}} verts={{verts_z.shape}}", flush=True)
'''

with open("/content/run_nlf_extract.py", "w", encoding="utf-8") as f:
    f.write(extract_py)

run("python3 /content/run_nlf_extract.py", "nlf-extract-smpl")
print(f"\n[MotionLock NLF] DONE in {time.time() - t0:.1f}s", flush=True)
