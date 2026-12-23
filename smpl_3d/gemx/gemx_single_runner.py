#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Single-person GEM-X (SOMA77) default runner: video -> 30 Hz world-space geometry npz.

Defaults (Step 2): detector on CUDA (onnxruntime-gpu), FP16 for 2D keypoints + Pose features at
batch 16 (guarded, see gemx_fp16_guard.py), Motion / Contact-IK / SOMA FK in FP32. GEM-X runs on its
native 30 Hz clock only; 24 fps / frame-grid resampling happens later, at export
(gemx_to_blender_npz.py).

The person detector must be a commercial-clean ONNX that GEM-X's YOLOX wrapper accepts. The path is
a required argument; this repo ships no weights. Runtime imports no SMPL-family loader (SOMA
identity model only); `smplx_loaded` in the timing report is asserted False.

Usage (needs a GEM-X checkout with weights + assets on PYTHONPATH):
  python gemx_single_runner.py --video clip.mp4 --gemx-root /content/GEM-X \
      --detector-onnx /content/yolox_x_coco.onnx --out /content/out/clip_geom.npz
"""
import argparse
import json
import logging
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gemx_fp16_guard import kp2d_native77, pose_features  # noqa: E402

log = logging.getLogger("gemx.runner")
MAX_FRAMES_GB = 6.0   # all decoded RGB frames live in RAM (Colab ~12 GB)
BANNED_MODULES = {"smpl", "smplx", "smplh", "mano", "chumpy"}

DEFAULTS = {
    "detector_device": "cuda",
    "fp16": True,
    "batch_size": 16,
    "det_top_pad": 0.08,   # COCO person boxes are tight at the head; pad top by this fraction of box height
    "internal_fps": 30.0,  # locked: Contact/IK requires a continuous 30 Hz sequence
}


class PadTopDetector:
    """Wrap a detector: extend each box upward by `pad` x box height (COCO boxes clip raised hands/hair)."""

    def __init__(self, det, pad):
        self.det, self.pad = det, float(pad)

    def detect(self, img):
        b, s = self.det.detect(img)
        b = np.asarray(b, dtype=np.float32).reshape(-1, 4).copy()
        if self.pad and len(b):
            b[:, 1] = np.maximum(0.0, b[:, 1] - self.pad * (b[:, 3] - b[:, 1]))
        return b, s


class Stages:
    def __init__(self, torch):
        self.t, self.torch, self.rec = time.time(), torch, {}
        self.t0 = self.t

    def mark(self, name):
        if self.torch.cuda.is_available():
            self.torch.cuda.synchronize()
        now = time.time()
        self.rec[name] = round(now - self.t, 2)
        log.info("[T] %-14s %7.2fs", name, self.rec[name])
        self.t = now

    def total(self):
        return round(time.time() - self.t0, 2)


def run(video, gemx_root, detector_onnx, out, *, detector_device=DEFAULTS["detector_device"],
        fp16=DEFAULTS["fp16"], batch_size=DEFAULTS["batch_size"], det_top_pad=DEFAULTS["det_top_pad"],
        device="cuda", config=None):
    t_wall = time.time()
    sys.path.insert(0, gemx_root)
    import torch
    from contextlib import nullcontext
    from dataclasses import asdict
    from types import SimpleNamespace

    from gem.common.detectors import YOLOXONNX, detect_track
    from gem.common.pose2d import load_native77_detector
    from gem.inference.body_video import body_release, load_body_video_config, motion_intrinsics
    from gem.inference.camera_motion import camera_motion
    from gem.inference.motion import load_predictor, run_motion
    from gem.inference.postprocess import postprocess_motion_result, select_motion_result
    from gem.inference.video import VideoFrames, normalize_video
    from gem.motion.api import MotionConditionSpec
    from gem.motion.geometry import MotionGeometry
    from gem.motion.postprocess.api import ieee_geometry
    from gem.pose.api import load_pose_checkpoint
    import tempfile
    from pathlib import Path

    st = Stages(torch)
    cfg = load_body_video_config(config or os.path.join(gemx_root, "docs/configs/body_video_native77.yaml"))
    cfg["detector"]["checkpoint"] = detector_onnx
    cfg["detector"]["device"] = detector_device
    soma_assets = os.path.join(gemx_root, "assets", "soma")
    release = body_release(cfg)
    path_used = {}
    qa_flags = []

    with tempfile.TemporaryDirectory(prefix="gemx-single-") as tmp:
        norm = Path(tmp) / "input.mp4"
        meta = normalize_video(video, norm)           # forces 30 fps H.264, the only clock GEM-X Motion supports
        st.mark("normalize_30hz")
        with VideoFrames(norm) as vf:
            n, w, h = len(vf), vf.width, vf.height
            est_gb = n * w * h * 3 / 1e9
            if est_gb > MAX_FRAMES_GB:
                raise RuntimeError(f"{n} frames {w}x{h} need ~{est_gb:.1f} GB RAM > {MAX_FRAMES_GB} GB cap; split the clip")
            frames = [vf[i] for i in range(n)]
            st.mark("decode")
            K = motion_intrinsics(w, h, cfg.get("camera", {}).get("intrinsics"))

            opts = dict(cfg["detector"]); ck = opts.pop("checkpoint")
            det = PadTopDetector(YOLOXONNX(ck, **opts), det_top_pad)
            st.mark("load_detector")
            tracks = detect_track(frames, det, **cfg.get("tracking", {}))
            del det
            st.mark("detect_track")

            obs = cfg["observations"]
            kdet = load_native77_detector(obs["checkpoint"], release_id=obs["release_id"], device=device,
                                          batch_size=batch_size)
            st.mark("load_kp2d")
            kp, path_used["kp2d"] = kp2d_native77(kdet, frames, tracks.boxes_xys, batch_size=batch_size, fp16=fp16)
            kp_release = kdet.release_id
            del kdet
            st.mark("kp2d")

            cam_mode = cfg.get("camera", {}).get("mode", "background")
            cam_opts = cfg.get("camera", {}).get("options", {})
            try:
                cam = camera_motion(frames, K.numpy(), tracks.boxes_xyxy, mode=cam_mode,
                                    rotations=None, keypoints=kp.numpy(), **cam_opts)
            except (RuntimeError, ValueError) as e:  # background tracking can lose the scene (moving cam / spins)
                if cam_mode == "static":
                    raise
                log.warning("camera mode %r failed (%s: %s); falling back to mode='static'. cam_angvel is zero, so "
                            "world-space translation is unreliable for this clip", cam_mode, type(e).__name__, e)
                path_used["camera"] = "static_fallback"
                qa_flags.append(f"camera_fallback_static: {type(e).__name__}: {e}")
                cam = camera_motion(frames, K.numpy(), tracks.boxes_xyxy, mode="static",
                                    rotations=None, keypoints=kp.numpy())
            st.mark("camera")

            pose = load_pose_checkpoint(cfg["pose"]["checkpoint"], release, device=device)
            st.mark("load_pose")
            (feat, fver), path_used["pose"] = pose_features(frames, tracks.boxes_xys, K, pose, batch_size=batch_size,
                                                            device=device, fp16=fp16)
            del pose
            st.mark("pose_feat")
        del frames

    spec = MotionConditionSpec(fver, kp_release, "soma77_native_v1")
    seq = {
        "condition_spec": asdict(spec), "length": torch.tensor([n]), "f_imgseq": feat.unsqueeze(0),
        "kp2d_native77": kp.unsqueeze(0), "bbx_xys": torch.from_numpy(tracks.boxes_xys).unsqueeze(0),
        "K_fullimg": K.expand(n, 3, 3).unsqueeze(0).clone(), "cam_angvel": cam["cam_angvel"].unsqueeze(0),
        "frame_times": (torch.arange(n, dtype=torch.float64) / DEFAULTS["internal_fps"]).unsqueeze(0),
        "sampling_fps": DEFAULTS["internal_fps"],
    }
    predictor = load_predictor(cfg["motion"]["checkpoint"], cfg["motion"], stats_path=cfg["motion"].get("stats"),
                               device=device)
    st.mark("load_motion")
    res = run_motion(predictor, seq, device=device)
    res["conditions"] = seq
    del predictor
    st.mark("motion")
    pp = postprocess_motion_result(res, soma_assets=soma_assets, device=device)   # Contact/IK, 30 Hz only
    r0 = select_motion_result(pp, "postprocessed")
    st.mark("contact_ik")

    geom = MotionGeometry(soma_assets, device=device, chunk_size=32)
    st.mark("load_soma")

    def fk(params, ieee):
        vs, js = [], []
        with (ieee_geometry() if ieee else nullcontext()):
            for _, c in geom.iter_chunks(params):
                vs.append(c["vertices"][0].numpy()); js.append(c["joints"][0].numpy())
        return np.concatenate(vs), np.concatenate(js)

    Vg, Jg = fk(r0["pred_soma_params_global"], True)
    Vi, Ji = fk(r0["pred_soma_params_incam"], False)
    st.mark("soma_fk")
    conf = torch.sigmoid(res["static_conf_logits"][0]).numpy()
    np.savez_compressed(
        out, postprocessed_global_verts=Vg.astype(np.float32), postprocessed_global_joints=Jg.astype(np.float32),
        postprocessed_incam_joints=Ji.astype(np.float32), faces=geom.faces.numpy().astype(np.int32),
        static_conf=conf.astype(np.float32), K_fullimg=K.numpy().astype(np.float32), fps=np.array([30.0], np.float32),
        width_height=np.array([w, h], np.int32),
    )
    st.mark("write_npz")
    report = {
        "video": os.path.basename(video), "frames": n, "width": w, "height": h,
        "settings": {"detector_device": detector_device, "fp16": fp16, "batch_size": batch_size,
                     "det_top_pad": det_top_pad, "internal_fps": DEFAULTS["internal_fps"]},
        "fp16_paths": path_used, "qa_flags": qa_flags, "stage_sec": st.rec, "stage_sum_sec": round(sum(st.rec.values()), 2),
        "wall_sec": round(time.time() - t_wall, 2),
        "nan_verts": int((~np.isfinite(Vg)).sum()), "smplx_loaded": bool(BANNED_MODULES & {m.split(".")[0] for m in sys.modules}),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "source_meta": {k: meta[k] for k in ("source",) if k in meta},
    }
    if report["smplx_loaded"]:
        raise RuntimeError("SMPL-family loader imported at runtime")
    with open(os.path.splitext(out)[0] + "_timing.json", "w") as f:
        json.dump(report, f, indent=1, default=str)
    log.info("DONE wall=%.1fs frames=%d paths=%s", report["wall_sec"], n, path_used)
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True)
    ap.add_argument("--gemx-root", required=True)
    ap.add_argument("--detector-onnx", required=True, help="commercial-clean person-detector ONNX (not shipped)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--detector-device", default=DEFAULTS["detector_device"], choices=["cuda", "cpu"])
    ap.add_argument("--no-fp16", action="store_true", help="FP32 everywhere (reference / fallback)")
    ap.add_argument("--batch-size", type=int, default=DEFAULTS["batch_size"])
    ap.add_argument("--det-top-pad", type=float, default=DEFAULTS["det_top_pad"],
                    help="extend detector box upward by this fraction of box height (default 0.08)")
    ap.add_argument("--config", default=None)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    run(a.video, a.gemx_root, a.detector_onnx, a.out, detector_device=a.detector_device, fp16=not a.no_fp16,
        batch_size=a.batch_size, det_top_pad=a.det_top_pad, config=a.config)


if __name__ == "__main__":
    main()
