# SPDX-License-Identifier: MIT
"""FP16 fast paths for GEM-X body-video stages, isolated behind a validating guard.

Upstream hard-wires FP32 (autocast disabled) in the 2D-keypoint and Pose-feature stages. We
re-implement those two inner loops under FP16 autocast. Because that touches upstream internals,
every fast path here is wrapped by `guarded()`:

  1. `validate_interface()`  - upstream callables must still expose the parameters we rely on.
  2. try / except            - any exception in the fast path triggers the FP32 fallback.
  3. `finite_check` + `probe` - output must be finite and, on the first batch, agree with the FP32
                               result within a tolerance; otherwise FP32 fallback.

Fallback always logs a WARNING and returns the stock upstream FP32 result, so an upstream refactor
degrades speed, never correctness. Motion / post-process / geometry are never touched (FP32).
Pure-python helpers (`validate_interface`, `guarded`) need no torch and are unit-tested without GPU.
"""
import gc
import inspect
import logging

log = logging.getLogger("gemx.fp16_guard")

# Parameters of upstream callables our fast paths depend on.
POSE_BATCH_PARAMS = ("images", "bboxes", "intrinsics", "device", "crop_convention")
KP2D_PREDICT_PARAMS = ("frames_rgb", "bboxes")
KP2D_PROBE_TOL_PX = 2.0     # mean |kp_fp16 - kp_fp32| per probe slice
KP2D_PROBE_CONF_MAX = 0.25  # max |conf_fp16 - conf_fp32| on probe frames
POSE_PROBE_TOL_REL = 0.05   # mean relative feature error on probe frames
PROBE_FRAMES = 4            # frames per probe slice (first / middle / last): bounds FP32 probe VRAM


def probe_slices(n, k=PROBE_FRAMES):
    """Up to 3 disjoint (start, stop) slices of <=k frames: head, middle, tail."""
    k = max(1, min(k, n))
    starts = sorted({0, max(0, n // 2 - k // 2), max(0, n - k)})
    out, last = [], 0
    for s0 in starts:
        s0 = max(s0, last)
        e0 = min(n, s0 + k)
        if e0 > s0:
            out.append((s0, e0)); last = e0
    return out


def _free_cuda():
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001
        pass


class InterfaceChanged(RuntimeError):
    pass


def validate_interface(fn, required, name=None, allow_var_kw=False):
    """Raise InterfaceChanged unless callable `fn` still names every param in `required`.

    `**kwargs` does not count as naming a param unless allow_var_kw=True (an upstream rewrite to
    **kwargs could otherwise silently drop our arguments)."""
    name = name or getattr(fn, "__name__", repr(fn))
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError) as e:
        raise InterfaceChanged(f"{name}: signature unreadable ({e})")
    has_var_kw = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())
    missing = [r for r in required if r not in params]
    # prepare_pose_batch takes `K` / `intrinsics` positionally under different names; allow arity match
    if missing and not (has_var_kw and allow_var_kw):
        raise InterfaceChanged(f"{name}: missing params {missing}; has {list(params)}")
    return True


def guarded(name, fast, safe, *, probe=None, finite_check=None, validate=None):
    """Run `fast()`; on any failure return `safe()` with a WARNING.

    fast / safe : zero-arg callables returning the same structure.
    validate    : optional zero-arg callable raising on upstream interface change.
    finite_check: optional callable(result)->bool; False => fallback.
    probe       : optional callable(result)->str|None; non-None string => reason to fallback.
    Returns (result, used) where used in {"fp16", "fp32"}.
    """
    try:
        if validate is not None:
            validate()
        out = fast()
        if finite_check is not None and not finite_check(out):
            raise FloatingPointError("non-finite values in FP16 output")
        if probe is not None:
            reason = probe(out)
            if reason:
                raise ValueError(reason)
        return out, "fp16"
    except Exception as e:  # noqa: BLE001 - deliberate: any failure degrades to FP32
        log.warning("[%s] FP16 fast path disabled -> FP32 fallback (%s: %s)", name, type(e).__name__, e)
        _free_cuda()   # an OOM in the fast path must not leave the FP32 path starved
        return safe(), "fp32"


# --------------------------------------------------------------------------- torch-dependent paths
def kp2d_native77(detector, frames, boxes, *, batch_size=16, fp16=True):
    """Native77 2D keypoints. FP16 autocast + batch_size, guarded; falls back to detector.predict."""
    import torch
    from gem.common.pose2d import native77 as n77

    def safe():
        return detector.predict(frames, boxes).float().cpu()

    if not fp16 or len(frames) == 0 or next(detector.model.parameters()).device.type != "cuda":
        return safe(), "fp32"

    bx = torch.as_tensor(boxes, dtype=torch.float32)
    device = next(detector.model.parameters()).device

    def run(sl, amp):
        inp = n77.crop_native77_inputs(frames[sl], bx[sl]).to(device)
        with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
            o, f = detector.model(torch.cat((inp, inp.flip(-1)))).chunk(2)
        hm = (o.float() + n77.flip_native77_heatmaps(f.float())) * 0.5   # average in FP32, outside autocast
        return n77.decode_native77_heatmaps(hm, bx[sl])

    def fast():
        out = []
        with torch.inference_mode():
            for s in range(0, len(bx), batch_size):
                out.append(run(slice(s, min(s + batch_size, len(bx))), True).float().cpu())
        return torch.cat(out)

    def probe(res):
        errs, cerr = [], 0.0
        with torch.inference_mode():
            for a, b in probe_slices(len(bx)):
                ref = run(slice(a, b), False).float().cpu()
                errs.append(float((res[a:b, :, :2] - ref[:, :, :2]).norm(dim=-1).mean()))
                if res.shape[-1] > 2:
                    cerr = max(cerr, float((res[a:b, :, 2] - ref[:, :, 2]).abs().max()))
        err = max(errs)
        if err > KP2D_PROBE_TOL_PX:
            return f"kp2d probe err {err:.2f}px > {KP2D_PROBE_TOL_PX}"
        return None if cerr <= KP2D_PROBE_CONF_MAX else f"kp2d conf err {cerr:.3f} > {KP2D_PROBE_CONF_MAX}"

    def validate():
        validate_interface(detector.predict, KP2D_PREDICT_PARAMS, "Native77Pose2D.predict")
        if getattr(detector.model, "training", False):
            raise InterfaceChanged("kp2d model is in train mode (BatchNorm would differ by batch size)")
        for fn in ("crop_native77_inputs", "decode_native77_heatmaps", "flip_native77_heatmaps"):
            if not callable(getattr(n77, fn, None)):
                raise InterfaceChanged(f"native77.{fn} missing")

    return guarded("kp2d", fast, safe, probe=probe, validate=validate,
                   finite_check=lambda r: bool(torch.isfinite(r).all()))


def pose_features(frames, boxes, intrinsics, model, *, batch_size=16, device="cuda", fp16=True):
    """Pose-token features for the Motion model. FP16 autocast, guarded; falls back to upstream FP32."""
    import torch
    from gem.inference import body_video as bv
    from gem.pose.data.crop import prepare_pose_batch

    def safe():
        return bv.extract_body_features(frames, boxes, intrinsics, model, batch_size=4, device=device)

    if not fp16 or len(frames) == 0 or torch.device(device).type != "cuda":
        return safe(), "fp32"

    def run(s, e, amp):
        batch = prepare_pose_batch(frames[s:e], boxes[s:e],
                                   intrinsics[s:e] if intrinsics.ndim == 3 else intrinsics,
                                   device=device, crop_convention="motion_training")
        with torch.autocast(torch.device(device).type, dtype=torch.float16, enabled=amp):
            c = model.encode(batch)
        return c.pose_tokens.float().cpu(), c.feature_version

    def fast():
        toks, ver = [], None
        with torch.inference_mode():
            for s in range(0, len(frames), batch_size):
                t, ver = run(s, min(s + batch_size, len(frames)), True)
                toks.append(t)
        return torch.cat(toks), ver

    def probe(res):
        rel = 0.0
        with torch.inference_mode():
            for a, b in probe_slices(len(frames)):
                ref, _ = run(a, b, False)
                rel = max(rel, float(((res[0][a:b] - ref).norm(dim=-1) / ref.norm(dim=-1).clamp_min(1e-6)).mean()))
        return None if rel <= POSE_PROBE_TOL_REL else f"pose probe rel err {rel:.4f} > {POSE_PROBE_TOL_REL}"

    def validate():
        validate_interface(prepare_pose_batch, POSE_BATCH_PARAMS,
                           "prepare_pose_batch")
        if not callable(getattr(model, "encode", None)):
            raise InterfaceChanged("pose model has no encode()")
        if getattr(model, "training", False):
            raise InterfaceChanged("pose model is in train mode (BatchNorm would differ by batch size)")

    return guarded("pose", fast, safe, probe=probe, validate=validate,
                   finite_check=lambda r: bool(torch.isfinite(r[0]).all()))
