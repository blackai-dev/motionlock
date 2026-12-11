"""MotionLock v0.4 — Cross-platform local-FFmpeg tail-frame video chaining engine (MIT)."""

from .ffmpeg_utils import (
    compare_stack,
    detect_scene_cuts,
    extract_first_frame,
    extract_last_frame,
    make_contact_sheet,
    measure_seam_mae,
    measure_video_seam_mae,
    probe_video,
    stitch_chain,
)

__all__ = [
    "probe_video",
    "extract_first_frame",
    "extract_last_frame",
    "measure_seam_mae",
    "measure_video_seam_mae",
    "make_contact_sheet",
    "compare_stack",
    "detect_scene_cuts",
    "stitch_chain",
]
