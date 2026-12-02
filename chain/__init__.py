"""MotionLock v0.4 — Cross-platform local-FFmpeg tail-frame video chaining engine (MIT)."""

from .ffmpeg_utils import extract_last_frame, make_contact_sheet, probe_video, stitch_chain

__all__ = [
    "probe_video",
    "extract_last_frame",
    "make_contact_sheet",
    "stitch_chain",
]
