#!/usr/bin/env python3
"""
MotionLock v0.4 — Zero-Dependency Stdio MCP Server (JSON-RPC 2.0, MIT)

Works out-of-the-box on macOS, Linux, and Windows with Python 3.10+ (no FastMCP install required).
Exposes local-FFmpeg tail-frame chaining tools for both Muse (Chrome CDP) and Google Flow (`gflow` CLI):
  - motionlock_probe_video
  - motionlock_extract_last_frame
  - motionlock_make_contact_sheet
  - motionlock_stitch_chain
  - motionlock_generate_segment
  - motionlock_run_story_chain

Run:
  python3 -m chain.mcp_server
"""

from __future__ import annotations

import json
import sys
import traceback
from pathlib import Path
from typing import Any

from .backends import GFlowBackend, MuseCDPBackend
from .ffmpeg_utils import extract_last_frame, make_contact_sheet, probe_video, stitch_chain
from .runner import run_story_chain

SERVER_INFO = {
    "name": "motionlock-chain",
    "version": "0.4.0",
}
PROTOCOL_VERSION = "2024-11-05"

TOOLS: list[dict[str, Any]] = [
    {
        "name": "motionlock_probe_video",
        "description": "Probe local video metadata (width, height, fps, nb_frames, duration, has_audio) via ffprobe.",
        "inputSchema": {
            "type": "object",
            "properties": {"video_path": {"type": "string"}},
            "required": ["video_path"],
        },
    },
    {
        "name": "motionlock_extract_last_frame",
        "description": "Extract pixel-exact final frame of an MP4 to PNG for zero-drift I2V tail-frame chaining.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "video_path": {"type": "string"},
                "out_png": {"type": "string"},
            },
            "required": ["video_path", "out_png"],
        },
    },
    {
        "name": "motionlock_make_contact_sheet",
        "description": "Generate an evenly spaced cols x rows PNG contact sheet for visual QA before extending.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "video_path": {"type": "string"},
                "out_png": {"type": "string"},
                "cols": {"type": "integer", "default": 3},
                "rows": {"type": "integer", "default": 2},
                "tile_width": {"type": "integer", "default": 480},
            },
            "required": ["video_path", "out_png"],
        },
    },
    {
        "name": "motionlock_stitch_chain",
        "description": "Seamlessly stitch chained video segments locally (drops duplicate frame 0 on joins, audio crossfade, -16 LUFS loudnorm).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "segment_paths": {"type": "array", "items": {"type": "string"}, "minItems": 1},
                "out_mp4": {"type": "string"},
                "fps": {"type": "integer", "default": 24},
                "width": {"type": "integer", "default": 1280},
                "height": {"type": "integer", "default": 720},
                "drop_join_duplicate": {
                    "oneOf": [{"type": "string", "enum": ["auto"]}, {"type": "boolean"}],
                    "default": "auto",
                    "description": "Use 'auto' (default) to drop frame 0 only when seam RGB MAE <= threshold.",
                },
                "audio_xfade_sec": {"type": "number", "default": 0.08},
                "loudnorm": {"type": "boolean", "default": True},
            },
            "required": ["segment_paths", "out_mp4"],
        },
    },
    {
        "name": "motionlock_generate_segment",
        "description": "Generate one anchored or tail-frame-extended segment via Google Flow (`gflow` CLI with auto xvfb-run) or Muse (`muse.ai` Chrome CDP).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "backend": {"type": "string", "enum": ["gflow", "muse"]},
                "mode": {"type": "string", "enum": ["anchor", "extend"], "default": "extend"},
                "prompt": {"type": "string"},
                "out_mp4": {"type": "string"},
                "last_frame_png": {"type": "string", "description": "Pixel-exact starting frame PNG (required for extend mode)"},
                "whitebox_mp4": {"type": "string", "description": "3D white-model MP4 (gflow anchor mode)"},
                "storyboard_png": {"type": "string", "description": "6-beat storyboard PNG (muse anchor mode)"},
                "ref_images": {"type": "array", "items": {"type": "string"}},
                "duration": {"type": "integer", "default": 8},
                "model": {"type": "string", "default": "omni-1.2"},
                "aspect": {"type": "string", "default": "16:9"},
                "resolution": {"type": "string", "default": "720p"},
                "max_credits": {"type": "integer", "default": 120},
                "project_name": {"type": "string"},
                "cdp_url": {"type": "string", "default": "http://127.0.0.1:19825"},
            },
            "required": ["backend", "prompt", "out_mp4"],
        },
    },
    {
        "name": "motionlock_run_story_chain",
        "description": "Execute a full multi-act MotionLock v0.4 JSON manifest (anchor -> local ffmpeg tail-frame extend -> QA sheets -> seamless >20s stitch).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "manifest_path": {"type": "string"},
                "out_dir": {"type": "string"},
                "backend": {"type": "string", "enum": ["gflow", "muse"]},
                "force": {"type": "boolean", "default": False},
                "adopt_legacy": {"type": "boolean", "default": False},
                "fail_on_seam_warning": {"type": "boolean", "description": "Omit to defer to manifest.fail_on_seam_warning, else default ON for gflow (halt before paying for the next act)."},
                "dry_run": {"type": "boolean", "default": False},
            },
            "required": ["manifest_path", "out_dir"],
        },
    },
]


def _dispatch_tool(name: str, args: dict[str, Any]) -> Any:
    if name == "motionlock_probe_video":
        return probe_video(args["video_path"])
    if name == "motionlock_extract_last_frame":
        return {"last_frame_png": extract_last_frame(args["video_path"], args["out_png"])}
    if name == "motionlock_make_contact_sheet":
        return {
            "sheet_png": make_contact_sheet(
                args["video_path"],
                args["out_png"],
                cols=int(args.get("cols", 3)),
                rows=int(args.get("rows", 2)),
                tile_width=int(args.get("tile_width", 480)),
            )
        }
    if name == "motionlock_stitch_chain":
        raw_drop = args.get("drop_join_duplicate", "auto")
        drop_mode = "auto" if raw_drop == "auto" else bool(raw_drop)
        return stitch_chain(
            args["segment_paths"],
            args["out_mp4"],
            fps=int(args.get("fps", 24)),
            width=int(args.get("width", 1280)),
            height=int(args.get("height", 720)),
            drop_join_duplicate=drop_mode,
            audio_xfade_sec=float(args.get("audio_xfade_sec", 0.08)),
            loudnorm=bool(args.get("loudnorm", True)),
        )
    if name == "motionlock_generate_segment":
        backend_name = args["backend"]
        mode = args.get("mode", "extend")
        refs = args.get("ref_images") or []
        if backend_name == "gflow":
            be = GFlowBackend(
                model=args.get("model", "omni-1.2"),
                aspect=args.get("aspect", "16:9"),
                resolution=args.get("resolution", "720p"),
                max_credits=int(args.get("max_credits", 120)),
                project_name=args.get("project_name"),
            )
            if mode == "anchor":
                out = be.render_anchor(args["whitebox_mp4"], args["prompt"], args["out_mp4"], ref_images=refs)
            else:
                out = be.extend_from_last_frame(
                    args["last_frame_png"], args["prompt"], args["out_mp4"], duration=int(args.get("duration", 8))
                )
        else:
            be = MuseCDPBackend(cdp_url=args.get("cdp_url", "http://127.0.0.1:19825"))
            if mode == "anchor":
                out = be.render_anchor(
                    args["storyboard_png"], refs[0], args["prompt"], args["out_mp4"], duration=int(args.get("duration", 6))
                )
            else:
                out = be.extend_from_last_frame(
                    args["last_frame_png"], args["prompt"], args["out_mp4"], duration=int(args.get("duration", 8)), extra_refs=refs
                )
        return {"out_mp4": out, "meta": probe_video(out)}
    if name == "motionlock_run_story_chain":
        manifest = json.loads(Path(args["manifest_path"]).read_text(encoding="utf-8"))
        return run_story_chain(
            manifest,
            args["out_dir"],
            backend_name=args.get("backend"),
            force=bool(args.get("force", False)),
            dry_run=bool(args.get("dry_run", False)),
            adopt_legacy=bool(args.get("adopt_legacy", False)),
            fail_on_seam_warning=args.get("fail_on_seam_warning"),
        )
    raise KeyError(f"Unknown tool: {name}")


def _send(obj: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(obj, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def handle_request(req: dict[str, Any]) -> dict[str, Any] | None:
    req_id = req.get("id")
    method = req.get("method", "")
    params = req.get("params") or {}

    if method == "notifications/initialized":
        return None
    if method == "ping":
        return {"jsonrpc": "2.0", "id": req_id, "result": {}}
    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {"tools": {}},
                "serverInfo": SERVER_INFO,
            },
        }
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS}}
    if method == "tools/call":
        tname = params.get("name", "")
        targs = params.get("arguments") or {}
        try:
            payload = _dispatch_tool(tname, targs)
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(payload, indent=2, ensure_ascii=False)}],
                    "isError": False,
                },
            }
        except Exception as exc:
            sys.stderr.write(traceback.format_exc())
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": f"Error: {exc}"}],
                    "isError": True,
                },
            }

    if req_id is None:
        return None
    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": -32601, "message": f"Method not found: {method}"},
    }


def serve_stdio() -> None:
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError as exc:
            _send({"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": f"Parse error: {exc}"}})
            continue
        resp = handle_request(req)
        if resp is not None:
            _send(resp)


if __name__ == "__main__":
    serve_stdio()
