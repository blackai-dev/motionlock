#!/usr/bin/env python3
"""
MotionLock v0.4 — Shared Story-Chain Orchestrator (MIT)

Single source of truth called by BOTH `chain/cli.py` and `chain/mcp_server.py`.
Runs a multi-act video chain with:
  1. Act 1 anchor (3D white-model MP4 on Google Flow, or 6-beat storyboard PNG + hero ref on Muse)
  2. Local ffmpeg pixel-exact last-frame extraction between acts
  3. Per-act contact-sheet PNG generation for rapid visual QA
  4. Checkpoint/resume: skips already-rendered segments unless `force=True`
  5. Final local ffmpeg seamless stitch (duplicate join-frame drop + audio crossfade + -16 LUFS)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .backends import GFlowBackend, MuseCDPBackend
from .ffmpeg_utils import extract_last_frame, make_contact_sheet, probe_video, stitch_chain


def run_story_chain(
    manifest: dict[str, Any],
    out_dir: str | Path,
    backend_name: str | None = None,
    force: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    """
    Execute a MotionLock v0.4 story manifest end-to-end.

    Expected manifest schema:
    {
      "name": "ep13_snow_maple",
      "backend": "gflow",          # "gflow" | "muse"
      "model": "omni-1.2",         # gflow only
      "aspect": "16:9",
      "resolution": "720p",
      "max_credits": 120,
      "cdp_url": "http://127.0.0.1:19825",  # muse only
      "fps": 24,
      "width": 1280,
      "height": 720,
      "acts": [
        {
          "id": "act1",
          "type": "anchor",
          "whitebox_mp4": "/path/to/whitebox.mp4",       # gflow anchor
          "storyboard_png": "/path/to/storyboard.png",   # muse anchor
          "ref_images": ["/path/to/hero_ref.png"],
          "duration": 6,
          "prompt": "..."
        },
        {
          "id": "act2",
          "type": "extend",
          "duration": 8,
          "prompt": "..."
        }
      ]
    }
    """
    out_root = Path(out_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    bname = (backend_name or manifest.get("backend") or "gflow").lower()
    if bname not in ("gflow", "muse"):
        raise ValueError(f"Unsupported backend '{bname}'. Choose 'gflow' or 'muse'.")

    acts = manifest.get("acts") or []
    if not acts:
        raise ValueError("Manifest must contain a non-empty 'acts' list.")

    project_name = manifest.get("project_name") or manifest.get("name") or "MotionLock v0.4 Chain"
    fps = int(manifest.get("fps", 24))
    width = int(manifest.get("width", 1280))
    height = int(manifest.get("height", 720))

    backend: Any = None
    if not dry_run:
        if bname == "gflow":
            backend = GFlowBackend(
                model=manifest.get("model", "omni-1.2"),
                aspect=manifest.get("aspect", "16:9"),
                resolution=manifest.get("resolution", "720p"),
                max_credits=int(manifest.get("max_credits", 120)),
                project_name=project_name,
                project_id=manifest.get("project_id"),
                use_xvfb=bool(manifest.get("use_xvfb", True)),
            )
        else:
            backend = MuseCDPBackend(
                cdp_url=manifest.get("cdp_url", "http://127.0.0.1:19825"),
                timeout_sec=int(manifest.get("timeout_sec", 600)),
            )

    segment_paths: list[str] = []
    act_reports: list[dict[str, Any]] = []
    prev_last_frame: str | None = manifest.get("initial_frame")

    for idx, act in enumerate(acts):
        act_id = str(act.get("id") or f"act{idx + 1}")
        act_type = str(act.get("type") or ("anchor" if idx == 0 else "extend")).lower()
        seg_mp4 = out_root / f"{act_id}.mp4"
        seg_sheet = out_root / f"{act_id}_sheet.png"
        seg_last = out_root / f"{act_id}_lastframe.png"
        prompt = str(act.get("prompt") or "").strip()
        if not prompt:
            raise ValueError(f"Act '{act_id}' is missing a non-empty 'prompt'.")

        record: dict[str, Any] = {
            "id": act_id,
            "type": act_type,
            "backend": bname,
            "segment_mp4": str(seg_mp4),
            "sheet_png": str(seg_sheet),
            "last_frame_png": str(seg_last),
            "skipped": False,
        }

        if dry_run:
            record["status"] = "dry_run"
            record["input_last_frame"] = prev_last_frame
            act_reports.append(record)
            prev_last_frame = str(seg_last)
            continue

        if seg_mp4.exists() and seg_mp4.stat().st_size > 1024 and not force:
            record["skipped"] = True
        else:
            if act_type == "anchor":
                refs = act.get("ref_images") or []
                if bname == "gflow":
                    wb = act.get("whitebox_mp4")
                    if wb:
                        backend.render_anchor(
                            whitebox_mp4=wb,
                            prompt=prompt,
                            out_mp4=str(seg_mp4),
                            ref_images=refs,
                        )
                    elif act.get("initial_frame"):
                        backend.extend_from_last_frame(
                            last_frame_png=act["initial_frame"],
                            prompt=prompt,
                            out_mp4=str(seg_mp4),
                            duration=int(act.get("duration", 8)),
                            end_frame_png=act.get("end_frame"),
                        )
                    else:
                        raise ValueError(f"gflow anchor act '{act_id}' requires 'whitebox_mp4' or 'initial_frame'.")
                else:
                    sb = act.get("storyboard_png")
                    hero = refs[0] if refs else act.get("hero_ref_png")
                    if not sb or not hero:
                        raise ValueError(f"muse anchor act '{act_id}' requires 'storyboard_png' and 'ref_images[0]'.")
                    backend.render_anchor(
                        storyboard_png=sb,
                        hero_ref_png=hero,
                        prompt=prompt,
                        out_mp4=str(seg_mp4),
                        duration=int(act.get("duration", 6)),
                    )
            else:
                start_frame = act.get("initial_frame") or prev_last_frame
                if not start_frame or not Path(start_frame).exists():
                    raise FileNotFoundError(
                        f"Extend act '{act_id}' needs previous last frame PNG, but not found: {start_frame}"
                    )
                record["input_last_frame"] = str(start_frame)
                if bname == "gflow":
                    backend.extend_from_last_frame(
                        last_frame_png=str(start_frame),
                        prompt=prompt,
                        out_mp4=str(seg_mp4),
                        duration=int(act.get("duration", 8)),
                        end_frame_png=act.get("end_frame"),
                    )
                else:
                    backend.extend_from_last_frame(
                        last_frame_png=str(start_frame),
                        prompt=prompt,
                        out_mp4=str(seg_mp4),
                        duration=int(act.get("duration", 8)),
                        extra_refs=act.get("ref_images") or (),
                    )

        info = probe_video(seg_mp4)
        make_contact_sheet(seg_mp4, seg_sheet, cols=3, rows=2)
        extract_last_frame(seg_mp4, seg_last)

        record["meta"] = info
        record["status"] = "ok"
        act_reports.append(record)
        segment_paths.append(str(seg_mp4))
        prev_last_frame = str(seg_last)

    final_name = manifest.get("output_filename") or f"{manifest.get('name', 'chain')}_seamless.mp4"
    final_mp4 = out_root / final_name
    final_sheet = out_root / f"{final_mp4.stem}_12f.png"

    result: dict[str, Any] = {
        "name": manifest.get("name", "chain"),
        "backend": bname,
        "out_dir": str(out_root),
        "acts": act_reports,
    }

    if dry_run:
        result["status"] = "dry_run"
        result["final_mp4"] = str(final_mp4)
        return result

    final_meta = stitch_chain(
        segment_paths=segment_paths,
        out_mp4=final_mp4,
        fps=fps,
        width=width,
        height=height,
        drop_join_duplicate=bool(manifest.get("drop_join_duplicate", True)),
        audio_xfade_sec=float(manifest.get("audio_xfade_sec", 0.08)),
        loudnorm=bool(manifest.get("loudnorm", True)),
    )
    make_contact_sheet(final_mp4, final_sheet, cols=4, rows=3)

    result["status"] = "ok"
    result["final_mp4"] = str(final_mp4)
    result["final_sheet_png"] = str(final_sheet)
    result["final_meta"] = final_meta

    report_path = out_root / "chain_report.json"
    report_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    result["report_json"] = str(report_path)
    return result
