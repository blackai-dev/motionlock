#!/usr/bin/env python3
"""
MotionLock v0.4 — Hardened Story-Chain Orchestrator (MIT)

Single source of truth called by BOTH `chain/cli.py` and `chain/mcp_server.py`.
Engineering guarantees:
  1. Strict path confinement: act IDs and output filenames cannot escape `out_dir`.
  2. True total budget cap (`max_total_credits`): splits/tracks remaining budget across
     all non-skipped acts so total worst-case spend can never exceed manifest budget.
  3. Input-fingerprint cache invalidation (`<act_id>.meta.json`): skips regeneration ONLY
     when segment MP4 exists AND SHA-256 fingerprint of prompt, settings, and every input
     file matches verbatim.
  4. Full upfront validation in BOTH `dry_run=True` and live runs.
  5. Seam RGB MAE verification (`stitch_chain` under `drop_join_duplicate='auto'`).
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

from .backends import GFlowBackend, MuseCDPBackend
from .ffmpeg_utils import extract_last_frame, make_contact_sheet, probe_video, stitch_chain

_SAFE_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


def _safe_child_path(out_root: Path, filename: str, label: str) -> Path:
    if not filename or not _SAFE_NAME_RE.match(filename) or ".." in filename or "/" in filename or "\\" in filename:
        raise ValueError(f"Unsafe {label} '{filename}': must match [A-Za-z0-9._-] without path traversal.")
    resolved = (out_root / filename).resolve()
    if not resolved.is_relative_to(out_root):
        raise ValueError(f"Path escape blocked for {label}: {filename}")
    return resolved


def _file_sha256(path: str | Path | None) -> str | None:
    if not path:
        return None
    p = Path(path)
    if not p.exists() or not p.is_file():
        return f"MISSING:{p}"
    h = hashlib.sha256()
    with p.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def compute_act_fingerprint(
    manifest: dict[str, Any],
    act: dict[str, Any],
    bname: str,
    act_type: str,
    input_last_frame: str | None,
) -> str:
    """Compute deterministic SHA-256 fingerprint of an act's full inputs & parameters."""
    refs = act.get("ref_images") or []
    payload = {
        "schema": "motionlock-v0.4-fp1",
        "backend": bname,
        "model": manifest.get("model", "omni-1.2") if bname == "gflow" else "muse",
        "aspect": manifest.get("aspect", "16:9"),
        "resolution": manifest.get("resolution", "720p"),
        "type": act_type,
        "prompt": str(act.get("prompt") or "").strip(),
        "duration": int(act.get("duration", 6 if act_type == "anchor" else 8)),
        "whitebox_sha256": _file_sha256(act.get("whitebox_mp4")),
        "storyboard_sha256": _file_sha256(act.get("storyboard_png")),
        "initial_frame_sha256": _file_sha256(act.get("initial_frame") or input_last_frame),
        "end_frame_sha256": _file_sha256(act.get("end_frame")),
        "ref_sha256s": [_file_sha256(r) for r in refs],
    }
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _resolve_budget(manifest: dict[str, Any], n_acts: int) -> tuple[int, int]:
    """
    Return (max_total_credits, default_per_act_cap).
    Supports `max_total_credits` (preferred) + optional `max_credits_per_act`.
    Legacy `max_credits` alone is treated conservatively as `max_total_credits` so total spend never overshoots.
    """
    if "max_total_credits" in manifest:
        total = int(manifest["max_total_credits"])
    elif "max_credits" in manifest:
        total = int(manifest["max_credits"])
    else:
        total = 150
    if total <= 0:
        raise ValueError(f"max_total_credits must be > 0, got {total}")

    if "max_credits_per_act" in manifest:
        per_act = int(manifest["max_credits_per_act"])
    else:
        per_act = max(1, total // max(1, n_acts))
    if per_act <= 0:
        raise ValueError(f"max_credits_per_act must be > 0, got {per_act}")
    return total, per_act


def validate_manifest(
    manifest: dict[str, Any],
    out_root: Path,
    bname: str,
) -> tuple[Path, int, int, list[dict[str, Any]]]:
    """Validate manifest structure, safe paths, input files, act types, and credit budget upfront."""
    if bname not in ("gflow", "muse"):
        raise ValueError(f"Unsupported backend '{bname}'. Choose 'gflow' or 'muse'.")

    acts = manifest.get("acts")
    if not isinstance(acts, list) or not acts:
        raise ValueError("Manifest must contain a non-empty 'acts' list.")

    chain_name = str(manifest.get("name") or "chain")
    _safe_child_path(out_root, chain_name, "manifest.name")
    final_name = str(manifest.get("output_filename") or f"{chain_name}_seamless.mp4")
    final_mp4 = _safe_child_path(out_root, final_name, "manifest.output_filename")

    max_total, default_per_act = _resolve_budget(manifest, len(acts))
    seen_ids: set[str] = set()
    validated: list[dict[str, Any]] = []
    explicit_budget_sum = 0

    for idx, act in enumerate(acts):
        if not isinstance(act, dict):
            raise ValueError(f"Act at index {idx} must be an object.")
        act_id = str(act.get("id") or f"act{idx + 1}")
        _safe_child_path(out_root, f"{act_id}.mp4", f"acts[{idx}].id")
        if act_id in seen_ids:
            raise ValueError(f"Duplicate act id '{act_id}'.")
        seen_ids.add(act_id)

        act_type = str(act.get("type") or ("anchor" if idx == 0 else "extend")).lower()
        if act_type not in ("anchor", "extend"):
            raise ValueError(f"Act '{act_id}' has invalid type '{act_type}'. Must be 'anchor' or 'extend'.")

        prompt = str(act.get("prompt") or "").strip()
        if not prompt:
            raise ValueError(f"Act '{act_id}' is missing a non-empty 'prompt'.")

        refs = act.get("ref_images") or []
        for r in refs:
            if not Path(r).exists():
                raise FileNotFoundError(f"Act '{act_id}' ref_image not found: {r}")

        if act.get("end_frame") and not Path(act["end_frame"]).exists():
            raise FileNotFoundError(f"Act '{act_id}' end_frame not found: {act['end_frame']}")

        if act_type == "anchor":
            if bname == "gflow":
                wb = act.get("whitebox_mp4")
                init_f = act.get("initial_frame")
                if wb:
                    if not Path(wb).exists():
                        raise FileNotFoundError(f"Act '{act_id}' whitebox_mp4 not found: {wb}")
                elif init_f:
                    if not Path(init_f).exists():
                        raise FileNotFoundError(f"Act '{act_id}' initial_frame not found: {init_f}")
                else:
                    raise ValueError(f"gflow anchor act '{act_id}' requires 'whitebox_mp4' or 'initial_frame'.")
            else:
                sb = act.get("storyboard_png")
                hero = refs[0] if refs else act.get("hero_ref_png")
                if not sb or not hero:
                    raise ValueError(f"muse anchor act '{act_id}' requires 'storyboard_png' and 'ref_images[0]'.")
                if not Path(sb).exists():
                    raise FileNotFoundError(f"Act '{act_id}' storyboard_png not found: {sb}")
                if not Path(hero).exists():
                    raise FileNotFoundError(f"Act '{act_id}' hero reference not found: {hero}")
        else:
            if idx == 0 and not (act.get("initial_frame") or manifest.get("initial_frame")):
                raise ValueError(f"First act '{act_id}' is type 'extend' without 'initial_frame'.")
            if act.get("initial_frame") and not Path(act["initial_frame"]).exists():
                raise FileNotFoundError(f"Act '{act_id}' initial_frame not found: {act['initial_frame']}")

        act_cap = int(act["max_credits"]) if "max_credits" in act else default_per_act
        if act_cap <= 0:
            raise ValueError(f"Act '{act_id}' max_credits must be > 0, got {act_cap}")
        explicit_budget_sum += act_cap
        validated.append({"id": act_id, "type": act_type, "cap": act_cap, "raw": act})

    if bname == "gflow" and len(acts) > 1 and all("max_credits" in a for a in acts) and explicit_budget_sum > max_total:
        raise ValueError(
            f"Sum of per-act max_credits ({explicit_budget_sum}) exceeds manifest max_total_credits ({max_total})."
        )

    return final_mp4, max_total, default_per_act, validated


def run_story_chain(
    manifest: dict[str, Any],
    out_dir: str | Path,
    backend_name: str | None = None,
    force: bool = False,
    dry_run: bool = False,
    backend_override: Any = None,
) -> dict[str, Any]:
    """Execute a MotionLock v0.4 story manifest end-to-end with budget cap, fingerprint cache, and seam checks."""
    out_root = Path(out_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    bname = (backend_name or manifest.get("backend") or "gflow").lower()
    final_mp4, max_total_credits, default_per_act_cap, validated_acts = validate_manifest(manifest, out_root, bname)

    project_name = manifest.get("project_name") or manifest.get("name") or "MotionLock v0.4 Chain"
    fps = int(manifest.get("fps", 24))
    width = int(manifest.get("width", 1280))
    height = int(manifest.get("height", 720))

    backend: Any = backend_override
    if not dry_run and backend is None:
        if bname == "gflow":
            backend = GFlowBackend(
                model=manifest.get("model", "omni-1.2"),
                aspect=manifest.get("aspect", "16:9"),
                resolution=manifest.get("resolution", "720p"),
                max_credits=default_per_act_cap,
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
    committed_budget = 0

    for item in validated_acts:
        act_id = item["id"]
        act_type = item["type"]
        act = item["raw"]
        seg_mp4 = _safe_child_path(out_root, f"{act_id}.mp4", "segment_mp4")
        seg_meta_json = _safe_child_path(out_root, f"{act_id}.meta.json", "segment_meta")
        seg_sheet = _safe_child_path(out_root, f"{act_id}_sheet.png", "segment_sheet")
        seg_last = _safe_child_path(out_root, f"{act_id}_lastframe.png", "segment_lastframe")
        prompt = str(act["prompt"]).strip()

        start_frame = act.get("initial_frame") or prev_last_frame
        fp = compute_act_fingerprint(manifest, act, bname, act_type, start_frame)

        cached_fp = None
        if seg_meta_json.exists():
            try:
                cached_fp = json.loads(seg_meta_json.read_text(encoding="utf-8")).get("fingerprint")
            except Exception:
                cached_fp = None

        can_reuse = (
            not force
            and seg_mp4.exists()
            and seg_mp4.stat().st_size > 1024
            and cached_fp == fp
        )

        remaining_budget = max(0, max_total_credits - committed_budget)
        act_budget_cap = min(item["cap"], remaining_budget) if bname == "gflow" else 0

        record: dict[str, Any] = {
            "id": act_id,
            "type": act_type,
            "backend": bname,
            "fingerprint": fp,
            "segment_mp4": str(seg_mp4),
            "sheet_png": str(seg_sheet),
            "last_frame_png": str(seg_last),
            "skipped": False,
            "budget_cap": 0 if can_reuse else act_budget_cap,
        }

        if dry_run:
            record["would_skip_cached"] = can_reuse
            record["status"] = "dry_run"
            record["input_last_frame"] = start_frame
            if not can_reuse and bname == "gflow":
                if act_budget_cap <= 0:
                    raise ValueError(f"Total budget ({max_total_credits}) exhausted before act '{act_id}'.")
                committed_budget += act_budget_cap
            act_reports.append(record)
            prev_last_frame = str(seg_last)
            continue

        if can_reuse:
            record["skipped"] = True
        else:
            if bname == "gflow":
                if act_budget_cap <= 0:
                    raise ValueError(
                        f"Total credit budget ({max_total_credits}) exhausted before act '{act_id}' "
                        f"(committed={committed_budget}). Increase max_total_credits to continue."
                    )
                committed_budget += act_budget_cap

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
                            max_credits=act_budget_cap,
                        )
                    else:
                        backend.extend_from_last_frame(
                            last_frame_png=act["initial_frame"],
                            prompt=prompt,
                            out_mp4=str(seg_mp4),
                            duration=int(act.get("duration", 8)),
                            end_frame_png=act.get("end_frame"),
                            max_credits=act_budget_cap,
                        )
                else:
                    sb = act["storyboard_png"]
                    hero = refs[0] if refs else act["hero_ref_png"]
                    backend.render_anchor(
                        storyboard_png=sb,
                        hero_ref_png=hero,
                        prompt=prompt,
                        out_mp4=str(seg_mp4),
                        duration=int(act.get("duration", 6)),
                    )
            else:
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
                        max_credits=act_budget_cap,
                    )
                else:
                    backend.extend_from_last_frame(
                        last_frame_png=str(start_frame),
                        prompt=prompt,
                        out_mp4=str(seg_mp4),
                        duration=int(act.get("duration", 8)),
                        extra_refs=act.get("ref_images") or (),
                    )

            seg_meta_json.write_text(
                json.dumps({"id": act_id, "fingerprint": fp, "budget_cap": act_budget_cap}, indent=2),
                encoding="utf-8",
            )

        info = probe_video(seg_mp4)
        make_contact_sheet(seg_mp4, seg_sheet, cols=3, rows=2)
        extract_last_frame(seg_mp4, seg_last)

        record["meta"] = info
        record["status"] = "ok"
        act_reports.append(record)
        segment_paths.append(str(seg_mp4))
        prev_last_frame = str(seg_last)

    final_sheet = _safe_child_path(out_root, f"{final_mp4.stem}_12f.png", "final_sheet")
    result: dict[str, Any] = {
        "name": manifest.get("name", "chain"),
        "backend": bname,
        "out_dir": str(out_root),
        "budget": {
            "max_total_credits": max_total_credits if bname == "gflow" else 0,
            "committed_budget_cap": committed_budget if bname == "gflow" else 0,
            "remaining_budget_cap": max(0, max_total_credits - committed_budget) if bname == "gflow" else 0,
        },
        "acts": act_reports,
    }

    if dry_run:
        result["status"] = "dry_run"
        result["final_mp4"] = str(final_mp4)
        return result

    drop_mode = manifest.get("drop_join_duplicate", "auto")
    final_meta = stitch_chain(
        segment_paths=segment_paths,
        out_mp4=final_mp4,
        fps=fps,
        width=width,
        height=height,
        drop_join_duplicate=drop_mode,
        seam_dup_threshold_mae=float(manifest.get("seam_dup_threshold_mae", 18.0)),
        audio_xfade_sec=float(manifest.get("audio_xfade_sec", 0.08)),
        loudnorm=bool(manifest.get("loudnorm", True)),
    )
    make_contact_sheet(final_mp4, final_sheet, cols=4, rows=3)

    result["status"] = "ok"
    result["final_mp4"] = str(final_mp4)
    result["final_sheet_png"] = str(final_sheet)
    result["final_meta"] = final_meta
    result["seams"] = final_meta.get("seams", [])

    report_path = out_root / "chain_report.json"
    report_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    result["report_json"] = str(report_path)
    return result
