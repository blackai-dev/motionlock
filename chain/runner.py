#!/usr/bin/env python3
"""
MotionLock v0.4 — Transactional Story-Chain Orchestrator (MIT)

Single source of truth called by BOTH `chain/cli.py` and `chain/mcp_server.py`.
Engineering guarantees:
  1. Strict path confinement: act IDs and output filenames cannot escape `out_dir`.
  2. Persistent total budget ledger (`budget_ledger.json`): reserves `act_budget_cap`
     BEFORE dispatching each backend call and keeps reservation on timeout/unknown charge
     across retries so cumulative allowed spend NEVER exceeds `max_total_credits`.
  3. Transactional atomic writes (`<act_id>.tmp.mp4` -> verify -> `os.replace`) +
     SHA-256 input-fingerprint caching (includes `hero_ref_png` and `scene_geometry`).
  4. Legacy safety guard: refuses to silently overwrite unfingerprinted legacy MP4s unless
     `force=True` or `adopt_legacy=True`.
  5. Full upfront validation (act types, durations, files, budget) + cascading `dry_run`.
  6. Immediate per-act seam RGB MAE check right after each act (optionally halts before
     spending credits on the next act when `fail_on_seam_warning=True`).
  7. Global `scene_geometry` spatial constraint auto-injected into every act prompt.
"""

from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import os
import re
import tempfile
import time
from pathlib import Path
from typing import Any, Iterator

from .backends import GFlowBackend, MuseCDPBackend
from .ffmpeg_utils import (
    extract_first_frame,
    extract_last_frame,
    make_contact_sheet,
    measure_seam_mae,
    probe_video,
    stitch_chain,
)

_SAFE_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


def _safe_child_path(out_root: Path, filename: str, label: str) -> Path:
    if not filename or not _SAFE_NAME_RE.match(filename) or ".." in filename or "/" in filename or "\\" in filename:
        raise ValueError(f"Unsafe {label} '{filename}': must match [A-Za-z0-9._-] without path traversal.")
    resolved = (out_root / filename).resolve()
    if not resolved.is_relative_to(out_root):
        raise ValueError(f"Path escape blocked for {label}: {filename}")
    return resolved


def _atomic_write_json(path: Path, obj: dict[str, Any]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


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


def _compose_prompt(manifest: dict[str, Any], act: dict[str, Any]) -> str:
    base = str(act.get("prompt") or "").strip()
    geom = str(manifest.get("scene_geometry") or "").strip()
    if geom and geom not in base:
        return f"{base}\n\nSCENE GEOMETRY LOCK: {geom}"
    return base


def compute_act_fingerprint(
    manifest: dict[str, Any],
    act: dict[str, Any],
    bname: str,
    act_type: str,
    input_last_frame: str | None,
    _legacy_anchor_tail: bool = False,
) -> str:
    """Compute deterministic SHA-256 fingerprint of an act's full inputs, refs, and parameters.

    `input_last_frame` (the previous act's tail) is hashed ONLY for acts that consume it, i.e. extends. An anchor
    renders from its own whitebox/storyboard/initial_frame, so its cache must not depend on the previous act.
    `_legacy_anchor_tail=True` reproduces the pre-fix hash (tail always included) and exists only to recognise
    old cache metadata for migration.
    """
    refs = act.get("ref_images") or []
    consumed_tail = input_last_frame if (act_type == "extend" or _legacy_anchor_tail) else None
    payload = {
        "schema": "motionlock-v0.4-fp2",
        "backend": bname,
        "model": manifest.get("model", "omni-1.2") if bname == "gflow" else "muse",
        "aspect": manifest.get("aspect", "16:9"),
        "resolution": manifest.get("resolution", "720p"),
        "scene_geometry": str(manifest.get("scene_geometry") or "").strip(),
        "type": act_type,
        "prompt": _compose_prompt(manifest, act),
        "duration": int(act.get("duration", 6 if act_type == "anchor" else 8)),
        "whitebox_sha256": _file_sha256(act.get("whitebox_mp4")),
        "storyboard_sha256": _file_sha256(act.get("storyboard_png")),
        "hero_ref_sha256": _file_sha256(act.get("hero_ref_png")),
        "initial_frame_sha256": _file_sha256(act.get("initial_frame") or consumed_tail),
        "end_frame_sha256": _file_sha256(act.get("end_frame")),
        "ref_sha256s": [_file_sha256(r) for r in refs],
    }
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _consumed_input_paths(act: dict[str, Any]) -> list[Path]:
    """Every local file an act reads. Used to detect inputs that an upstream act is about to overwrite."""
    keys = ("whitebox_mp4", "storyboard_png", "hero_ref_png", "initial_frame", "end_frame")
    raw = [act.get(k) for k in keys] + list(act.get("ref_images") or [])
    return [Path(r).resolve() for r in raw if r]


def _validate_duration(bname: str, model: str, act_id: str, act_type: str, duration: Any, has_end_frame: bool) -> int:
    try:
        dur = int(duration)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Act '{act_id}' duration must be an integer, got {duration!r}") from exc
    if dur <= 0:
        raise ValueError(f"Act '{act_id}' duration must be > 0, got {dur}")
    if bname == "gflow" and act_type == "extend":
        if model in ("omni-1.2", "omni-1.2-flash"):
            hi = 10 if has_end_frame else 15
            if not (3 <= dur <= hi):
                raise ValueError(f"Act '{act_id}' duration {dur} invalid for {model} (allowed: 3..{hi})")
        elif model == "omni-flash":
            if dur not in (4, 6, 8, 10):
                raise ValueError(f"Act '{act_id}' duration {dur} invalid for omni-flash (allowed: 4, 6, 8, 10)")
        elif model.startswith("veo"):
            if dur not in (4, 6, 8):
                raise ValueError(f"Act '{act_id}' duration {dur} invalid for {model} (allowed: 4, 6, 8)")
    elif bname == "muse":
        if not (3 <= dur <= 12):
            raise ValueError(f"Act '{act_id}' duration {dur} out of safe Muse segment range (3..12)")
    return dur


def _resolve_budget(manifest: dict[str, Any], n_acts: int) -> tuple[int, int]:
    """
    Return (max_total_credits, default_per_act_cap).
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


def _load_ledger(ledger_path: Path) -> dict[str, Any]:
    """Load the budget ledger. FAIL CLOSED: an unreadable ledger must never silently reset spent budget to zero."""
    if not ledger_path.exists():
        return {"schema": "motionlock-budget-ledger-v1", "entries": []}
    try:
        data = json.loads(ledger_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise RuntimeError(
            f"Budget ledger {ledger_path} is unreadable/corrupt ({exc}). Refusing to run because spent budget is unknown. "
            "Restore it from backup or inspect it manually (delete only if you are sure nothing was charged)."
        ) from exc
    if not (isinstance(data, dict) and isinstance(data.get("entries"), list)):
        raise RuntimeError(
            f"Budget ledger {ledger_path} has an unexpected structure. Refusing to run; inspect or restore it manually."
        )
    for index, entry in enumerate(data["entries"]):
        if (
            not isinstance(entry, dict)
            or entry.get("status") not in ("reserved", "succeeded", "failed_unknown_charge")
            or type(entry.get("cap")) is not int
            or entry["cap"] <= 0
        ):
            raise RuntimeError(
                f"Budget ledger {ledger_path} has an invalid entry at index {index}. "
                "Refusing to run because spent budget is unknown; inspect or restore it manually."
            )
    return data


@contextlib.contextmanager
def _exclusive_run_lock(lock_path: Path) -> Iterator[None]:
    """Single-writer lock per out_dir so two concurrent runs cannot both reserve the same remaining budget."""
    with open(lock_path, "a+") as fh:
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError(
                f"Another MotionLock run is already using this out_dir ({lock_path.name} is locked). "
                "Wait for it to finish; concurrent runs would double-spend the shared budget."
            ) from exc
        try:
            yield
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def _ledger_committed_total(ledger: dict[str, Any]) -> int:
    """Sum reserved, succeeded, and unknown-charge caps across ALL runs so retries never exceed total budget."""
    return sum(entry["cap"] for entry in ledger["entries"])


def validate_manifest(
    manifest: dict[str, Any],
    out_root: Path,
    bname: str,
) -> tuple[Path, int, int, list[dict[str, Any]]]:
    """Validate manifest structure, safe paths, input files, act types, durations, and credit budget upfront."""
    if bname not in ("gflow", "muse"):
        raise ValueError(f"Unsupported backend '{bname}'. Choose 'gflow' or 'muse'.")

    acts = manifest.get("acts")
    if not isinstance(acts, list) or not acts:
        raise ValueError("Manifest must contain a non-empty 'acts' list.")

    chain_name = str(manifest.get("name") or "chain")
    _safe_child_path(out_root, chain_name, "manifest.name")
    final_name = str(manifest.get("output_filename") or f"{chain_name}_seamless.mp4")
    final_mp4 = _safe_child_path(out_root, final_name, "manifest.output_filename")

    if manifest.get("initial_frame") and not Path(manifest["initial_frame"]).exists():
        raise FileNotFoundError(f"manifest initial_frame not found: {manifest['initial_frame']}")

    model = str(manifest.get("model", "omni-1.2"))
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

        dur_default = 6 if act_type == "anchor" else 8
        # gflow anchors WITHOUT whitebox_mp4 call extend_from_last_frame(duration=...) so they need the same limits
        extend_like = act_type == "extend" or (bname == "gflow" and not act.get("whitebox_mp4"))
        dur = _validate_duration(
            bname, model, act_id, "extend" if extend_like else act_type, act.get("duration", dur_default), bool(act.get("end_frame"))
        )

        refs = act.get("ref_images") or []
        for r in refs:
            if not Path(r).exists():
                raise FileNotFoundError(f"Act '{act_id}' ref_image not found: {r}")

        if act.get("hero_ref_png") and not Path(act["hero_ref_png"]).exists():
            raise FileNotFoundError(f"Act '{act_id}' hero_ref_png not found: {act['hero_ref_png']}")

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
                    raise ValueError(f"muse anchor act '{act_id}' requires 'storyboard_png' and 'ref_images[0]' or 'hero_ref_png'.")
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
        validated.append({"id": act_id, "type": act_type, "duration": dur, "cap": act_cap, "raw": act})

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
    adopt_legacy: bool = False,
    fail_on_seam_warning: bool | None = None,
    backend_override: Any = None,
) -> dict[str, Any]:
    """Execute a MotionLock v0.4 story manifest end-to-end with transactional budget, atomic cache, and per-act seam gate.

    A real run takes an exclusive per-out_dir lock and first executes a full no-spend preflight (same planner as
    `dry_run=True`: legacy guard, cascade, worst-case budget) over ALL acts, so any foreseeable failure is raised
    BEFORE the first backend call.
    """
    kwargs: dict[str, Any] = dict(
        manifest=manifest, out_dir=out_dir, backend_name=backend_name, force=force,
        adopt_legacy=adopt_legacy, fail_on_seam_warning=fail_on_seam_warning, backend_override=backend_override,
    )
    if dry_run:
        return _preflight(**kwargs)
    out_root = Path(out_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    with _exclusive_run_lock(out_root / ".motionlock.lock"):
        _preflight(**kwargs)  # raises before any paid call
        return _run_story_chain_impl(dry_run=False, **kwargs)


def _preflight(**kwargs: Any) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="motionlock-preflight-") as scratch:
        return _run_story_chain_impl(dry_run=True, preflight_scratch=Path(scratch), **kwargs)


def _run_story_chain_impl(
    manifest: dict[str, Any],
    out_dir: str | Path,
    backend_name: str | None,
    force: bool,
    dry_run: bool,
    adopt_legacy: bool,
    fail_on_seam_warning: bool | None,
    backend_override: Any,
    preflight_scratch: Path | None = None,
) -> dict[str, Any]:
    out_root = Path(out_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    bname = (backend_name or manifest.get("backend") or "gflow").lower()
    final_mp4, max_total_credits, default_per_act_cap, validated_acts = validate_manifest(manifest, out_root, bname)

    project_name = manifest.get("project_name") or manifest.get("name") or "MotionLock v0.4 Chain"
    fps = int(manifest.get("fps", 24))
    width = int(manifest.get("width", 1280))
    height = int(manifest.get("height", 720))
    seam_thresh = float(manifest.get("seam_dup_threshold_mae", 18.0))
    # Seam gate defaults ON for paid gflow chains (halt before paying for the next act); explicit arg > manifest > default.
    if fail_on_seam_warning is not None:
        halt_on_seam = bool(fail_on_seam_warning)
    else:
        halt_on_seam = bool(manifest.get("fail_on_seam_warning", bname == "gflow"))

    ledger_path = _safe_child_path(out_root, "budget_ledger.json", "budget_ledger")
    ledger = _load_ledger(ledger_path)
    prior_committed = _ledger_committed_total(ledger)
    sim_committed = prior_committed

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
    # Preflight may hash a scratch tail that differs from the saved PNG; reports must still show the saved path.
    prev_tail_for_fp = prev_last_frame
    prev_act_regenerated = False
    # Outputs (mp4 / sheet / last frame) of acts scheduled to regenerate; a later act that reads one of them is stale
    regenerating_outputs: set[Path] = set()

    for idx, item in enumerate(validated_acts):
        act_id = item["id"]
        act_type = item["type"]
        act_dur = item["duration"]
        act = item["raw"]
        seg_mp4 = _safe_child_path(out_root, f"{act_id}.mp4", "segment_mp4")
        seg_tmp_mp4 = _safe_child_path(out_root, f"{act_id}.tmp.mp4", "segment_tmp_mp4")
        seg_meta_json = _safe_child_path(out_root, f"{act_id}.meta.json", "segment_meta")
        seg_sheet = _safe_child_path(out_root, f"{act_id}_sheet.png", "segment_sheet")
        seg_last = _safe_child_path(out_root, f"{act_id}_lastframe.png", "segment_lastframe")
        prompt = _compose_prompt(manifest, act)

        uses_prev_tail = (act_type == "extend") and not act.get("initial_frame")
        start_frame = act.get("initial_frame") or prev_last_frame
        fp_tail = act.get("initial_frame") or prev_tail_for_fp
        fp = compute_act_fingerprint(manifest, act, bname, act_type, fp_tail)

        has_existing_mp4 = seg_mp4.exists() and seg_mp4.stat().st_size > 1024
        cached_fp = None
        cached_meta: dict[str, Any] = {}
        if seg_meta_json.exists():
            try:
                loaded = json.loads(seg_meta_json.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    cached_meta = loaded
                    cached_fp = loaded.get("fingerprint")
            except Exception:
                cached_fp = None

        # This act is stale if it consumes the previous act's regenerated tail frame, OR reads any file (e.g. a
        # ref_image pointing at a1_lastframe.png) that an upstream act scheduled to regenerate is about to overwrite.
        reads_regenerating_output = any(pth in regenerating_outputs for pth in _consumed_input_paths(act))
        cascaded = (prev_act_regenerated and uses_prev_tail) or reads_regenerating_output

        # Legacy safety guard: unfingerprinted MP4 present without .meta.json
        if has_existing_mp4 and cached_fp is None and not force:
            if adopt_legacy:
                if not cascaded:
                    # Adopt ONLY when the clip will really be reused; a cascaded regen must not leave old MP4 + new meta
                    if not dry_run:
                        _atomic_write_json(seg_meta_json, {"id": act_id, "fingerprint": fp, "adopted_legacy": True})
                    cached_fp = fp
            else:
                raise RuntimeError(
                    f"Legacy unfingerprinted video detected at {seg_mp4} (no {seg_meta_json.name}). "
                    "Refusing to silently spend credits overwriting it. Re-run with --adopt-legacy to keep it "
                    "or --force to regenerate."
                )

        # Migration of caches written before independent anchors stopped hashing the previous tail: accept the old
        # fingerprint only if EVERY old input (tail included) is still byte-identical right now, so reuse is provably
        # safe, and only when nothing upstream is regenerating (then the tail would differ between preflight and run).
        migrate_legacy = False
        if (act_type == "anchor" and start_frame and not cascaded and not prev_act_regenerated
                and cached_fp is not None and cached_fp != fp):
            legacy_fp = compute_act_fingerprint(manifest, act, bname, act_type, fp_tail, _legacy_anchor_tail=True)
            migrate_legacy = legacy_fp != fp and cached_fp == legacy_fp

        can_reuse = (not force) and (not cascaded) and has_existing_mp4 and (cached_fp == fp or migrate_legacy)
        migrate_legacy = migrate_legacy and can_reuse
        if not can_reuse:
            regenerating_outputs.update({seg_mp4.resolve(), seg_last.resolve(), seg_sheet.resolve()})

        current_committed = sim_committed if dry_run else _ledger_committed_total(ledger)
        remaining_budget = max(0, max_total_credits - current_committed)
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
            record["cascaded_invalidation"] = cascaded
            record["status"] = "dry_run"
            if act_type == "extend":
                record["input_last_frame"] = start_frame
            record["migrates_legacy_fingerprint"] = migrate_legacy
            prev_act_regenerated = not can_reuse
            if not can_reuse:
                if bname == "gflow":
                    if act_budget_cap <= 0:
                        raise ValueError(
                            f"Total credit budget ({max_total_credits}) exhausted before act '{act_id}' "
                            f"(committed={sim_committed})."
                        )
                    sim_committed += act_budget_cap
            act_reports.append(record)
            prev_last_frame = prev_tail_for_fp = str(seg_last)
            if can_reuse:
                # A real run re-derives the tail and contact sheet from the reused MP4. If they differ from the saved
                # PNGs (e.g. an interrupted commit), downstream acts hash the new files, so the preflight must too.
                real_tail = extract_last_frame(seg_mp4, preflight_scratch / f"{act_id}_tail.png")
                if _file_sha256(real_tail) != _file_sha256(seg_last):
                    prev_tail_for_fp = real_tail
                    regenerating_outputs.add(seg_last.resolve())
                real_sheet = make_contact_sheet(seg_mp4, preflight_scratch / f"{act_id}_sheet.png", cols=3, rows=2)
                if _file_sha256(real_sheet) != _file_sha256(seg_sheet):
                    regenerating_outputs.add(seg_sheet.resolve())
            continue

        if can_reuse:
            prev_act_regenerated = False
            record["skipped"] = True
            if migrate_legacy:
                _atomic_write_json(
                    seg_meta_json,
                    {**cached_meta, "id": act_id, "fingerprint": fp, "migrated_legacy_fingerprint": True},
                )
                record["migrated_legacy_fingerprint"] = True
        else:
            prev_act_regenerated = True
            # Local preconditions are checked BEFORE reserving credits so a missing file never burns budget
            if act_type == "extend" and (not start_frame or not Path(start_frame).exists()):
                raise FileNotFoundError(
                    f"Extend act '{act_id}' needs previous last frame PNG, but not found: {start_frame}"
                )
            ledger_entry: dict[str, Any] | None = None
            if bname == "gflow":
                if act_budget_cap <= 0:
                    raise ValueError(
                        f"Total credit budget ({max_total_credits}) exhausted before act '{act_id}' "
                        f"(ledger committed={current_committed}). Increase max_total_credits to continue."
                    )
                ledger_entry = {
                    "id": act_id,
                    "cap": act_budget_cap,
                    "status": "reserved",
                    "timestamp": round(time.time(), 3),
                }
                ledger["entries"].append(ledger_entry)
                _atomic_write_json(ledger_path, ledger)

            if seg_tmp_mp4.exists():
                seg_tmp_mp4.unlink()

            try:
                if act_type == "anchor":
                    refs = act.get("ref_images") or []
                    if bname == "gflow":
                        wb = act.get("whitebox_mp4")
                        if wb:
                            backend.render_anchor(
                                whitebox_mp4=wb,
                                prompt=prompt,
                                out_mp4=str(seg_tmp_mp4),
                                ref_images=refs,
                                max_credits=act_budget_cap,
                            )
                        else:
                            backend.extend_from_last_frame(
                                last_frame_png=act["initial_frame"],
                                prompt=prompt,
                                out_mp4=str(seg_tmp_mp4),
                                duration=act_dur,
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
                            out_mp4=str(seg_tmp_mp4),
                            duration=act_dur,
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
                            out_mp4=str(seg_tmp_mp4),
                            duration=act_dur,
                            end_frame_png=act.get("end_frame"),
                            max_credits=act_budget_cap,
                        )
                    else:
                        backend.extend_from_last_frame(
                            last_frame_png=str(start_frame),
                            prompt=prompt,
                            out_mp4=str(seg_tmp_mp4),
                            duration=act_dur,
                            extra_refs=act.get("ref_images") or (),
                        )

                probe_video(seg_tmp_mp4)
                # Remove the old fingerprint before replacing the video to prevent mismatched pairs.
                seg_meta_json.unlink(missing_ok=True)
                os.replace(seg_tmp_mp4, seg_mp4)
                _atomic_write_json(seg_meta_json, {"id": act_id, "fingerprint": fp, "budget_cap": act_budget_cap})
                if ledger_entry is not None:
                    ledger_entry["status"] = "succeeded"
                    _atomic_write_json(ledger_path, ledger)
            except Exception as exc:
                if seg_tmp_mp4.exists():
                    seg_tmp_mp4.unlink()
                if ledger_entry is not None:
                    # Keep reservation conservatively on timeout/unknown failure so retries never overshoot budget
                    ledger_entry["status"] = "failed_unknown_charge"
                    ledger_entry["error"] = str(exc)[:300]
                    _atomic_write_json(ledger_path, ledger)
                raise

        info = probe_video(seg_mp4)
        make_contact_sheet(seg_mp4, seg_sheet, cols=3, rows=2)
        extract_last_frame(seg_mp4, seg_last)

        # Immediate per-act seam check BEFORE dispatching Act k+1 (only for tail-continuation acts;
        # a fresh whitebox/initial_frame scene is an intentional cut, not a seam)
        if idx > 0 and uses_prev_tail and start_frame and Path(start_frame).exists():
            with tempfile.TemporaryDirectory() as td:
                first_png = extract_first_frame(seg_mp4, Path(td) / "first.png")
                seam_mae = measure_seam_mae(start_frame, first_png)
            record["seam_mae_rgb"] = seam_mae
            record["seam_warning"] = seam_mae > seam_thresh
            if halt_on_seam and seam_mae > seam_thresh:
                raise RuntimeError(
                    f"Per-act seam gate halted after '{act_id}': seam RGB MAE={seam_mae} > {seam_thresh}. "
                    f"Inspect {seg_sheet} before spending credits on subsequent acts."
                )

        record["meta"] = info
        record["status"] = "ok"
        act_reports.append(record)
        segment_paths.append(str(seg_mp4))
        prev_last_frame = prev_tail_for_fp = str(seg_last)

    final_sheet = _safe_child_path(out_root, f"{final_mp4.stem}_12f.png", "final_sheet")
    committed_now = sim_committed if dry_run else _ledger_committed_total(ledger)
    result: dict[str, Any] = {
        "name": manifest.get("name", "chain"),
        "backend": bname,
        "out_dir": str(out_root),
        "budget": {
            "max_total_credits": max_total_credits if bname == "gflow" else 0,
            "committed_budget_cap": committed_now if bname == "gflow" else 0,
            "remaining_budget_cap": max(0, max_total_credits - committed_now) if bname == "gflow" else 0,
            "ledger_json": str(ledger_path) if bname == "gflow" else None,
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
        seam_dup_threshold_mae=seam_thresh,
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
    _atomic_write_json(report_path, result)
    result["report_json"] = str(report_path)
    return result
