#!/usr/bin/env python3
"""
MotionLock v0.4 — Dual-Backend Runners (Google Flow CLI + Muse Chrome CDP, MIT)

Both backends operate cleanly with zero stored credentials and zero focus stealing:
  - GFlowBackend: drives official `gflow` CLI (`video edit` for 3D white-model anchor,
                  `video i2v --initial-frame` or `video extend` for tail-frame chaining).
                  Automatically wraps in `xvfb-run` on Linux so headed browsers never pop
                  onto the user's desktop.
  - MuseCDPBackend: connects to the user's own already-signed-in Chrome CDP session
                    (`--cdp-url`, default http://127.0.0.1:19825), reuses the existing
                    muse.ai tab without calling new_page() or bring_to_front(), uploads
                    the local ffmpeg-extracted last_frame.png as pixel-exact first_frame,
                    waits for HD output (width >= 1000, ignoring 480x480 avatar animations),
                    and downloads via in-page fetch().
"""

from __future__ import annotations

import base64
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Sequence


def _wrap_xvfb(cmd: list[str], use_xvfb: bool = True) -> list[str]:
    if use_xvfb and platform.system() == "Linux" and shutil.which("xvfb-run"):
        return ["xvfb-run", "-a", "-s", "-screen 0 1440x900x24", *cmd]
    return cmd


class GFlowBackend:
    """Google Flow CLI backend (requires `gflow` >= 0.111.0 installed and signed in)."""

    def __init__(
        self,
        model: str = "omni-1.2",
        aspect: str = "16:9",
        resolution: str = "720p",
        max_credits: int = 120,
        project_name: str | None = None,
        project_id: str | None = None,
        use_xvfb: bool = True,
    ):
        self.model = model
        self.aspect = aspect
        self.resolution = resolution
        self.max_credits = max_credits
        self.project_name = project_name
        self.project_id = project_id
        self.use_xvfb = use_xvfb

    def _run_gflow(self, args: list[str]) -> str:
        gflow_bin = shutil.which("gflow")
        if not gflow_bin:
            raise FileNotFoundError("`gflow` CLI not found on PATH. Install gflow-cli >= 0.111.0 first.")
        cmd = _wrap_xvfb([gflow_bin, *args], use_xvfb=self.use_xvfb)
        # Stream live progress to stderr so long Flow renders never appear silent
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        lines: list[str] = []
        assert proc.stdout is not None
        for line in proc.stdout:
            lines.append(line)
            sys.stderr.write(f"[gflow] {line}")
            sys.stderr.flush()
        proc.wait()
        output = "".join(lines)
        if proc.returncode != 0:
            raise RuntimeError(f"gflow exited with code {proc.returncode}:\n{output[-1200:]}")
        return output

    def build_anchor_args(
        self,
        whitebox_mp4: str,
        prompt: str,
        out_mp4: str,
        ref_images: Sequence[str] = (),
        max_credits: int | None = None,
    ) -> list[str]:
        cap = self.max_credits if max_credits is None else int(max_credits)
        args = [
            "video", "edit", str(Path(whitebox_mp4).resolve()), prompt,
            "--model", self.model,
            "--aspect", self.aspect,
            "--resolution", self.resolution,
            "--max-credits", str(cap),
            "--out-file", str(Path(out_mp4).resolve()),
        ]
        for ref in ref_images[:5]:
            args += ["--ref", str(Path(ref).resolve())]
        if self.project_id:
            args += ["--project", self.project_id]
        elif self.project_name:
            args += ["--project-name", self.project_name]
        return args

    def build_extend_args(
        self,
        last_frame_png: str,
        prompt: str,
        out_mp4: str,
        duration: int = 8,
        end_frame_png: str | None = None,
        max_credits: int | None = None,
    ) -> list[str]:
        cap = self.max_credits if max_credits is None else int(max_credits)
        args = [
            "video", "i2v",
            "--initial-frame", str(Path(last_frame_png).resolve()),
            prompt,
            "--model", self.model,
            "--aspect", self.aspect,
            "--duration", str(int(duration)),
            "--max-credits", str(cap),
            "--out-file", str(Path(out_mp4).resolve()),
        ]
        if self.model in ("omni-1.2-flash", "omni-flash") and self.resolution:
            args += ["--resolution", self.resolution]
        if end_frame_png:
            args += ["--end-frame", str(Path(end_frame_png).resolve())]
        if self.project_id:
            args += ["--project", self.project_id]
        elif self.project_name:
            args += ["--project-name", self.project_name]
        return args

    def render_anchor(
        self,
        whitebox_mp4: str,
        prompt: str,
        out_mp4: str,
        ref_images: Sequence[str] = (),
        max_credits: int | None = None,
    ) -> str:
        """Act 1: Lock 3D white-model MP4 choreography & camera via `gflow video edit`."""
        op = Path(out_mp4)
        op.parent.mkdir(parents=True, exist_ok=True)
        args = self.build_anchor_args(whitebox_mp4, prompt, str(op), ref_images=ref_images, max_credits=max_credits)
        self._run_gflow(args)
        if not op.exists():
            raise RuntimeError(f"gflow video edit succeeded but output missing: {op}")
        return str(op.resolve())

    def extend_from_last_frame(
        self,
        last_frame_png: str,
        prompt: str,
        out_mp4: str,
        duration: int = 8,
        end_frame_png: str | None = None,
        max_credits: int | None = None,
    ) -> str:
        """Act 2..N: Tail-frame-anchored I2V continuation via `gflow video i2v --initial-frame`."""
        op = Path(out_mp4)
        op.parent.mkdir(parents=True, exist_ok=True)
        args = self.build_extend_args(
            last_frame_png, prompt, str(op), duration=duration, end_frame_png=end_frame_png, max_credits=max_credits
        )
        self._run_gflow(args)
        if not op.exists():
            raise RuntimeError(f"gflow video i2v succeeded but output missing: {op}")
        return str(op.resolve())


class MuseCDPBackend:
    """
    Cross-platform (macOS / Linux / Windows) Muse backend over Chrome CDP.
    Connects ONLY to an already-signed-in `https://muse.ai/` tab (zero credential storage,
    zero focus stealing — never calls new_page() or bring_to_front()).
    """

    def __init__(
        self,
        cdp_url: str = "http://127.0.0.1:19825",
        timeout_sec: int = 600,
        poll_interval_sec: int = 10,
    ):
        self.cdp_url = cdp_url
        self.timeout_sec = timeout_sec
        self.poll_interval_sec = poll_interval_sec

    def _send_and_download(
        self,
        attach_files: Sequence[str],
        prompt: str,
        marker: str,
        out_mp4: str,
        min_duration_sec: float = 4.0,
    ) -> str:
        from playwright.sync_api import sync_playwright

        op = Path(out_mp4)
        op.parent.mkdir(parents=True, exist_ok=True)
        full_prompt = f"{prompt.strip()}\n\n(marker: {marker})"

        with sync_playwright() as p:
            browser = p.chromium.connect_over_cdp(self.cdp_url)
            ctx = browser.contexts[0]
            pg = next((t for t in ctx.pages if "muse.ai" in t.url), None)
            if pg is None:
                raise RuntimeError(
                    f"No open https://muse.ai/ tab found on CDP {self.cdp_url}. "
                    "Open muse.ai in your signed-in Chrome profile first."
                )

            if attach_files:
                resolved = [str(Path(f).resolve()) for f in attach_files]
                pg.locator('input[type="file"]').last.set_input_files(resolved)
                time.sleep(2.5)

            ta = pg.locator('textarea[placeholder="Message"]').last
            ta.fill(full_prompt)
            time.sleep(0.8)

            clicked = pg.evaluate("""() => {
                const btn = Array.from(document.querySelectorAll('button')).find(
                    b => /send/i.test(b.getAttribute('aria-label') || '') && !b.disabled
                );
                if (btn) { btn.click(); return true; }
                return false;
            }""")
            if not clicked:
                ta.press("Enter")

            deadline = time.time() + self.timeout_sec
            video_url = None
            while time.time() < deadline:
                time.sleep(self.poll_interval_sec)
                hd_vids = pg.evaluate(
                    """(marker) => {
                        const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
                        let anchor = null;
                        while (walker.nextNode()) {
                            if (walker.currentNode.nodeValue && walker.currentNode.nodeValue.includes(marker)) {
                                anchor = walker.currentNode;
                            }
                        }
                        if (!anchor) return [];
                        const out = [];
                        for (const v of document.querySelectorAll('video')) {
                            if ((anchor.compareDocumentPosition(v) & Node.DOCUMENT_POSITION_FOLLOWING) && v.videoWidth >= 1000) {
                                const src = v.currentSrc || v.src || (v.querySelector('source')?.src) || '';
                                out.push({ src, dur: isFinite(v.duration) ? v.duration : -1, w: v.videoWidth, h: v.videoHeight });
                            }
                        }
                        return out;
                    }""",
                    marker,
                )
                ready = [v for v in hd_vids if v["src"] and v["dur"] >= min_duration_sec]
                if ready:
                    video_url = ready[-1]["src"]
                    break

            if not video_url:
                raise TimeoutError(f"Timed out after {self.timeout_sec}s waiting for Muse HD video ({marker})")

            time.sleep(1.5)
            b64 = pg.evaluate(
                """async (url) => {
                    const r = await fetch(url, {credentials: 'include'});
                    if (!r.ok) throw new Error('HTTP ' + r.status);
                    const blob = await r.blob();
                    return await new Promise((res, rej) => {
                        const fr = new FileReader();
                        fr.onload = () => res(fr.result.split(',')[1]);
                        fr.onerror = rej;
                        fr.readAsDataURL(blob);
                    });
                }""",
                video_url,
            )
            op.write_bytes(base64.b64decode(b64))
            return str(op.resolve())

    def render_anchor(
        self,
        storyboard_png: str,
        hero_ref_png: str,
        prompt: str,
        out_mp4: str,
        duration: int = 6,
    ) -> str:
        """Act 1 on Muse: feed 6-beat 3D white-model storyboard PNG + hero ref PNG."""
        marker = f"ML_ANCHOR_{int(time.time())}"
        anchor_prompt = (
            f"Generate ONE single continuous {duration}-second 1280x720 24fps 16:9 widescreen live-action video "
            "(NO split-screen, NO grid lines, NO borders, NO text).\n"
            "- Image 1 is the 6-beat 3D white-model choreography & camera storyboard.\n"
            "- Image 2 is the exact character & environment reference.\n\n"
            f"{prompt}"
        )
        return self._send_and_download([storyboard_png, hero_ref_png], anchor_prompt, marker, out_mp4)

    def extend_from_last_frame(
        self,
        last_frame_png: str,
        prompt: str,
        out_mp4: str,
        duration: int = 8,
        extra_refs: Sequence[str] = (),
    ) -> str:
        """Act 2..N on Muse: pixel-locked standalone I2V starting from local ffmpeg last_frame.png."""
        marker = f"ML_SEG_{int(time.time())}"
        seg_prompt = (
            f"Generate ONE standalone {duration}-second, 1280x720, 24fps Image-to-Video continuation clip "
            "using Image 1 (the attached last frame) as the EXACT pixel-for-pixel FIRST FRAME (frame 0).\n"
            "CRITICAL CONTINUITY RULES:\n"
            "- Frame 0 MUST start from Image 1 with ZERO cut, ZERO change in sky brightness/lighting, "
            "and the EXACT same character face, costume, weapon, and environment.\n"
            "- Do NOT concatenate any previous video — return ONLY this new standalone continuation MP4.\n\n"
            f"{prompt}"
        )
        files = [last_frame_png, *extra_refs]
        return self._send_and_download(files, seg_prompt, marker, out_mp4)
