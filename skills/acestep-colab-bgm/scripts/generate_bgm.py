#!/usr/bin/env python3
"""
Reusable CLI for generating high-quality AI BGM with ACE-Step 1.5 on Google Colab GPU
and optionally muxing onto a target MP4 video losslessly.
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

DEFAULT_COLAB_SAFE_RUN = Path(__file__).resolve().parent / "colab_safe_run.sh"

DEFAULT_LYRICS = "[Intro]\n[Verse]\n[Pre-Chorus]\n[Drop]\n[Chorus]\n[Outro]"


def resolve_colab_safe_run(cli_override: str = "") -> Path:
    if cli_override:
        return Path(cli_override).expanduser().resolve()
    env_override = os.environ.get("COLAB_SAFE_RUN", "").strip()
    if env_override:
        return Path(env_override).expanduser().resolve()
    return DEFAULT_COLAB_SAFE_RUN


def probe_duration(video_path: Path) -> float:
    out = subprocess.check_output(
        [
            "ffprobe", "-v", "error",
            "-show_entries", "format=duration",
            "-of", "default=nw=1:nk=1",
            str(video_path),
        ],
        text=True,
    ).strip()
    return float(out)


def build_remote_script(cfg: dict) -> str:
    cfg_json = json.dumps(cfg, ensure_ascii=False, indent=2)
    return f'''#!/usr/bin/env python3
import os
import sys
import json
import time
import shutil
import subprocess

CFG = json.loads({cfg_json!r})
REPO_DIR = "/content/ACE-Step-1.5"
OUT_DIR = "/content/bgm_out"

if CFG["force_fp32"]:
    os.environ["ACESTEP_DTYPE"] = "float32"


def run(cmd, cwd=None):
    print(f"\\n>>> {{cmd}}", flush=True)
    subprocess.run(cmd, shell=True, check=True, cwd=cwd)


def setup_env():
    import torch
    print(f"Python: {{sys.version}}", flush=True)
    print(f"Torch: {{torch.__version__}}, CUDA: {{torch.cuda.is_available()}}", flush=True)
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        print(f"GPU: {{props.name}} ({{props.total_memory / 1024**3:.1f}} GB VRAM)", flush=True)

    if not os.path.exists(REPO_DIR):
        run(f"git clone --depth 1 https://github.com/ACE-Music/ACE-Step-1.5.git {{REPO_DIR}}")

    if CFG["force_fp32"]:
        orch = os.path.join(REPO_DIR, "acestep/core/generation/handler/init_service_orchestrator.py")
        with open(orch, "r") as f:
            src = f.read()
        if "self.dtype = torch.float16" in src:
            src = src.replace("self.dtype = torch.float16", "self.dtype = torch.float32")
            with open(orch, "w") as f:
                f.write(src)
            print("[patch] Patched init_service_orchestrator.py: pre-Ampere dtype -> torch.float32", flush=True)

    deps = [
        "loguru>=0.7.3",
        "soundfile>=0.13.1",
        "einops>=0.8.1",
        "diskcache",
        "vector-quantize-pytorch>=1.27.15",
        "toml",
        "modelscope",
        "typer-slim>=0.21.1",
        "pywavelets>=1.9.0",
        "pytorch-wavelets>=1.3.0",
        "diffusers>=0.37.0",
        "transformers>=4.51.0,<4.58.0",
        "accelerate>=1.12.0",
        "peft>=0.18.0",
        "huggingface_hub",
    ]
    run("pip install -q " + " ".join(f'"{{d}}"' for d in deps))

    if REPO_DIR not in sys.path:
        sys.path.insert(0, REPO_DIR)


def generate_tracks():
    os.makedirs(OUT_DIR, exist_ok=True)
    os.chdir(REPO_DIR)

    import soundfile as sf
    import numpy as np
    from acestep.handler import AceStepHandler
    from acestep.llm_inference import LLMHandler
    from acestep.inference import GenerationParams, GenerationConfig, generate_music

    t0 = time.time()
    print("[1/2] Initializing ACE-Step 1.5 DiT (acestep-v15-turbo)...", flush=True)
    dit_handler = AceStepHandler()
    status, ok = dit_handler.initialize_service(
        project_root=REPO_DIR,
        config_path="acestep-v15-turbo",
        device="cuda",
        use_flash_attention=False,
        compile_model=False,
        offload_to_cpu=False,
    )
    print(f"DiT init: ok={{ok}}, status={{status}}", flush=True)
    if not ok:
        raise RuntimeError(f"DiT init failed: {{status}}")

    llm_handler = LLMHandler()
    use_thinking = False
    if CFG["enable_lm"]:
        print("[LM] Initializing acestep-5Hz-lm-1.7B (pt backend)...", flush=True)
        lm_status, lm_ok = llm_handler.initialize(
            checkpoint_dir=os.path.join(REPO_DIR, "checkpoints"),
            lm_model_path="acestep-5Hz-lm-1.7B",
            backend="pt",
            device="cuda",
            offload_to_cpu=False,
        )
        print(f"LM init: ok={{lm_ok}}, status={{lm_status}}", flush=True)
        use_thinking = bool(lm_ok)

    print(f"[2/2] Generating {{len(CFG['seeds'])}} take(s): dur={{CFG['duration']}}s, bpm={{CFG['bpm']}}, key={{CFG['key']}}", flush=True)
    for idx, seed in enumerate(CFG["seeds"], start=1):
        sub_dir = os.path.join(OUT_DIR, f"take{{idx}}")
        os.makedirs(sub_dir, exist_ok=True)
        params = GenerationParams(
            task_type="text2music",
            caption=CFG["caption"],
            lyrics=CFG["lyrics"],
            instrumental=CFG["instrumental"],
            bpm=CFG["bpm"],
            keyscale=CFG["key"],
            timesignature=CFG["timesig"],
            duration=float(CFG["duration"]),
            inference_steps=CFG["steps"],
            guidance_scale=CFG["guidance"],
            seed=int(seed),
            thinking=use_thinking,
            use_cot_metas=False,
            use_cot_caption=False,
            use_cot_lyrics=False,
            use_cot_language=False,
        )
        config = GenerationConfig(
            batch_size=1,
            use_random_seed=False,
            seeds=[int(seed)],
            audio_format="wav",
        )
        ts = time.time()
        res = generate_music(dit_handler, llm_handler, params, config, save_dir=sub_dir)
        print(f"Take {{idx}} (seed={{seed}}) in {{time.time()-ts:.1f}}s: success={{res.success}} err={{res.error}}", flush=True)
        if not res.success or not res.audios:
            raise RuntimeError(f"Generation failed for take{{idx}}: {{res.error}}")

        src_path = res.audios[0]["path"]
        dst_path = os.path.join(OUT_DIR, f"bgm_take{{idx}}.wav")
        shutil.copy2(src_path, dst_path)
        data, sr = sf.read(dst_path)
        print(f"Saved {{dst_path}}: sr={{sr}}, dur={{len(data)/sr:.2f}}s, peak={{float(np.max(np.abs(data))):.4f}}", flush=True)

    print(f"\\nALL DONE in {{time.time()-t0:.1f}}s!", flush=True)


if __name__ == "__main__":
    setup_env()
    generate_tracks()
'''


def mux_video(video_path: Path, wav_path: Path, out_mp4: Path, duration: float, fade_out: float):
    fade_start = max(0.0, duration - fade_out)
    af = (
        f"atrim=0:{duration:.4f},"
        f"afade=t=in:st=0:d=0.05,"
        f"afade=t=out:st={fade_start:.4f}:d={fade_out:.2f},"
        f"loudnorm=I=-14:TP=-1.5:LRA=11"
    )
    cmd = [
        "ffmpeg", "-y",
        "-i", str(video_path),
        "-i", str(wav_path),
        "-map", "0:v:0", "-map", "1:a:0",
        "-c:v", "copy",
        "-c:a", "aac", "-ar", "48000", "-b:a", "192k",
        "-af", af,
        "-shortest",
        str(out_mp4),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)


def main():
    p = argparse.ArgumentParser(description="Generate AI BGM via ACE-Step 1.5 on Google Colab and optionally mux onto MP4.")
    p.add_argument("--caption", required=True, help="Music style/instrument/mood prompt")
    p.add_argument("--lyrics", default=DEFAULT_LYRICS, help="Section tags or lyrics")
    p.add_argument("--vocal", action="store_true", help="Allow vocals (default: instrumental-only)")
    p.add_argument("--bpm", type=int, default=120, help="Target BPM")
    p.add_argument("--key", default="", help="Musical keyscale, e.g. 'F# minor'")
    p.add_argument("--timesig", default="4", help="Time signature numerator (default: 4)")
    p.add_argument("--duration", type=float, default=None, help="Duration in seconds (auto from --video if omitted)")
    p.add_argument("--takes", type=int, default=2, help="Number of seed variations to generate")
    p.add_argument("--seeds", default="", help="Comma-separated explicit seeds (overrides --takes count)")
    p.add_argument("--steps", type=int, default=8, help="Diffusion steps (8 for turbo)")
    p.add_argument("--guidance", type=float, default=7.0, help="Guidance scale")
    p.add_argument("--gpu", default="T4", choices=["T4", "L4"], help="Colab GPU type (default: T4 free tier)")
    p.add_argument("--enable-lm", action="store_true", help="Enable 1.7B 5Hz LM planner (recommended on L4 only)")
    p.add_argument("--timeout", type=int, default=600, help="Colab execution idle timeout seconds")
    p.add_argument("--out-dir", default=".", help="Output directory for WAV and MP4 files")
    p.add_argument("--prefix", default="acestep", help="Output file prefix")
    p.add_argument("--video", default="", help="Optional silent MP4 to losslessly mux each generated take onto")
    p.add_argument("--fade-out", type=float, default=1.0, help="Audio fade-out duration in seconds when muxing")
    p.add_argument(
        "--colab-safe-run",
        default="",
        help="Optional path to colab_safe_run.sh (defaults to COLAB_SAFE_RUN env or bundled script)",
    )
    args = p.parse_args()

    colab_safe_run = resolve_colab_safe_run(args.colab_safe_run)
    if not colab_safe_run.exists():
        sys.exit(f"Error: colab_safe_run.sh not found at {colab_safe_run}")

    video_path = Path(args.video).expanduser().resolve() if args.video else None
    if video_path and not video_path.exists():
        sys.exit(f"Error: video file not found: {video_path}")

    duration = args.duration
    if duration is None:
        duration = probe_duration(video_path) if video_path else 30.0

    if args.seeds:
        seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    else:
        base = 42000 + args.bpm
        seeds = [base + i * 11111 for i in range(args.takes)]

    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = {
        "caption": args.caption,
        "lyrics": args.lyrics,
        "instrumental": not args.vocal,
        "bpm": args.bpm,
        "key": args.key,
        "timesig": args.timesig,
        "duration": round(duration, 2),
        "seeds": seeds,
        "steps": args.steps,
        "guidance": args.guidance,
        "force_fp32": (args.gpu == "T4"),
        "enable_lm": bool(args.enable_lm and args.gpu != "T4"),
    }

    remote_py = build_remote_script(cfg)
    with tempfile.NamedTemporaryFile("w", suffix=".py", prefix="acestep_colab_", delete=False) as tf:
        tf.write(remote_py)
        temp_script = Path(tf.name)

    wav_paths = []
    try:
        cmd = [
            "bash", str(colab_safe_run),
            "--gpu", args.gpu,
            "--session", f"acestep-{args.gpu.lower()}-{os.getpid()}",
            "--timeout", str(args.timeout),
        ]
        for idx in range(1, len(seeds) + 1):
            local_wav = out_dir / f"{args.prefix}_take{idx}.wav"
            wav_paths.append(local_wav)
            cmd += ["--download", f"/content/bgm_out/bgm_take{idx}.wav:{local_wav}"]
        cmd.append(str(temp_script))

        print(f"[acestep-colab-bgm] Launching Colab {args.gpu} for {len(seeds)} take(s), dur={duration:.2f}s, bpm={args.bpm}...", flush=True)
        subprocess.run(cmd, check=True)
    finally:
        temp_script.unlink(missing_ok=True)

    print("\n[acestep-colab-bgm] Generated WAVs:")
    for wp in wav_paths:
        print(f"  - {wp}")

    if video_path:
        print(f"\n[acestep-colab-bgm] Muxing onto {video_path.name} (lossless video copy, -14 LUFS)...")
        for idx, wp in enumerate(wav_paths, start=1):
            out_mp4 = out_dir / f"{video_path.stem}_{args.prefix}_take{idx}.mp4"
            mux_video(video_path, wp, out_mp4, duration, args.fade_out)
            print(f"  - {out_mp4}")


if __name__ == "__main__":
    main()
