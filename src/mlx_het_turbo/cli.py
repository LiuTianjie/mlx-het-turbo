"""CLI entry point for mlx-het-turbo."""

from __future__ import annotations

import argparse
import os
import signal
import subprocess
import time
import urllib.request
from pathlib import Path


def _resolve_root(explicit: str | None) -> Path:
    if explicit:
        return Path(explicit).resolve()
    cwd = Path.cwd()
    if (cwd / "models").exists() or (cwd / "pyproject.toml").exists():
        return cwd
    return Path(__file__).resolve().parents[2]


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="mlx-het-turbo",
        description="Apple Silicon MLX + ANE heterogeneous image generation studio.",
    )
    parser.add_argument("--root", default=None, help="Project root containing models/ and outputs/")
    sub = parser.add_subparsers(dest="command", required=True)

    p_serve = sub.add_parser("serve", help="Start resident Web Studio and OpenAI-compatible HTTP API")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8088)
    p_serve.add_argument(
        "--model",
        default=None,
        help="Optional model ID to pre-warm on startup (omit or pass 'none' for instant on-demand startup)",
    )
    p_serve.add_argument(
        "--no-preload",
        action="store_true",
        help="Start server immediately without preloading any model into unified memory",
    )

    p_stop = sub.add_parser("stop", help="Gracefully stop running resident server and release GPU/ANE/SSD caches")
    p_stop.add_argument("--host", default="127.0.0.1")
    p_stop.add_argument("--port", type=int, default=8088)

    p_gen = sub.add_parser("generate", help="Generate a single image from the command line")
    p_gen.add_argument(
        "--model",
        default="qwen-image-2.1-turbo",
        choices=["qwen-image-2.1-turbo", "z-image-turbo", "flux1-schnell-turbo"],
    )
    p_gen.add_argument("--prompt", required=True)
    p_gen.add_argument("--width", type=int, default=768)
    p_gen.add_argument("--height", type=int, default=768)
    p_gen.add_argument("--preset", default="balanced", choices=["fast", "balanced", "exact"])
    p_gen.add_argument("--seed", type=int, default=-1)

    sub.add_parser("doctor", help="Inspect Apple Silicon (M1–M6+), MLX Metal, CoreML MIL, Swift ANE bridge, models & Auto-Nash cache")

    p_cal = sub.add_parser("calibrate", help="Run 5-second on-device Auto-Nash GPU + ANE calibrator and save chip_profile.json")
    p_cal.add_argument("--no-save", action="store_true", help="Print results without saving ~/.cache/mlx-het-turbo/chip_profile.json")

    sub.add_parser("bench-ane", help="Run the native Swift Metal + CoreML ANE concurrent FFN benchmark")

    p_pre = sub.add_parser("bench-prefill", help="Benchmark heterogeneous Metal GPU + ANE long-context LLM SwiGLU prefill")
    p_pre.add_argument("--seq-len", type=int, default=2048, help="Prefill sequence length L (default: 2048)")
    p_pre.add_argument("--q8", action="store_true", help="Benchmark Q8/FP16 GPU path instead of BF16")

    p_exp = sub.add_parser("export-ane", help="Export and compile INT8 CoreML ANE caches for Qwen-Image-2.1 and/or Z-Image-Turbo")
    p_exp.add_argument("--model", default="qwen21", choices=["qwen21", "zimage", "all"], help="Which model cache to export")
    p_exp.add_argument("--workers", type=int, default=4, help="Parallel export workers (default: 4)")
    p_exp.add_argument("--force", action="store_true", help="Re-export and overwrite existing .mlmodelc files")

    p_vexp = sub.add_parser("export-video-ane", help="Export static 2048-tile INT8 CoreML ANE shards for Wan2.2, HunyuanVideo-1.5, or MiniMax-H3")
    p_vexp.add_argument("--model", required=True, choices=["wan22", "hunyuan15", "minimax-h3"])
    p_vexp.add_argument("--model-dir", type=Path, default=None, help="Override checkpoint directory under models/")
    p_vexp.add_argument("--ane-cache", type=Path, default=None)
    p_vexp.add_argument("--no-lora", action="store_true", help="Do not fold 4-step turbo LoRA (Hunyuan1.5 / MiniMax-H3)")
    p_vexp.add_argument("--lora-path", type=Path, default=None, help="Optional explicit Turbo LoRA safetensors path")
    p_vexp.add_argument("--workers", type=int, default=4, help="Parallel compile workers for MiniMax-H3 (default: 4)")
    p_vexp.add_argument("--force", action="store_true")

    p_vgen = sub.add_parser("generate-video", help="Generate video with Zero-Swap Heterogeneous GPU+ANE (Wan2.2 / HunyuanVideo-1.5 / MiniMax-H3)")
    p_vgen.add_argument("--model", required=True, choices=["wan22", "hunyuan15", "minimax-h3"])
    p_vgen.add_argument("--model-dir", type=Path, default=None)
    p_vgen.add_argument("--prompt", required=True)
    p_vgen.add_argument("--image", type=Path, default=None, help="Optional reference image for Wan2.2 I2V")
    p_vgen.add_argument("--width", type=int, default=832)
    p_vgen.add_argument("--height", type=int, default=480)
    p_vgen.add_argument("--num-frames", type=int, default=49)
    p_vgen.add_argument("--steps", type=int, default=None)
    p_vgen.add_argument("--guide-scale", type=float, default=5.0)
    p_vgen.add_argument("--seed", type=int, default=42)
    p_vgen.add_argument("--attn-mode", default="full", choices=["full", "hybrid_sparse", "block_topk", "temporal_window"])
    p_vgen.add_argument("--no-het", action="store_true", help="Disable ANE (pure Metal GPU baseline)")
    p_vgen.add_argument("--no-lora", action="store_true")
    p_vgen.add_argument("--lora-path", type=Path, default=None, help="Optional explicit Turbo LoRA safetensors path")
    p_vgen.add_argument("--video-vae-path", type=Path, default=None, help="Optional explicit Video VAE safetensors path (e.g. Sol-H3-VAE)")
    p_vgen.add_argument("--output", type=Path, default=None)

    p_pull = sub.add_parser("pull-ane", help="Download precompiled CoreML ANE .mlmodelc cache from a Hugging Face Hub repo")
    p_pull.add_argument("--repo", required=True, help="Hugging Face dataset/model repo ID containing precompiled .mlmodelc cache")
    p_pull.add_argument("--model", default="zimage", choices=["zimage", "qwen21"], help="Target local ANE cache directory")
    p_pull.add_argument("--repo-type", default="model", choices=["model", "dataset"], help="HF repo type (default: model)")

    p_dl = sub.add_parser("download-model", help="Download model weights from Hugging Face Hub with live progress")
    p_dl.add_argument(
        "--model",
        required=True,
        choices=["qwen-image-2.1-turbo", "minimax-h3-turbo", "z-image-turbo", "flux1-schnell-turbo"],
        help="Registered model ID to download",
    )
    p_dl.add_argument("--json-progress", action="store_true", help="Emit NDJSON progress events to stdout")

    p_mcp = sub.add_parser("mcp", help="Run stdio MCP server for Claude Code / Cursor / Codex / Antigravity")
    p_mcp.add_argument("--server-url", default="http://127.0.0.1:8088", help="URL of running mlx-het-turbo HTTP server")

    from mlx_het_turbo.bench_cli import add_bench_parser

    add_bench_parser(sub)

    args = parser.parse_args()
    root = _resolve_root(args.root)

    if args.command == "mcp":
        from mlx_het_turbo.mcp_server import serve_mcp_stdio

        serve_mcp_stdio(server_url=args.server_url, outputs_dir=str(root / "outputs"))
    elif args.command == "serve":
        import uvicorn
        from mlx_het_turbo.server.app import create_app

        autoload = None
        if not args.no_preload and args.model and str(args.model).strip().lower() not in {"none", "off", "false"}:
            autoload = args.model
        app = create_app(project_root=root, autoload_model=autoload)
        uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    elif args.command == "stop":
        url = f"http://{args.host}:{args.port}/api/shutdown"
        stopped = False
        try:
            req = urllib.request.Request(url, method="POST")
            with urllib.request.urlopen(req, timeout=8) as resp:
                if resp.status == 200:
                    print(f"[mlx-het-turbo] Graceful shutdown completed via {url}")
                    stopped = True
        except Exception:
            pass

        pid_file = root / ".mlx_het_turbo.pid"
        pids: list[int] = []
        if pid_file.exists():
            try:
                pids.append(int(pid_file.read_text(encoding="utf-8").strip()))
            except Exception:
                pass
            pid_file.unlink(missing_ok=True)
        if not stopped:
            try:
                out = subprocess.check_output(
                    ["lsof", "-ti", f"tcp:{args.port}", "-sTCP:LISTEN"], text=True
                ).strip()
                for line in out.splitlines():
                    if line.strip().isdigit():
                        pids.append(int(line.strip()))
            except Exception:
                pass
            for pid in sorted(set(pids)):
                try:
                    os.kill(pid, signal.SIGTERM)
                    stopped = True
                    print(f"[mlx-het-turbo] Sent SIGTERM to resident server (PID {pid})")
                except ProcessLookupError:
                    pass
        for _ in range(20):
            if not any(_pid_alive(p) for p in pids):
                break
            time.sleep(0.2)
        if not stopped:
            print(f"[mlx-het-turbo] No active server found on {args.host}:{args.port}")
    elif args.command == "generate":
        from mlx_het_turbo.engine import ResidentEngine

        engine = ResidentEngine(root)
        try:
            engine.load_model(args.model)
            rec = engine.generate(
                prompt=args.prompt,
                model_id=args.model,
                width=args.width,
                height=args.height,
                preset_id=args.preset,
                seed=args.seed,
            )
            t = rec["telemetry"]
            print(f"Saved: {root / 'outputs' / rec['filename']}")
            print(
                f"Telemetry: total={t['total_s']}s (text={t['text_encode_s']}s, "
                f"dit={t['dit_s']}s [{t['computed_steps']}/{t['total_steps']} steps], "
                f"vae={t['vae_s']}s, peak={t['peak_memory_gb']} GB)"
            )
        finally:
            engine.shutdown()
    elif args.command == "doctor":
        _run_doctor(root)
    elif args.command == "calibrate":
        _run_calibrate(root, save=not args.no_save)
    elif args.command == "bench-ane":
        from mlx_het_turbo.optimizations.ane_het import run_ane_het_benchmark

        print(run_ane_het_benchmark(root))
    elif args.command == "bench-prefill":
        from mlx_het_turbo.core.llm_prefill import benchmark_het_llm_prefill

        res = benchmark_het_llm_prefill(
            models_root=root / "models",
            seq_len=args.seq_len,
            use_bf16_gpu=not args.q8,
        )
        print(res.format_report())
    elif args.command == "export-ane":
        if args.model in ("qwen21", "all"):
            from mlx_het_turbo.optimizations.qwen21_ane_ffn import export_qwen21_ane_cache

            out = export_qwen21_ane_cache(root / "models", workers=args.workers, force=args.force)
            print(f"Qwen-2.1 ANE cache ready at: {out}")
        if args.model in ("zimage", "all"):
            from mlx_het_turbo.optimizations.zimage_ane import export_zimage_ane_cache

            out = export_zimage_ane_cache(root / "models", workers=args.workers, force=args.force)
            print(f"Z-Image ANE cache ready at: {out}")
    elif args.command == "export-video-ane":
        if args.model == "wan22":
            from mlx_het_turbo.optimizations.wan22_het import export_wan22_ane_cache

            mdir = args.model_dir or (root / "models" / "Wan2.2-TI2V-5B-mlx-q8")
            out, pol = export_wan22_ane_cache(mdir, args.ane_cache, force=args.force)
            print(f"Wan2.2 ANE cache ready at: {out} ({pol.chip_label})")
        elif args.model == "hunyuan15":
            from mlx_het_turbo.optimizations.hunyuan15_het import export_hunyuan15_ane_cache

            mroot = args.model_dir or (root / "models" / "HunyuanVideo-1.5-fp8")
            sf = mroot / "split_files"
            dit_p = sf / "diffusion_models" / "hunyuanvideo1.5_480p_t2v_cfg_distilled_fp8_scaled.safetensors"
            lora_p = None if args.no_lora else (sf / "loras" / "hunyuanvideo1.5_t2v_480p_lightx2v_4step_lora_rank_32_bf16.safetensors")
            out, pol = export_hunyuan15_ane_cache(dit_p, args.ane_cache, lora_path=lora_p, force=args.force)
            print(f"HunyuanVideo-1.5 ANE cache ready at: {out} ({pol.chip_label})")
        elif args.model == "minimax-h3":
            from mlx_het_turbo.optimizations.minimax_h3_het import (
                _resolve_default_lora_path,
                export_minimax_h3_ane_cache,
            )

            mroot = args.model_dir or (root / "models" / "MiniMax-H3-int8")
            dit_p = mroot / "diffusion_models" / "minimax_h3_fl2va_pruned_int8_convrot.safetensors"
            lora_p = None if args.no_lora else (args.lora_path or _resolve_default_lora_path(mroot))
            def _h3_cb(done: int, total: int, msg: str) -> None:
                if done % 5 == 0 or done == total:
                    print(f"[MiniMax-H3 ANE Export] {done:02d}/{total} ({msg})", flush=True)

            out, pol = export_minimax_h3_ane_cache(
                dit_p, args.ane_cache, lora_path=lora_p, workers=args.workers, force=args.force, progress_cb=_h3_cb
            )
            print(f"MiniMax-H3 ANE cache ready at: {out} ({pol.chip_label})")
    elif args.command == "generate-video":
        out_p = args.output or (root / "outputs" / f"{args.model}_{int(time.time())}.mp4")
        if args.model == "wan22":
            from mlx_het_turbo.optimizations.wan22_het import generate_wan22_video

            mdir = args.model_dir or (root / "models" / "Wan2.2-TI2V-5B-mlx-q8")
            res = generate_wan22_video(
                mdir,
                args.prompt,
                output_path=out_p,
                image=args.image,
                width=args.width,
                height=args.height,
                num_frames=args.num_frames,
                steps=(args.steps if args.steps is not None else 20),
                guide_scale=args.guide_scale,
                seed=args.seed,
                use_het=not args.no_het,
                attn_mode=args.attn_mode,
            )
            print(f"Saved: {res.output_path} | total={res.total_sec}s dit={res.dit_sec}s swapouts={res.swapouts_delta}")
        elif args.model == "hunyuan15":
            from mlx_het_turbo.optimizations.hunyuan15_het import generate_hunyuan15_video

            mroot = args.model_dir or (root / "models" / "HunyuanVideo-1.5-fp8")
            res = generate_hunyuan15_video(
                mroot,
                args.prompt,
                output_path=out_p,
                width=args.width,
                height=args.height,
                num_frames=args.num_frames,
                steps=(args.steps if args.steps is not None else 4),
                seed=args.seed,
                use_lora=not args.no_lora,
                lora_path=args.lora_path,
                video_vae_path=args.video_vae_path,
                use_het=not args.no_het,
                attn_mode=args.attn_mode,
            )
            print(f"Saved: {res.output_path} | total={res.total_sec}s dit={res.dit_sec}s swapouts={res.swapouts_delta}")
        elif args.model == "minimax-h3":
            from mlx_het_turbo.optimizations.minimax_h3_het import generate_minimax_h3_video

            mroot = args.model_dir or (root / "models" / "MiniMax-H3-int8")
            aligned_f = max(5, int(args.num_frames))
            while aligned_f % 17 != 5:
                aligned_f += 1
            lat_t = 2 if aligned_f <= 5 else ((aligned_f - 5) // 17) * 5 + 2
            res = generate_minimax_h3_video(
                mroot,
                args.prompt,
                output_path=out_p,
                width=args.width,
                height=args.height,
                latent_t=lat_t,
                steps=(args.steps if args.steps is not None else 8),
                seed=args.seed,
                use_lora=not args.no_lora,
                lora_path=args.lora_path,
                video_vae_path=args.video_vae_path,
                use_het=not args.no_het,
                attn_mode=args.attn_mode,
            )
            print(f"Saved: {res.output_path} | total={res.total_sec}s dit={res.dit_sec}s swapouts={res.swapouts_delta}")
    elif args.command == "pull-ane":
        from huggingface_hub import snapshot_download

        target_name = "z-image-turbo-ane-int8" if args.model == "zimage" else "Qwen-Image-2.1-Turbo-ane-int8"
        dst = root / "models" / target_name
        dst.mkdir(parents=True, exist_ok=True)
        print(f"[mlx-het-turbo] Pulling precompiled ANE cache from {args.repo} -> {dst}")
        snapshot_download(repo_id=args.repo, repo_type=args.repo_type, local_dir=str(dst))
        print(f"[mlx-het-turbo] Precompiled ANE cache ready at: {dst}")
    elif args.command == "download-model":
        import json
        import sys
        from mlx_het_turbo.engine import download_model_with_progress
        from mlx_het_turbo.server.watchdog import start_parent_watchdog_from_env

        dl_watchdog = start_parent_watchdog_from_env(
            on_parent_exit=lambda _reason: os.kill(os.getpid(), signal.SIGTERM),
            force_exit_timeout_s=1.5,
        )

        def _on_dl_progress(payload: dict) -> None:
            if args.json_progress:
                sys.stdout.write(json.dumps(payload, ensure_ascii=False) + "\n")
                sys.stdout.flush()
            else:
                pct = payload.get("percent", 0.0)
                spd = payload.get("speed_mbps", 0.0)
                cur = payload.get("current_file", "")
                sys.stdout.write(f"\r[mlx-het-turbo] {args.model}: {pct:5.1f}% ({spd:.1f} MB/s) {cur[:48]:<48}")
                sys.stdout.flush()

        try:
            resolved_path = download_model_with_progress(
                model_id=args.model,
                models_root=root / "models",
                progress_cb=_on_dl_progress,
            )
            if args.json_progress:
                sys.stdout.write(
                    json.dumps(
                        {"event": "done", "model_id": args.model, "path": str(resolved_path)},
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                sys.stdout.flush()
            else:
                print(f"\n[mlx-het-turbo] Model ready at: {resolved_path}")
        except Exception as exc:
            if args.json_progress:
                sys.stdout.write(
                    json.dumps(
                        {"event": "error", "model_id": args.model, "message": str(exc)},
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                sys.stdout.flush()
            else:
                print(f"\n[mlx-het-turbo] Download failed: {exc}", file=sys.stderr)
            raise SystemExit(1) from exc
        finally:
            if dl_watchdog is not None:
                dl_watchdog.disarm()
    elif args.command == "bench":
        from mlx_het_turbo.bench_cli import run_bench_from_args

        raise SystemExit(run_bench_from_args(args, root))


def _run_doctor(root: Path) -> None:
    import json
    import platform
    import sys
    import mlx.core as mx
    from mlx_het_turbo import __version__
    from mlx_het_turbo.adapters import MODEL_SPECS
    from mlx_het_turbo.core.chip import detect_chip_profile
    from mlx_het_turbo.core.tuner import load_calibrated_profile, profile_cache_path
    from mlx_het_turbo.optimizations.qwen21_ane_ffn import (
        ensure_ane_bridge,
        is_ane_cache_ready,
        prefer_mil_for_host,
    )
    from mlx_het_turbo.optimizations.ssd_flash import select_flash_memory_policy
    from mlx_het_turbo.optimizations.zimage_ane import is_zimage_ane_cache_ready

    chip = detect_chip_profile()
    cal = load_calibrated_profile(chip)
    models_root = root / "models"

    mil_status = "unavailable"
    ct_ver = "not installed"
    try:
        import coremltools as ct
        ct_ver = ct.__version__
        import coremltools.converters.mil  # noqa: F401
        mil_status = "OK (MIL MLProgram ready)"
    except Exception as exc:
        mil_status = f"unavailable ({type(exc).__name__})"

    bridge_status = "unavailable"
    try:
        lib = ensure_ane_bridge()
        dual_abi = hasattr(lib, "ane_pool_submit_iosurface_slot")
        bridge_status = f"OK (Zero-Copy IOSurface + DLPack, dual_ane_abi={dual_abi})"
    except Exception as exc:
        bridge_status = f"error ({type(exc).__name__}: {exc})"

    stream_te, use_bf16, ane_win = select_flash_memory_policy("zimage")
    pref_fmt = "mlprogram_sram_chunked (CoreML 9 MIL)" if prefer_mil_for_host() else "nnv7_sram_chunked (FP16-ANE)"

    print("=" * 84)
    print(f"  mlx-het-turbo v{__version__} · Apple Silicon Heterogeneous Diagnostics (`doctor`)")
    print("=" * 84)
    print(f"  Silicon       : {chip.label}")
    print(f"  Features      : gen=M{chip.generation} | tier={chip.tier} | GPU-NAX={chip.has_gpu_nax} | Dual-ANE={chip.has_dual_ane}")
    print(f"  macOS / Py    : macOS {platform.mac_ver()[0]} ({platform.machine()}) | Python {sys.version.split()[0]}")
    print(f"  MLX / CoreML  : MLX {mx.__version__} | coremltools {ct_ver} [{mil_status}]")
    print(f"  Swift Bridge  : {bridge_status}")
    print(f"  ANE Format    : {pref_fmt}")
    from mlx_het_turbo.core.video_het import MINIMAX_H3_SPEC, select_video_het_policy
    v_pol = select_video_het_policy(MINIMAX_H3_SPEC, chip=chip, calibrated=cal)
    print(f"  Auto-Policy   : Image(stream_te={stream_te}, bf16={use_bf16}, win={ane_win})")
    print(
        f"  Video-Policy  : {v_pol.execution_mode} | "
        f"FFN(ANE {v_pol.c_ane_ffn}/GPU {v_pol.c_gpu_ffn}) QKV(ANE {v_pol.c_ane_qkv}/GPU {v_pol.c_gpu_qkv})"
    )
    print("-" * 84)
    from mlx_het_turbo.adapters.base import resolve_model_dir

    print("  Registered Models:")
    for spec in MODEL_SPECS:
        resolved, source = resolve_model_dir(spec, models_root)
        if resolved is not None:
            print(f"    [OK] {spec.id:<24} ({spec.parameters}) -> {resolved} [{source}]")
        else:
            print(f"    [--] {spec.id:<24} ({spec.parameters}) -> models/{spec.local_dir} (or HF cache: {spec.hf_repo})")
    h3_caches = sorted((models_root / "MiniMax-H3-int8").glob("MiniMax-H3-ane-int8*")) if (models_root / "MiniMax-H3-int8").is_dir() else []
    h3_ready = any((c / "manifest.json").is_file() and (c / "ffn_49.mlmodelc").is_dir() for c in h3_caches)
    print("  Compiled ANE Caches:")
    for label, ready, sub in (
        ("Z-Image-Turbo", is_zimage_ane_cache_ready(models_root), "z-image-turbo-ane-int8"),
        ("Qwen-Image-2.1", is_ane_cache_ready(models_root), "Qwen-Image-2.1-Turbo-ane-int8"),
        ("MiniMax-H3 (50L)", h3_ready, f"MiniMax-H3-int8 ({len(h3_caches)} LoRA cache(s))"),
    ):
        fmt_note = ""
        mf = models_root / sub / "manifest.json"
        if mf.is_file():
            try:
                fmt_note = f" ({json.loads(mf.read_text(encoding='utf-8')).get('format', 'unknown')})"
            except Exception:
                pass
        print(f"    [{'OK' if ready else '--'}] {label:<24} -> models/{sub}{fmt_note}")
    print("-" * 84)
    if cal is not None:
        print(f"  Auto-Nash Cal : CALIBRATED ({profile_cache_path()})")
        print(
            f"                  GPU BF16={cal.gpu_bf16_tflops:.2f} TF | GPU Q8={cal.gpu_q8_tflops:.2f} TF | "
            f"ANE QKV={cal.ane_qkv_tflops:.2f} TF | ANE FFN={cal.ane_ffn_tflops:.2f} TF | dual={cal.dual_ane_speedup:.2f}x"
        )
        print(
            f"                  BF16 split=(QKV {cal.bf16_qkv_ane_frac:.3f}, FFN {cal.bf16_ffn_ane_frac:.3f}) | "
            f"Q8 split=(QKV {cal.q8_qkv_ane_frac:.3f}, FFN {cal.q8_ffn_ane_frac:.3f})"
        )
    else:
        print("  Auto-Nash Cal : NOT CALIBRATED (run `mlx-het-turbo calibrate` for 5-second host silicon tuning)")
    print("=" * 84)


def _run_calibrate(root: Path, save: bool = True) -> None:
    from mlx_het_turbo.core.tuner import calibrate_host_silicon, profile_cache_path

    print("[mlx-het-turbo] Running 5-second on-device Apple Silicon Auto-Nash calibrator...")
    prof = calibrate_host_silicon(models_root=root / "models", save=save)
    print("=" * 84)
    print(f"  Calibrated Host : {prof.device_name} ({prof.architecture}, {prof.memory_gb:.0f} GB, tier={prof.tier})")
    print(f"  ANE Format      : {prof.ane_format} | Calibration time: {prof.calibration_s:.2f}s")
    print(f"  Metal GPU       : BF16={prof.gpu_bf16_tflops:.2f} TFLOPS | Q8={prof.gpu_q8_tflops:.2f} TFLOPS")
    print(f"  Apple ANE       : QKV={prof.ane_qkv_tflops:.2f} TFLOPS | FFN={prof.ane_ffn_tflops:.2f} TFLOPS | Dual-Stream={prof.dual_ane_speedup:.2f}x (dual_rec={prof.dual_ane_recommended})")
    print(f"  Nash (BF16 DiT) : QKV ANE={prof.bf16_qkv_ane_frac*100:.1f}% | FFN ANE={prof.bf16_ffn_ane_frac*100:.1f}%")
    print(f"  Nash (Q8 DiT)   : QKV ANE={prof.q8_qkv_ane_frac*100:.1f}% | FFN ANE={prof.q8_ffn_ane_frac*100:.1f}% | 512_ANE={prof.enable_512}")
    if save:
        print(f"  Saved Profile   : {profile_cache_path()}")
    print("=" * 84)


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


if __name__ == "__main__":
    main()
