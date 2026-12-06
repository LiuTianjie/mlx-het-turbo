"""CLI entry point for mlx-het-turbo."""

from __future__ import annotations

import argparse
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
    p_serve.add_argument("--model", default="qwen-image-2.1-turbo", help="Model to warm up on startup")

    p_gen = sub.add_parser("generate", help="Generate a single image from the command line")
    p_gen.add_argument("--model", default="qwen-image-2.1-turbo", choices=["qwen-image-2.1-turbo", "z-image-turbo"])
    p_gen.add_argument("--prompt", required=True)
    p_gen.add_argument("--width", type=int, default=768)
    p_gen.add_argument("--height", type=int, default=768)
    p_gen.add_argument("--preset", default="balanced", choices=["fast", "balanced", "exact"])
    p_gen.add_argument("--seed", type=int, default=-1)

    sub.add_parser("bench-ane", help="Run the native Swift Metal + CoreML ANE concurrent FFN benchmark")

    p_exp = sub.add_parser("export-ane", help="Export and compile INT8 CoreML ANE caches for Qwen-Image-2.1 and/or Z-Image-Turbo")
    p_exp.add_argument("--model", default="qwen21", choices=["qwen21", "zimage", "all"], help="Which model cache to export")
    p_exp.add_argument("--workers", type=int, default=4, help="Parallel export workers (default: 4)")

    p_mcp = sub.add_parser("mcp", help="Run stdio MCP server for Claude Code / Cursor / Codex / Antigravity")
    p_mcp.add_argument("--server-url", default="http://127.0.0.1:8088", help="URL of running mlx-het-turbo HTTP server")

    args = parser.parse_args()
    root = _resolve_root(args.root)

    if args.command == "mcp":
        from mlx_het_turbo.mcp_server import serve_mcp_stdio

        serve_mcp_stdio(server_url=args.server_url, outputs_dir=str(root / "outputs"))
    elif args.command == "serve":
        import uvicorn
        from mlx_het_turbo.server.app import create_app

        app = create_app(project_root=root, autoload_model=args.model)
        uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    elif args.command == "generate":
        from mlx_het_turbo.engine import ResidentEngine

        engine = ResidentEngine(root)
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
    elif args.command == "bench-ane":
        from mlx_het_turbo.optimizations.ane_het import run_ane_het_benchmark

        print(run_ane_het_benchmark(root))
    elif args.command == "export-ane":
        if args.model in ("qwen21", "all"):
            from mlx_het_turbo.optimizations.qwen21_ane_ffn import export_qwen21_ane_cache

            out = export_qwen21_ane_cache(root / "models", workers=args.workers)
            print(f"Qwen-2.1 ANE cache ready at: {out}")
        if args.model in ("zimage", "all"):
            from mlx_het_turbo.optimizations.zimage_ane import export_zimage_ane_cache

            out = export_zimage_ane_cache(root / "models", workers=args.workers)
            print(f"Z-Image ANE cache ready at: {out}")


if __name__ == "__main__":
    main()
