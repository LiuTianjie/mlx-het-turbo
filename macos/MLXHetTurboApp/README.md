# MLX Het Turbo — Native macOS Desktop App

A full-window, zero-dependency SwiftUI desktop studio and Apple Silicon telemetry instrument for `mlx-het-turbo` v0.5.0 — covering Image Generation, Mask-Guided Editing, and Cinema Audio-Video (`MiniMax-H3 33.1B`).

Built directly against macOS 14+ SDK (`SwiftUI`, `AppKit`, `AVKit`, `AVFoundation`, `Darwin` Mach VM, `CoreGraphics`) via `swiftc -swift-version 6 -warnings-as-errors` — no Xcode project or external Swift packages required.

## Workspaces

1. **Studio (`⌘1`)** — Full-bleed framed artwork stage with zoom (`Fit` / `1:1`), tabular telemetry footer (`Model · Resolution · Total · DiT · VAE · Peak GB · 0 Swap`), docked bottom composer (`Z-Image`, `Qwen-2.1`, `FLUX.1`, resolution, preset, deterministic seed, `⌘↵` Generate), and collapsible right pipeline & per-step timing inspector (`⌘I`).
2. **Gallery (`⌘2`)** — Adaptive 3-column grid hydrated from live `/api/gallery` with automatic offline fallback to local `outputs/*.json` + `*.png`, filterable by prompt/seed/model, with 1-click **Reuse in Studio**, **Reveal in Finder**, and **Copy Prompt**.
3. **Silicon (`⌘3`)** — Apple Silicon hardware instrument displaying live Mach VM unified memory (`host_statistics64`, `vm.swapusage`, `kern.memorystatus_vm_pressure_level` — zero shell spawns), chip architecture capabilities (`Metal 4 GPU-NAX`, `CoreML 9 MIL`, `Zero-Copy IOSurface`, `Dual-ANE Ready`), interactive BF16 / INT8 GPU ↔ ANE Nash Equilibrium split meters, measured TFLOPS tiles, and 1-click **Calibrate Silicon (4s)**.
4. **Runtime (`⌘4`)** — Local engine lifecycle control (`127.0.0.1:8088` Start / Stop / Open Web Studio), registered models table with on-disk weights and compiled ANE cache (`MIL` / `NNv7`) detection, plus 1-click Copy cards for the **OpenAI-compatible `/v1` API** and **native stdio MCP configuration JSON**.

## Build & Run

```bash
# Build MLX Het Turbo.app (~3 seconds)
bash macos/MLXHetTurboApp/build.sh

# Launch desktop application
open "macos/MLXHetTurboApp/build/MLX Het Turbo.app"

# Remove build artifacts
bash macos/MLXHetTurboApp/build.sh --clean
```

## Verification Modes

```bash
# Headless Mach telemetry, sysctl, offline discovery, and JSON contract test
"macos/MLXHetTurboApp/build/MLX Het Turbo.app/Contents/MacOS/MLXHetTurboApp" --self-test

# Render 2x Retina SwiftUI ImageRenderer previews using live host telemetry
"macos/MLXHetTurboApp/build/MLX Het Turbo.app/Contents/MacOS/MLXHetTurboApp" --export-previews /tmp/mlx_app_previews
```

## Architecture

- `SystemTelemetry.swift` — Pure Darwin Mach `host_statistics64` + `host_page_size` + `sysctlbyname` reader (zero subprocess spawns).
- `Models.swift` — Backend API contracts plus offline discovery of `~/.cache/mlx-het-turbo/chip_profile.json`, `models/*`, and `outputs/*.json`.
- `VideoPlayerView.swift` — Native `AVKit` cinema audio-video player with `32 kHz` playback and frame-0 poster extraction (`AVAssetImageGenerator`).
- `EditAnnotationView.swift` — Interactive brush, bounding-box, eraser, and smart auto-mask canvas.
- `EngineStore.swift` — `@MainActor` state store managing HTTP polling against `127.0.0.1:8088`, engine process startup/shutdown, caching, and Image / Edit / Video Studio & Gallery actions.
- `Views.swift` — Adaptive Light (Warm Alabaster) & Dark (Obsidian Graphite) design system and all four workspaces inside `NavigationSplitView` + `.windowToolbarStyle(.unified)`.
- `AppMain.swift` — `@main` launcher with native macOS menu commands, `--self-test`, and `--export-previews`.
- `make_icon.swift` — CoreGraphics vector icon generator compiled into `AppIcon.icns` via `iconutil`.
