# MLXHetTurboBar

Native, zero-dependency macOS 14+ Menu Bar application (`SwiftUI` + `AppKit` + Darwin Mach telemetry) for [`mlx-het-turbo`](../../README.md). Compiles directly with `swiftc`—no Xcode project or external Swift packages required.

## Features

- **Menu Bar Native (`LSUIElement = true`)**: Lives cleanly in the macOS menu bar with no Dock icon, supporting native Light & Dark Mode.
- **Zero-Shell Mach Memory Telemetry**: Reads real-time Active, Wired, Compressed, and Free unified memory directly via `host_statistics64` (`mach_host_self()`), plus swap usage (`vm.swapusage`) and memory pressure (`kern.memorystatus_vm_pressure_level`).
- **Live Engine Monitoring**: Polls `http://127.0.0.1:8088/api/status` and `/api/models` every **2s** while the popover is open (and **8s** when closed) to show live state (`Running · Ready` / `Generating` / `Loading` / `Stopped`), active model, `GPU + ANE Co-Scheduled` indicator, chip name, and progress bar.
- **One-Click Controls**:
  - **Start / Stop Server** (launches `<repoRoot>/.venv/bin/mlx-het-turbo serve` or calls `POST /api/shutdown`)
  - **Open Web Studio** (`http://127.0.0.1:8088`)
  - **Model Switcher** (`Z-Image-Turbo`, `Qwen-Image-2.1-Turbo`, `FLUX.1-schnell`, and any backend-registered model via `POST /api/models/load`, with local downloaded status)
  - **Unload & Free RAM** (`POST /api/models/unload`)
  - **Open Outputs Folder** (`<repoRoot>/outputs` in Finder)
  - **Quit Menu Bar**

## Requirements

- macOS 14.0+ (Apple Silicon recommended)
- Xcode Command Line Tools (`xcode-select --install`)

## Build & Run

From the repository root:

```bash
bash macos/MLXHetTurboBar/build.sh
open macos/MLXHetTurboBar/build/MLXHetTurboBar.app
```

You can also run the headless Mach telemetry & API decoder self-test without launching the GUI:

```bash
macos/MLXHetTurboBar/build/MLXHetTurboBar.app/Contents/MacOS/MLXHetTurboBar --self-test
```

To remove the build output:

```bash
bash macos/MLXHetTurboBar/build.sh --clean
```

## Optional Environment Variables

- `MLX_HET_TURBO_ROOT`: Override automatic repository root detection (defaults to walking upward from the `.app` bundle or falling back to `~/mlx-het-turbo`).
- `MLX_HET_TURBO_URL`: Override the local server endpoint (default: `http://127.0.0.1:8088`).
