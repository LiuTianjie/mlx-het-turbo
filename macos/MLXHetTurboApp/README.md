# Picavinci — Native macOS Creative Studio (`mlx-het-turbo`)

**Picavinci** (`Picavinci.app`) is the flagship native Swift 6 macOS desktop studio built on top of the `mlx-het-turbo` heterogeneous Apple Silicon GPU × ANE inference engine (`v0.6.1`).

Compiled directly against the macOS 14+ SDK (`SwiftUI`, `AppKit`, `AVKit`, `AVFoundation`, `CoreImage`, `CoreText`, `Darwin` Mach VM) via `swiftc -O -parse-as-library -swift-version 6 -warnings-as-errors`, with embedded **Sparkle 2** EdDSA auto-updates and 55 bespoke geometric optical SVG icons.

## Workspaces

1. **Studio (`⌘1`)** — Unified monochrome Aerospace Obsidian Darkroom & Anodized Silver Light Studio with three seamless creative modes: **Text-to-Image** (`Z-Image-Turbo`, `Qwen-Image-2.1`, `FLUX.1-schnell`), **Local ROI Retouch** (cached CoreImage feathered brush/box mask, split-curtain wiper, tonal histogram, zero-drift inpainting), and **Cinema Audio-Video** (`MiniMax-H3 33.1B` 24fps + `32 kHz` stereo with floating QuickTime X transport & live waveform HUD).
2. **Gallery (`⌘2`)** — Frameless aspect-aware Masonry art wall & Finder Gallery carousel with column density scrubber, time/duration sorting, timestamp + generation-seconds badges, and 120 Hz full-resolution Lightbox.
3. **Silicon (`⌘3`)** — Calm Apple Pro telemetry instrument reading Darwin Mach `host_statistics64` / `vm.swapusage` directly in-process: 60-second unified memory sparkline, reconciled memory bar, Metal GPU × ANE Auto-Nash equilibrium bars, and MiniMax-H3 auto-scheduling policy.
4. **Engine (`⌘4`)** — Single-line runtime control toolbar, 4 visual Model Portals with live loading progress and 1-click Load/Unload/Download, plus 1-click OpenAI `/v1` API (`curl`) and 8-Tool MCP JSON cards.

## Build, Self-Test & Notarize

```bash
# Build Picavinci.app (~3 seconds)
bash macos/MLXHetTurboApp/build.sh

# Launch Picavinci
open "macos/MLXHetTurboApp/build/Picavinci.app"

# Headless telemetry, discovery & contract self-test
"macos/MLXHetTurboApp/build/Picavinci.app/Contents/MacOS/MLXHetTurboApp" --self-test

# Sign with Developer ID, Apple-notarize, staple .app + .dmg, and sign Sparkle 2 appcast.xml
APP_VERSION="0.6.1" \
CODESIGN_IDENTITY="Developer ID Application: ..." \
NOTARY_PROFILE="mlx-het-turbo-notary" \
bash macos/MLXHetTurboApp/notarize.sh

# Remove build artifacts
bash macos/MLXHetTurboApp/build.sh --clean
```
