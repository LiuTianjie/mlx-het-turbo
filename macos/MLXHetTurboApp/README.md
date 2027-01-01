# Picavinci — Native macOS Creative Studio (`mlx-het-turbo`)

**Picavinci** (`Picavinci.app`) is the flagship native Swift 6 macOS desktop studio built on top of the `mlx-het-turbo` heterogeneous Apple Silicon GPU × ANE inference engine (`v0.6.5`).

Compiled directly against the macOS 14+ SDK (`SwiftUI`, `AppKit`, `AVKit`, `AVFoundation`, `CoreImage`, `CoreText`, `Darwin` Mach VM) via `swiftc -O -parse-as-library -swift-version 6 -warnings-as-errors`, with embedded **Sparkle 2** EdDSA auto-updates and 55 bespoke geometric optical SVG icons.

## Design canvas

Picavinci opens in Canvas (`⌘5`). Use the folder menu to create or switch projects and click the project title to rename it. The app stores project data and private image copies in `~/Library/Application Support/Picavinci/Canvas/`. Removing a frame leaves its original file and Gallery entry intact.

### Working on the canvas

- Drop Finder images where you want them, paste an image with `⌘V`, import with `⌘O`, or use **Add to Current Canvas** in Gallery. Explicit drops can overlap. New generations seek open space. Related revisions branch beside their source.
- Select with `V`, Shift-click to add or remove, drag a marquee, or use `⌘A`. Use `H` or hold Space to pan. Pinch to zoom at the pointer. Double-click to focus a frame and use `⌘0` to fit all.
- Drag to move. Option-drag copies, Command bypasses snapping and Shift constrains movement. Arrow keys nudge by one canvas unit or ten with Shift. Drag corners to resize proportionally, edges to stretch, and the circular handle to rotate. Shift snaps rotation to 15°.
- Use the floating selection bar to crop a base image, align and distribute objects, or group (`⌘G`) and ungroup (`⇧⌘G`). Groups can move, scale and rotate together. Arrange reorganizes the board by revision and batch, keeping locked objects and grouped compositions in place relative to their members.
- The **Layers** button opens a front-to-back list. Drag to reorder or use `⌘[` / `⌘]` and add Shift for bottom/top. Select individual group members here, lock or hide content, or edit layer names, positions, dimensions and angles. Canvas units control placement and scale. A single export uses the cropped source resolution, adjusted for changed proportions and rotation.
- Add a blank frame with `F` or editable text with `T`. Export a transparent PNG of the selection with `⇧⌘E`. Multiple visible frames are composited in stacking order with the highest source pixel density, capped at 16,384 pixels per side and 64 megapixels.
- Undo and redo edits with `⌘Z` and `⇧⌘Z` while the canvas has focus. The clock icon saves named project versions that survive relaunch. Restoring a version can be undone in the current session.

### Revising images

Select an image and choose **Retouch**. Pick a foreground subject with macOS Vision, draw or erase a mask, or use a box. Refine the selection with inversion, feathering and its own undo history. **Adjust** changes hue, saturation and exposure without a model or server. **Create version** preserves the source and carries its text, crop and transform to a new frame. Compare the result to its parent or select any two images to compare with a wipe or side by side.

The local runtime and model weights are required for text-guided generation and inpainting. Missing components need a first-time download. Enter a brief and press `⌘Return` to generate. **3 styles** runs three predefined art directions in sequence. Use Tab on an image for a whole-image revision, or **Retouch → Inpaint** to restrict a change to the mask. The assistant panel uses the local image endpoints and has no cloud chat dependency.

## Other workspaces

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
APP_VERSION="0.6.5" \
CODESIGN_IDENTITY="Developer ID Application: ..." \
NOTARY_PROFILE="mlx-het-turbo-notary" \
bash macos/MLXHetTurboApp/notarize.sh

# Remove build artifacts
bash macos/MLXHetTurboApp/build.sh --clean
```
