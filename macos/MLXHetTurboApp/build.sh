#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build"
APP_DISPLAY_NAME="MLX Het Turbo"
EXECUTABLE_NAME="MLXHetTurboApp"
APP_BUNDLE="${BUILD_DIR}/${APP_DISPLAY_NAME}.app"
CONTENTS_DIR="${APP_BUNDLE}/Contents"
MACOS_DIR="${CONTENTS_DIR}/MacOS"
RESOURCES_DIR="${CONTENTS_DIR}/Resources"

case "${1:-}" in
  --clean)
    if [[ -d "${BUILD_DIR}" ]]; then
      rm -rf "${BUILD_DIR}"
      echo "[${EXECUTABLE_NAME}] Cleaned ${BUILD_DIR}"
    else
      echo "[${EXECUTABLE_NAME}] Already clean (${BUILD_DIR} does not exist)"
    fi
    exit 0
    ;;
  --help|-h)
    cat <<EOF
Usage: bash macos/MLXHetTurboApp/build.sh [--clean]

Builds the standalone native macOS 14+ desktop application bundle at:
  macos/MLXHetTurboApp/build/MLX Het Turbo.app

Options:
  --clean   Remove macos/MLXHetTurboApp/build/
  --help    Show this help message
EOF
    exit 0
    ;;
  "")
    ;;
  *)
    echo "Unknown argument: $1" >&2
    exit 2
    ;;
esac

if [[ "$(uname -s)" != "Darwin" ]]; then
  echo "[${EXECUTABLE_NAME}] Error: macOS is required to compile ${APP_DISPLAY_NAME}." >&2
  exit 1
fi

if ! command -v swiftc >/dev/null 2>&1; then
  echo "[${EXECUTABLE_NAME}] Error: swiftc not found. Install Xcode Command Line Tools: xcode-select --install" >&2
  exit 1
fi

ARCH="$(uname -m)"
TARGET="${ARCH}-apple-macosx14.0"

mkdir -p "${MACOS_DIR}" "${RESOURCES_DIR}"

# 1. Generate minimalist geometric AppIcon.icns via CoreGraphics + iconutil
ICONSET_DIR="${BUILD_DIR}/AppIcon.iconset"
rm -rf "${ICONSET_DIR}"
echo "[${EXECUTABLE_NAME}] Generating AppIcon.icns..."
swift "${SCRIPT_DIR}/make_icon.swift" "${ICONSET_DIR}"
if command -v iconutil >/dev/null 2>&1; then
  iconutil -c icns "${ICONSET_DIR}" -o "${RESOURCES_DIR}/AppIcon.icns"
fi
rm -rf "${ICONSET_DIR}"

# 2. Compile Swift 6 sources strictly (-warnings-as-errors, zero external dependencies)
SOURCES=(
  "${SCRIPT_DIR}/SystemTelemetry.swift"
  "${SCRIPT_DIR}/Models.swift"
  "${SCRIPT_DIR}/VideoPlayerView.swift"
  "${SCRIPT_DIR}/EngineStore.swift"
  "${SCRIPT_DIR}/EditAnnotationView.swift"
  "${SCRIPT_DIR}/Views.swift"
  "${SCRIPT_DIR}/AppMain.swift"
)

echo "[${EXECUTABLE_NAME}] Compiling Swift 6 sources (${TARGET})..."
swiftc -O -parse-as-library -swift-version 6 -warnings-as-errors \
  -target "${TARGET}" \
  -framework AppKit \
  -framework SwiftUI \
  -framework Foundation \
  -framework UniformTypeIdentifiers \
  -framework ImageIO \
  -framework AVKit \
  -framework AVFoundation \
  "${SOURCES[@]}" \
  -o "${MACOS_DIR}/${EXECUTABLE_NAME}"

# 3. Write macOS desktop Info.plist
cat > "${CONTENTS_DIR}/Info.plist" <<'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleDevelopmentRegion</key>
    <string>en</string>
    <key>CFBundleDisplayName</key>
    <string>MLX Het Turbo</string>
    <key>CFBundleExecutable</key>
    <string>MLXHetTurboApp</string>
    <key>CFBundleIconFile</key>
    <string>AppIcon</string>
    <key>CFBundleIdentifier</key>
    <string>com.mlxhetturbo.app</string>
    <key>CFBundleInfoDictionaryVersion</key>
    <string>6.0</string>
    <key>CFBundleName</key>
    <string>MLX Het Turbo</string>
    <key>CFBundlePackageType</key>
    <string>APPL</string>
    <key>CFBundleShortVersionString</key>
    <string>0.5.0</string>
    <key>CFBundleVersion</key>
    <string>2</string>
    <key>LSMinimumSystemVersion</key>
    <string>14.0</string>
    <key>NSHighResolutionCapable</key>
    <true/>
    <key>NSPrincipalClass</key>
    <string>NSApplication</string>
    <key>NSAppTransportSecurity</key>
    <dict>
        <key>NSAllowsLocalNetworking</key>
        <true/>
    </dict>
</dict>
</plist>
PLIST

if command -v codesign >/dev/null 2>&1; then
  if [[ -n "${CODESIGN_IDENTITY:-}" ]]; then
    echo "[${EXECUTABLE_NAME}] Signing with Developer ID: ${CODESIGN_IDENTITY} (Hardened Runtime + timestamp)..."
    codesign --force --deep --options runtime --timestamp --sign "${CODESIGN_IDENTITY}" "${APP_BUNDLE}"
    codesign --verify --deep --strict --verbose=2 "${APP_BUNDLE}"
  else
    codesign --force --deep --sign - "${APP_BUNDLE}" >/dev/null 2>&1 || true
  fi
fi

echo "[${EXECUTABLE_NAME}] Built ${APP_BUNDLE}"
echo "[${EXECUTABLE_NAME}] Launch: open \"${APP_BUNDLE}\""
