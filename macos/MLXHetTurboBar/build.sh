#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build"
APP_NAME="MLXHetTurboBar"
APP_BUNDLE="${BUILD_DIR}/${APP_NAME}.app"
CONTENTS_DIR="${APP_BUNDLE}/Contents"
MACOS_DIR="${CONTENTS_DIR}/MacOS"
SOURCE_FILE="${SCRIPT_DIR}/${APP_NAME}.swift"

case "${1:-}" in
  --clean)
    if [[ -d "${BUILD_DIR}" ]]; then
      rm -rf "${BUILD_DIR}"
      echo "[${APP_NAME}] Cleaned ${BUILD_DIR}"
    else
      echo "[${APP_NAME}] Already clean (${BUILD_DIR} does not exist)"
    fi
    exit 0
    ;;
  --help|-h)
    cat <<EOF
Usage: bash macos/MLXHetTurboBar/build.sh [--clean]

Builds a standalone, zero-dependency macOS 14+ Menu Bar .app bundle at:
  macos/MLXHetTurboBar/build/MLXHetTurboBar.app

Options:
  --clean   Remove macos/MLXHetTurboBar/build/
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
  echo "[${APP_NAME}] Error: macOS is required to compile ${APP_NAME}." >&2
  exit 1
fi

if ! command -v swiftc >/dev/null 2>&1; then
  echo "[${APP_NAME}] Error: swiftc not found. Install Xcode Command Line Tools: xcode-select --install" >&2
  exit 1
fi

ARCH="$(uname -m)"
TARGET="${ARCH}-apple-macosx14.0"

mkdir -p "${MACOS_DIR}"

echo "[${APP_NAME}] Compiling ${SOURCE_FILE} (${TARGET})..."
swiftc -O -parse-as-library \
  -target "${TARGET}" \
  -framework AppKit \
  -framework SwiftUI \
  -framework Foundation \
  "${SOURCE_FILE}" \
  -o "${MACOS_DIR}/${APP_NAME}"

cat > "${CONTENTS_DIR}/Info.plist" <<'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleDevelopmentRegion</key>
    <string>en</string>
    <key>CFBundleDisplayName</key>
    <string>mlx-het-turbo</string>
    <key>CFBundleExecutable</key>
    <string>MLXHetTurboBar</string>
    <key>CFBundleIdentifier</key>
    <string>com.mlxhetturbo.menubar</string>
    <key>CFBundleInfoDictionaryVersion</key>
    <string>6.0</string>
    <key>CFBundleName</key>
    <string>MLXHetTurboBar</string>
    <key>CFBundlePackageType</key>
    <string>APPL</string>
    <key>CFBundleShortVersionString</key>
    <string>0.2.0</string>
    <key>CFBundleVersion</key>
    <string>1</string>
    <key>LSMinimumSystemVersion</key>
    <string>14.0</string>
    <key>LSUIElement</key>
    <true/>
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
  codesign --force --deep --sign - "${APP_BUNDLE}" >/dev/null 2>&1 || true
fi

echo "[${APP_NAME}] Built ${APP_BUNDLE}"
echo "[${APP_NAME}] Launch: open \"${APP_BUNDLE}\""
