#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build"
APP_DISPLAY_NAME="Picavinci"
EXECUTABLE_NAME="MLXHetTurboApp"
APP_BUNDLE="${BUILD_DIR}/${APP_DISPLAY_NAME}.app"
CONTENTS_DIR="${APP_BUNDLE}/Contents"
MACOS_DIR="${CONTENTS_DIR}/MacOS"
RESOURCES_DIR="${CONTENTS_DIR}/Resources"
FRAMEWORKS_DIR="${CONTENTS_DIR}/Frameworks"

APP_VERSION="${APP_VERSION:-0.6.5}"
SPARKLE_VERSION="${SPARKLE_VERSION:-2.10.1}"
SPARKLE_CACHE_DIR="${REPO_ROOT}/.cache/sparkle/${SPARKLE_VERSION}"
SPARKLE_FRAMEWORK_SRC="${SPARKLE_CACHE_DIR}/Sparkle.framework"
SPARKLE_PUBLIC_ED_KEY="${SPARKLE_PUBLIC_ED_KEY:-DLxueWPWCjIUKtcn9KSn0WFFNlM1HGsMTN6gnmj9BF0=}"
SPARKLE_FEED_URL="${SPARKLE_FEED_URL:-https://github.com/LiuTianjie/mlx-het-turbo/releases/latest/download/appcast.xml}"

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

Builds the standalone native macOS 14+ desktop application bundle with Sparkle 2 at:
  macos/MLXHetTurboApp/build/Picavinci.app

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

# 0. Ensure Sparkle 2.x framework is cached locally
if [[ ! -d "${SPARKLE_FRAMEWORK_SRC}" ]]; then
  echo "[${EXECUTABLE_NAME}] Downloading Sparkle ${SPARKLE_VERSION}..."
  mkdir -p "${SPARKLE_CACHE_DIR}"
  SPARKLE_ARCHIVE="${SPARKLE_CACHE_DIR}/Sparkle-${SPARKLE_VERSION}.tar.xz"
  curl -fsSL "https://github.com/sparkle-project/Sparkle/releases/download/${SPARKLE_VERSION}/Sparkle-${SPARKLE_VERSION}.tar.xz" \
    -o "${SPARKLE_ARCHIVE}"
  tar -xJf "${SPARKLE_ARCHIVE}" -C "${SPARKLE_CACHE_DIR}"
  rm -f "${SPARKLE_ARCHIVE}"
fi

ARCH="$(uname -m)"
TARGET="${ARCH}-apple-macosx14.0"

mkdir -p "${MACOS_DIR}" "${RESOURCES_DIR}" "${FRAMEWORKS_DIR}"

# 1. Embed Sparkle.framework (preserve symlinks via ditto)
rm -rf "${FRAMEWORKS_DIR}/Sparkle.framework"
ditto "${SPARKLE_FRAMEWORK_SRC}" "${FRAMEWORKS_DIR}/Sparkle.framework"

# 2. Generate AppIcon.icns from official PicavinciLogo.png + bundle brand assets
ICONSET_DIR="${BUILD_DIR}/AppIcon.iconset"
rm -rf "${ICONSET_DIR}"
echo "[${EXECUTABLE_NAME}] Generating AppIcon.icns..."
swift "${SCRIPT_DIR}/make_icon.swift" "${ICONSET_DIR}"
if command -v iconutil >/dev/null 2>&1; then
  iconutil -c icns "${ICONSET_DIR}" -o "${RESOURCES_DIR}/AppIcon.icns"
fi
rm -rf "${ICONSET_DIR}"

if [[ -d "${SCRIPT_DIR}/Resources" ]]; then
  cp -f "${SCRIPT_DIR}/Resources/PicavinciLogo.png" "${RESOURCES_DIR}/PicavinciLogo.png"
  cp -f "${SCRIPT_DIR}/Resources/YsabeauSC-Medium.ttf" "${RESOURCES_DIR}/YsabeauSC-Medium.ttf"
fi

# 2b. Bundle zero-Xcode install.sh, Python backend source (`runtime_src`), & pre-compiled ANE bridge (`libhet_ane.dylib`)
if [[ -f "${REPO_ROOT}/scripts/install.sh" ]]; then
  cp -f "${REPO_ROOT}/scripts/install.sh" "${RESOURCES_DIR}/install.sh"
  chmod +x "${RESOURCES_DIR}/install.sh"
fi

RUNTIME_SRC_DST="${RESOURCES_DIR}/runtime_src"
rm -rf "${RUNTIME_SRC_DST}"
mkdir -p "${RUNTIME_SRC_DST}/src"
cp -f "${REPO_ROOT}/pyproject.toml" "${RUNTIME_SRC_DST}/pyproject.toml"
if [[ -f "${REPO_ROOT}/README.md" ]]; then
  cp -f "${REPO_ROOT}/README.md" "${RUNTIME_SRC_DST}/README.md"
fi
rsync -a \
  --exclude='__pycache__' \
  --exclude='*.pyc' \
  --exclude='*.pyo' \
  --exclude='*.dylib' \
  --exclude='*.so' \
  --exclude='.DS_Store' \
  "${REPO_ROOT}/src/mlx_het_turbo" "${RUNTIME_SRC_DST}/src/"

ANE_SWIFT_SRC="${REPO_ROOT}/src/mlx_het_turbo/native/ane_ffn_bridge.swift"
BUNDLED_ANE_DYLIB="${FRAMEWORKS_DIR}/libhet_ane.dylib"
if [[ -f "${ANE_SWIFT_SRC}" ]]; then
  echo "[${EXECUTABLE_NAME}] Pre-compiling bundled Swift IOSurface ANE bridge (${TARGET})..."
  swiftc -O -emit-library \
    -target "${TARGET}" \
    -module-name het_ane \
    -framework Foundation \
    -framework CoreML \
    -framework CoreVideo \
    "${ANE_SWIFT_SRC}" \
    -o "${BUNDLED_ANE_DYLIB}"
fi

# 3. Compile Swift 6 sources strictly (-warnings-as-errors, linked against embedded Sparkle 2)
SOURCES=(
  "${SCRIPT_DIR}/SystemTelemetry.swift"
  "${SCRIPT_DIR}/Models.swift"
  "${SCRIPT_DIR}/PicavinciIcons.swift"
  "${SCRIPT_DIR}/PicavinciDesignSystem.swift"
  "${SCRIPT_DIR}/VideoPlayerView.swift"
  "${SCRIPT_DIR}/SparkleUpdater.swift"
  "${SCRIPT_DIR}/EngineStore.swift"
  "${SCRIPT_DIR}/EditAnnotationView.swift"
  "${SCRIPT_DIR}/DesignBoard.swift"
  "${SCRIPT_DIR}/CanvasComponents.swift"
  "${SCRIPT_DIR}/CanvasExamples.swift"
  "${SCRIPT_DIR}/DesignSurface.swift"
  "${SCRIPT_DIR}/CanvasVersions.swift"
  "${SCRIPT_DIR}/CanvasRetouch.swift"
  "${SCRIPT_DIR}/CanvasLayers.swift"
  "${SCRIPT_DIR}/CanvasCrop.swift"
  "${SCRIPT_DIR}/CanvasSelection.swift"
  "${SCRIPT_DIR}/DesignCanvasView.swift"
  "${SCRIPT_DIR}/StudioWorkspaceView.swift"
  "${SCRIPT_DIR}/GalleryWorkspaceView.swift"
  "${SCRIPT_DIR}/SiliconRuntimeViews.swift"
  "${SCRIPT_DIR}/SettingsWindowView.swift"
  "${SCRIPT_DIR}/Views.swift"
  "${SCRIPT_DIR}/AppMain.swift"
)

echo "[${EXECUTABLE_NAME}] Compiling Swift 6 sources (${TARGET}, Sparkle ${SPARKLE_VERSION})..."
swiftc -j "${SWIFT_BUILD_JOBS:-4}" -O -parse-as-library -swift-version 6 -warnings-as-errors \
  -target "${TARGET}" \
  -F "${FRAMEWORKS_DIR}" \
  -framework AppKit \
  -framework CoreImage \
  -framework CoreText \
  -framework SwiftUI \
  -framework Foundation \
  -framework UniformTypeIdentifiers \
  -framework ImageIO \
  -framework AVKit \
  -framework AVFoundation \
  -framework Sparkle \
  -Xlinker -rpath -Xlinker @executable_path/../Frameworks \
  "${SOURCES[@]}" \
  -o "${MACOS_DIR}/${EXECUTABLE_NAME}"

# 4. Write macOS desktop Info.plist with Sparkle 2 feed + EdDSA public key
cat > "${CONTENTS_DIR}/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>ATSApplicationFontsPath</key>
    <string>.</string>
    <key>CFBundleDevelopmentRegion</key>
    <string>en</string>
    <key>CFBundleDisplayName</key>
    <string>Picavinci</string>
    <key>CFBundleExecutable</key>
    <string>MLXHetTurboApp</string>
    <key>CFBundleIconFile</key>
    <string>AppIcon</string>
    <key>CFBundleIdentifier</key>
    <string>com.mlxhetturbo.app</string>
    <key>CFBundleInfoDictionaryVersion</key>
    <string>6.0</string>
    <key>CFBundleName</key>
    <string>Picavinci</string>
    <key>CFBundlePackageType</key>
    <string>APPL</string>
    <key>CFBundleShortVersionString</key>
    <string>${APP_VERSION}</string>
    <key>CFBundleVersion</key>
    <string>${APP_VERSION}</string>
    <key>LSMinimumSystemVersion</key>
    <string>14.0</string>
    <key>NSHighResolutionCapable</key>
    <true/>
    <key>NSPrincipalClass</key>
    <string>NSApplication</string>
    <key>SUFeedURL</key>
    <string>${SPARKLE_FEED_URL}</string>
    <key>SUPublicEDKey</key>
    <string>${SPARKLE_PUBLIC_ED_KEY}</string>
    <key>SUEnableAutomaticChecks</key>
    <true/>
    <key>SUScheduledCheckInterval</key>
    <integer>86400</integer>
    <key>NSAppTransportSecurity</key>
    <dict>
        <key>NSAllowsLocalNetworking</key>
        <true/>
    </dict>
</dict>
</plist>
PLIST

# 5. Code signing (inside-out for Sparkle 2 XPCServices + Hardened Runtime + Notarization compliance)
if command -v codesign >/dev/null 2>&1; then
  SPARKLE_V="${FRAMEWORKS_DIR}/Sparkle.framework/Versions/B"
  if [[ -n "${CODESIGN_IDENTITY:-}" ]]; then
    echo "[${EXECUTABLE_NAME}] Signing Sparkle 2 nested components & app with Developer ID: ${CODESIGN_IDENTITY}..."
    codesign --force --options runtime --timestamp --sign "${CODESIGN_IDENTITY}" "${SPARKLE_V}/XPCServices/Downloader.xpc"
    codesign --force --options runtime --timestamp --sign "${CODESIGN_IDENTITY}" "${SPARKLE_V}/XPCServices/Installer.xpc"
    codesign --force --options runtime --timestamp --sign "${CODESIGN_IDENTITY}" "${SPARKLE_V}/Autoupdate"
    codesign --force --options runtime --timestamp --sign "${CODESIGN_IDENTITY}" "${SPARKLE_V}/Updater.app"
    codesign --force --options runtime --timestamp --sign "${CODESIGN_IDENTITY}" "${FRAMEWORKS_DIR}/Sparkle.framework"
    if [[ -f "${BUNDLED_ANE_DYLIB}" ]]; then
      codesign --force --options runtime --timestamp --sign "${CODESIGN_IDENTITY}" "${BUNDLED_ANE_DYLIB}"
    fi
    codesign --force --options runtime --timestamp --sign "${CODESIGN_IDENTITY}" "${APP_BUNDLE}"
    codesign --verify --deep --strict --verbose=2 "${APP_BUNDLE}"
  else
    codesign --force --sign - "${SPARKLE_V}/XPCServices/Downloader.xpc" >/dev/null 2>&1 || true
    codesign --force --sign - "${SPARKLE_V}/XPCServices/Installer.xpc" >/dev/null 2>&1 || true
    codesign --force --sign - "${SPARKLE_V}/Autoupdate" >/dev/null 2>&1 || true
    codesign --force --sign - "${SPARKLE_V}/Updater.app" >/dev/null 2>&1 || true
    codesign --force --sign - "${FRAMEWORKS_DIR}/Sparkle.framework" >/dev/null 2>&1 || true
    if [[ -f "${BUNDLED_ANE_DYLIB}" ]]; then
      codesign --force --sign - "${BUNDLED_ANE_DYLIB}" >/dev/null 2>&1 || true
    fi
    codesign --force --sign - "${APP_BUNDLE}" >/dev/null 2>&1 || true
  fi
fi

echo "[${EXECUTABLE_NAME}] Built ${APP_BUNDLE} (v${APP_VERSION}, Sparkle ${SPARKLE_VERSION})"
echo "[${EXECUTABLE_NAME}] Launch: open \"${APP_BUNDLE}\""
