#!/usr/bin/env bash
set -euo pipefail

# Build, Developer-ID sign (Hardened Runtime), notarize via Apple notarytool,
# staple the notarization ticket, verify Gatekeeper (`spctl`), and package both
# a distributable .zip and drag-to-Applications .dmg.
#
# Usage:
#   CODESIGN_IDENTITY="Developer ID Application: Your Name (TEAMID)" \
#   NOTARY_PROFILE="mlx-het-turbo-notary" \
#   bash macos/MLXHetTurboApp/notarize.sh
#
# One-time Keychain profile setup (Apple ID + App-Specific Password):
#   xcrun notarytool store-credentials "mlx-het-turbo-notary" \
#     --apple-id "you@example.com" \
#     --team-id "YOUR_TEAM_ID" \
#     --password "xxxx-xxxx-xxxx-xxxx"
#
# Or with an App Store Connect API Key (.p8):
#   xcrun notarytool store-credentials "mlx-het-turbo-notary" \
#     --key /path/to/AuthKey_KEYID.p8 \
#     --key-id "KEYID" \
#     --issuer "ISSUER_UUID"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build"
APP_DISPLAY_NAME="MLX Het Turbo"
APP_BUNDLE="${BUILD_DIR}/${APP_DISPLAY_NAME}.app"
VERSION="${APP_VERSION:-0.4.0}"
ARCH="$(uname -m)"

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
  sed -n '3,24p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
  exit 0
fi

if [[ -z "${CODESIGN_IDENTITY:-}" ]]; then
  echo "[notarize] Error: set CODESIGN_IDENTITY to a valid 'Developer ID Application: ...' identity." >&2
  echo "[notarize] Available signing identities on this Mac:" >&2
  security find-identity -v -p codesigning >&2 || true
  exit 1
fi

if [[ -z "${NOTARY_PROFILE:-}" ]]; then
  echo "[notarize] Error: set NOTARY_PROFILE to an xcrun notarytool keychain profile name." >&2
  echo "[notarize] Run: bash macos/MLXHetTurboApp/notarize.sh --help" >&2
  exit 1
fi

# 1. Build and sign with Hardened Runtime + secure timestamp
CODESIGN_IDENTITY="${CODESIGN_IDENTITY}" bash "${SCRIPT_DIR}/build.sh"

# 2. Submit initial archive for Apple notarization
SUBMIT_ZIP="${BUILD_DIR}/MLX-Het-Turbo-notary-submit.zip"
rm -f "${SUBMIT_ZIP}"
echo "[notarize] Archiving ${APP_BUNDLE} for Apple notarization..."
ditto -c -k --sequesterRsrc --keepParent "${APP_BUNDLE}" "${SUBMIT_ZIP}"

echo "[notarize] Submitting to Apple notary service (profile=${NOTARY_PROFILE})..."
xcrun notarytool submit "${SUBMIT_ZIP}" \
  --keychain-profile "${NOTARY_PROFILE}" \
  --wait
rm -f "${SUBMIT_ZIP}"

# 3. Staple ticket to .app and verify Gatekeeper acceptance
echo "[notarize] Stapling notarization ticket to ${APP_BUNDLE}..."
xcrun stapler staple "${APP_BUNDLE}"
xcrun stapler validate "${APP_BUNDLE}"
spctl --assess --type execute --verbose=4 "${APP_BUNDLE}"

# 4. Create final distributable .zip (contains stapled .app)
DIST_ZIP="${BUILD_DIR}/MLX-Het-Turbo-v${VERSION}-macOS-${ARCH}.zip"
rm -f "${DIST_ZIP}"
ditto -c -k --sequesterRsrc --keepParent "${APP_BUNDLE}" "${DIST_ZIP}"

# 5. Create signed & notarized drag-to-Applications .dmg
DMG_STAGE="${BUILD_DIR}/dmg_stage"
DIST_DMG="${BUILD_DIR}/MLX-Het-Turbo-v${VERSION}-macOS-${ARCH}.dmg"
rm -rf "${DMG_STAGE}" "${DIST_DMG}"
mkdir -p "${DMG_STAGE}"
ditto "${APP_BUNDLE}" "${DMG_STAGE}/${APP_DISPLAY_NAME}.app"
ln -s /Applications "${DMG_STAGE}/Applications"

echo "[notarize] Creating ${DIST_DMG}..."
hdiutil create -volname "${APP_DISPLAY_NAME}" \
  -srcfolder "${DMG_STAGE}" \
  -ov -format UDZO \
  "${DIST_DMG}" >/dev/null
rm -rf "${DMG_STAGE}"

codesign --force --timestamp --sign "${CODESIGN_IDENTITY}" "${DIST_DMG}"
xcrun notarytool submit "${DIST_DMG}" \
  --keychain-profile "${NOTARY_PROFILE}" \
  --wait
xcrun stapler staple "${DIST_DMG}"
spctl --assess --type open --context context:primary-signature --verbose=4 "${DIST_DMG}"

echo "[notarize] Done! Notarized & stapled artifacts:"
echo "  ZIP: ${DIST_ZIP}"
echo "  DMG: ${DIST_DMG}"
