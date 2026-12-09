#!/usr/bin/env bash
set -euo pipefail

# Build, Developer-ID sign (Hardened Runtime, including Sparkle 2 XPC services),
# notarize via Apple notarytool, staple tickets, verify Gatekeeper (`spctl`),
# package both .zip and drag-to-Applications .dmg, and generate EdDSA-signed
# Sparkle 2 `appcast.xml` for GitHub Releases in-app auto-updates.
#
# Usage:
#   APP_VERSION="0.5.1" \
#   CODESIGN_IDENTITY="Developer ID Application: Your Name (TEAMID)" \
#   NOTARY_PROFILE="mlx-het-turbo-notary" \
#   bash macos/MLXHetTurboApp/notarize.sh

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build"
APP_DISPLAY_NAME="Picavinci"
APP_BUNDLE="${BUILD_DIR}/${APP_DISPLAY_NAME}.app"
VERSION="${APP_VERSION:-0.6.5}"
ARCH="$(uname -m)"
SPARKLE_VERSION="${SPARKLE_VERSION:-2.10.1}"
SPARKLE_ACCOUNT="${SPARKLE_ACCOUNT:-mlx-het-turbo}"
SPARKLE_SIGN_BIN="${REPO_ROOT}/.cache/sparkle/${SPARKLE_VERSION}/bin/sign_update"
GITHUB_REPO="${GITHUB_REPO:-LiuTianjie/mlx-het-turbo}"

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
  sed -n '3,14p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
  exit 0
fi

if [[ -z "${CODESIGN_IDENTITY:-}" ]]; then
  echo "[notarize] Error: set CODESIGN_IDENTITY to a valid 'Developer ID Application: ...' identity." >&2
  security find-identity -v -p codesigning >&2 || true
  exit 1
fi

if [[ -z "${NOTARY_PROFILE:-}" ]]; then
  echo "[notarize] Error: set NOTARY_PROFILE to an xcrun notarytool keychain profile name." >&2
  exit 1
fi

# 1. Build and sign with Hardened Runtime + secure timestamp (inside-out for Sparkle 2)
APP_VERSION="${VERSION}" CODESIGN_IDENTITY="${CODESIGN_IDENTITY}" bash "${SCRIPT_DIR}/build.sh"

# 2. Submit initial archive for Apple notarization
SUBMIT_ZIP="${BUILD_DIR}/Picavinci-notary-submit.zip"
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

# 4. Create final distributable .zip (contains stapled .app — used by Sparkle 2 in-app updates)
DIST_ZIP="${BUILD_DIR}/Picavinci-v${VERSION}-macOS-${ARCH}.zip"
rm -f "${DIST_ZIP}"
ditto -c -k --sequesterRsrc --keepParent "${APP_BUNDLE}" "${DIST_ZIP}"

# 5. Generate Sparkle 2 EdDSA-signed appcast.xml for GitHub Releases
APPCAST_XML="${BUILD_DIR}/appcast.xml"
if [[ -x "${SPARKLE_SIGN_BIN}" ]]; then
  echo "[notarize] Signing ${DIST_ZIP} with Sparkle 2 EdDSA key (account=${SPARKLE_ACCOUNT})..."
  SIGN_OUT="$("${SPARKLE_SIGN_BIN}" --account "${SPARKLE_ACCOUNT}" "${DIST_ZIP}")"
  # Parse sparkle:edSignature="..." and length="..."
  ED_SIG="$(printf '%s\n' "${SIGN_OUT}" | sed -n 's/.*sparkle:edSignature="\([^"]*\)".*/\1/p')"
  ZIP_LEN="$(stat -f%z "${DIST_ZIP}")"
  PUB_DATE="$(LC_ALL=C date -u '+%a, %d %b %Y %H:%M:%S +0000')"
  ZIP_URL="https://github.com/${GITHUB_REPO}/releases/download/v${VERSION}/Picavinci-v${VERSION}-macOS-${ARCH}.zip"
  NOTES_URL="https://github.com/${GITHUB_REPO}/releases/tag/v${VERSION}"

  cat > "${APPCAST_XML}" <<XML
<?xml version="1.0" encoding="utf-8"?>
<rss version="2.0" xmlns:sparkle="http://www.andymatuschak.org/xml-namespaces/sparkle" xmlns:dc="http://purl.org/dc/elements/1.1/">
  <channel>
    <title>Picavinci (mlx-het-turbo) Updates</title>
    <link>https://github.com/${GITHUB_REPO}</link>
    <description>Official signed and Apple-notarized releases for Picavinci, powered by mlx-het-turbo (Apple Silicon).</description>
    <language>zh-cn</language>
    <item>
      <title>Version ${VERSION}</title>
      <pubDate>${PUB_DATE}</pubDate>
      <sparkle:version>${VERSION}</sparkle:version>
      <sparkle:shortVersionString>${VERSION}</sparkle:shortVersionString>
      <sparkle:minimumSystemVersion>14.0</sparkle:minimumSystemVersion>
      <sparkle:releaseNotesLink>${NOTES_URL}</sparkle:releaseNotesLink>
      <enclosure url="${ZIP_URL}"
                 length="${ZIP_LEN}"
                 type="application/octet-stream"
                 sparkle:edSignature="${ED_SIG}"/>
    </item>
  </channel>
</rss>
XML
  echo "[notarize] Generated Sparkle 2 appcast: ${APPCAST_XML}"
else
  echo "[notarize] Warning: Sparkle sign_update not found at ${SPARKLE_SIGN_BIN}; skipping appcast.xml" >&2
fi

# 6. Create signed & notarized drag-to-Applications .dmg
DMG_STAGE="${BUILD_DIR}/dmg_stage"
DIST_DMG="${BUILD_DIR}/Picavinci-v${VERSION}-macOS-${ARCH}.dmg"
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
echo "  ZIP:     ${DIST_ZIP}"
echo "  DMG:     ${DIST_DMG}"
echo "  APPCAST: ${APPCAST_XML}"
