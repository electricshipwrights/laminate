#!/usr/bin/env bash
set -euo pipefail

# Packages `Laminate Stage.app` (with bundled `lam-stage` + `lam` compiler + icon + auto-update metadata).
#
# Environment variables:
#   OUT_DIR                  Output directory (default: dist)
#   VERSION                  CFBundleShortVersionString (default: 0.1.0)
#   BUILD_NUMBER             Monotonic integer CFBundleVersion (default: 1)
#   COMMIT_SHA               Git SHA embedded in update.json (default: git rev-parse --short HEAD)
#   FEED_URL                 Auto-update feed URL (default: GitHub stage-latest update.json)
#   UPDATE_PUBLIC_KEY        Optional base64 Ed25519 public key embedded in Info.plist
#   UPDATE_PRIVATE_KEY       Optional base64 Ed25519 raw private key (32 bytes) to sign release zip
#   CODESIGN_IDENTITY        Optional Developer ID identity (default: "-" ad-hoc)
#   DOWNLOAD_BASE_URL        Base URL prefix for update.json download link
#   PACKAGE_RELEASE_ASSETS   If "1", also creates zip, update.json, and install.sh in OUT_DIR

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
OUT_DIR="${OUT_DIR:-$ROOT_DIR/dist}"
VERSION="${VERSION:-0.1.0}"
BUILD_NUMBER="${BUILD_NUMBER:-1}"
COMMIT_SHA="${COMMIT_SHA:-$(git -C "$ROOT_DIR" rev-parse --short HEAD 2>/dev/null || echo dev)}"
FEED_URL="${FEED_URL:-https://github.com/electricshipwrights/laminate/releases/download/stage-latest/update.json}"
DOWNLOAD_BASE_URL="${DOWNLOAD_BASE_URL:-https://github.com/electricshipwrights/laminate/releases/download/stage-latest}"
UPDATE_PUBLIC_KEY="${UPDATE_PUBLIC_KEY:-}"
UPDATE_PRIVATE_KEY="${UPDATE_PRIVATE_KEY:-}"
CODESIGN_IDENTITY="${CODESIGN_IDENTITY:--}"
PACKAGE_RELEASE_ASSETS="${PACKAGE_RELEASE_ASSETS:-0}"

APP_NAME="Laminate Stage"
APP_BUNDLE="$OUT_DIR/${APP_NAME}.app"
BUNDLE_ID="com.electricshipwrights.laminate.stage"

mkdir -p "$OUT_DIR"

echo "==> Building lam-stage (release)..."
swift build --package-path "$ROOT_DIR/runtime" -c release --product lam-stage
STAGE_BIN="$(swift build --package-path "$ROOT_DIR/runtime" -c release --show-bin-path)/lam-stage"

echo "==> Building lam compiler..."
LAM_BIN="$OUT_DIR/lam"
(cd "$ROOT_DIR" && go build -o "$LAM_BIN" ./cmd/lam)

echo "==> Generating AppIcon.icns..."
ICONSET_DIR="$(mktemp -d)/AppIcon.iconset"
swift "$ROOT_DIR/scripts/make_stage_icon.swift" "$ICONSET_DIR"
ICNS_PATH="$(dirname "$ICONSET_DIR")/AppIcon.icns"
iconutil -c icns "$ICONSET_DIR" -o "$ICNS_PATH"

echo "==> Assembling ${APP_BUNDLE}..."
rm -rf "$APP_BUNDLE"
mkdir -p "$APP_BUNDLE/Contents/MacOS" "$APP_BUNDLE/Contents/Resources"
cp "$STAGE_BIN" "$APP_BUNDLE/Contents/MacOS/lam-stage"
cp "$LAM_BIN" "$APP_BUNDLE/Contents/MacOS/lam"
chmod +x "$APP_BUNDLE/Contents/MacOS/lam-stage" "$APP_BUNDLE/Contents/MacOS/lam"
cp "$ICNS_PATH" "$APP_BUNDLE/Contents/Resources/AppIcon.icns"
rm -rf "$(dirname "$ICONSET_DIR")" "$LAM_BIN"

PUBKEY_PLIST_ENTRY=""
if [ -n "$UPDATE_PUBLIC_KEY" ]; then
    PUBKEY_PLIST_ENTRY="    <key>LamStageUpdatePublicKey</key>
    <string>${UPDATE_PUBLIC_KEY}</string>"
fi

cat > "$APP_BUNDLE/Contents/Info.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleDevelopmentRegion</key>
    <string>en</string>
    <key>CFBundleDisplayName</key>
    <string>${APP_NAME}</string>
    <key>CFBundleExecutable</key>
    <string>lam-stage</string>
    <key>CFBundleIconFile</key>
    <string>AppIcon</string>
    <key>CFBundleIdentifier</key>
    <string>${BUNDLE_ID}</string>
    <key>CFBundleInfoDictionaryVersion</key>
    <string>6.0</string>
    <key>CFBundleName</key>
    <string>${APP_NAME}</string>
    <key>CFBundlePackageType</key>
    <string>APPL</string>
    <key>CFBundleShortVersionString</key>
    <string>${VERSION}</string>
    <key>CFBundleVersion</key>
    <string>${BUILD_NUMBER}</string>
    <key>LSMinimumSystemVersion</key>
    <string>15.0</string>
    <key>NSHighResolutionCapable</key>
    <true/>
    <key>NSPrincipalClass</key>
    <string>NSApplication</string>
    <key>LamStageUpdateFeedURL</key>
    <string>${FEED_URL}</string>
${PUBKEY_PLIST_ENTRY}
    <key>CFBundleDocumentTypes</key>
    <array>
        <dict>
            <key>CFBundleTypeName</key>
            <string>Laminate Stage Asset</string>
            <key>CFBundleTypeRole</key>
            <string>Viewer</string>
            <key>CFBundleTypeExtensions</key>
            <array>
                <string>stl</string>
                <string>obj</string>
                <string>npy</string>
                <string>lamp</string>
                <string>lay</string>
            </array>
        </dict>
    </array>
</dict>
</plist>
EOF

echo "==> Signing ${APP_BUNDLE} (identity: ${CODESIGN_IDENTITY})..."
if [ "$CODESIGN_IDENTITY" = "-" ]; then
    codesign --force --deep --sign - "$APP_BUNDLE"
else
    codesign --force --deep --options runtime --timestamp --sign "$CODESIGN_IDENTITY" "$APP_BUNDLE"
fi
codesign --verify --deep --strict "$APP_BUNDLE"

if [ "$PACKAGE_RELEASE_ASSETS" = "1" ]; then
    ARCH="$(uname -m)"
    ZIP_NAME="LaminateStage-${VERSION}-${ARCH}.zip"
    ZIP_PATH="$OUT_DIR/$ZIP_NAME"
    rm -f "$ZIP_PATH"
    ditto -c -k --sequesterRsrc --keepParent "$APP_BUNDLE" "$ZIP_PATH"
    SHA256="$(shasum -a 256 "$ZIP_PATH" | awk '{print $1}')"

    SIG_JSON="null"
    if [ -n "$UPDATE_PRIVATE_KEY" ]; then
        SIG_B64="$(UPDATE_PRIVATE_KEY="$UPDATE_PRIVATE_KEY" swift - "$ZIP_PATH" <<'SWIFT'
import CryptoKit
import Foundation
guard let keyB64 = ProcessInfo.processInfo.environment["UPDATE_PRIVATE_KEY"],
      let keyData = Data(base64Encoded: keyB64) else {
    fputs("Invalid UPDATE_PRIVATE_KEY\n", stderr)
    exit(1)
}
let key = try Curve25519.Signing.PrivateKey(rawRepresentation: keyData)
let payload = try Data(contentsOf: URL(fileURLWithPath: CommandLine.arguments[1]))
let sig = try key.signature(for: payload)
print(sig.base64EncodedString())
SWIFT
)"
        SIG_JSON="\"${SIG_B64}\""
    fi

    PUBLISHED_AT="$(date -u +"%Y-%m-%dT%H:%M:%SZ")"
    cat > "$OUT_DIR/update.json" <<EOF
{
  "version": "${VERSION}",
  "build": ${BUILD_NUMBER},
  "url": "${DOWNLOAD_BASE_URL}/${ZIP_NAME}",
  "sha256": "${SHA256}",
  "signature": ${SIG_JSON},
  "commit": "${COMMIT_SHA}",
  "notes": "Automated build from main (${COMMIT_SHA})",
  "publishedAt": "${PUBLISHED_AT}"
}
EOF

    cat > "$OUT_DIR/install.sh" <<'INSTALL_EOF'
#!/usr/bin/env bash
set -euo pipefail

FEED_URL="${LAM_STAGE_UPDATE_URL:-https://github.com/electricshipwrights/laminate/releases/download/stage-latest/update.json}"
INSTALL_DIR="${LAM_STAGE_INSTALL_DIR:-/Applications}"
APP_PATH="$INSTALL_DIR/Laminate Stage.app"

if [ ! -d "$INSTALL_DIR" ] || [ ! -w "$INSTALL_DIR" ]; then
    echo "ERROR: Install directory '$INSTALL_DIR' does not exist or is not writable." >&2
    echo "Set LAM_STAGE_INSTALL_DIR=~/Applications or fix permissions on '$INSTALL_DIR'." >&2
    exit 1
fi

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

echo "Fetching latest Laminate Stage manifest..."
curl -fsSL "$FEED_URL" -o "$TMP_DIR/update.json"

read -r VERSION DL_URL EXPECTED_SHA < <(python3 -c '
import json, sys
m = json.load(open(sys.argv[1]))
print(m["version"], m["url"], m["sha256"])
' "$TMP_DIR/update.json")

case "$DL_URL" in
    https://github.com/*|https://objects.githubusercontent.com/*|https://release-assets.githubusercontent.com/*|https://github-releases.githubusercontent.com/*) ;;
    *)
        echo "ERROR: Refusing untrusted download URL: $DL_URL" >&2
        exit 1
        ;;
esac

echo "Downloading Laminate Stage v${VERSION}..."
curl -fsSL "$DL_URL" -o "$TMP_DIR/LaminateStage.zip"

ACTUAL_SHA="$(shasum -a 256 "$TMP_DIR/LaminateStage.zip" | awk '{print $1}')"
if [ "$ACTUAL_SHA" != "$EXPECTED_SHA" ]; then
    echo "ERROR: SHA-256 mismatch (expected $EXPECTED_SHA, got $ACTUAL_SHA)" >&2
    exit 1
fi

if pgrep -x "lam-stage" >/dev/null 2>&1; then
    echo "Asking running Laminate Stage to quit..."
    osascript -e 'tell application "Laminate Stage" to quit' 2>/dev/null || true
    for _ in 1 2 3 4 5 6 7 8 9 10; do
        pgrep -x "lam-stage" >/dev/null 2>&1 || break
        sleep 0.5
    done
fi

echo "Installing to ${APP_PATH}..."
ditto -xk "$TMP_DIR/LaminateStage.zip" "$TMP_DIR/unpacked"
rm -rf "$APP_PATH"
mv "$TMP_DIR/unpacked/Laminate Stage.app" "$APP_PATH"
xattr -dr com.apple.quarantine "$APP_PATH" 2>/dev/null || true

if [ -d "$HOME/.local/bin" ] && [ -w "$HOME/.local/bin" ]; then
    ln -sf "$APP_PATH/Contents/MacOS/lam-stage" "$HOME/.local/bin/lam-stage"
    echo "Linked ~/.local/bin/lam-stage"
fi

echo "Installed Laminate Stage v${VERSION} -> ${APP_PATH}"
echo "Launch with: open -a \"Laminate Stage\""
INSTALL_EOF
    chmod +x "$OUT_DIR/install.sh"

    echo "==> Packaged release assets in $OUT_DIR:"
    ls -lh "$ZIP_PATH" "$OUT_DIR/update.json" "$OUT_DIR/install.sh"
fi

echo "==> Done: $APP_BUNDLE"
