#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
bundle=GeoVIRA.app
stage=$(mktemp -d /private/tmp/geovira-build.XXXXXX)
mkdir -p "$stage/GeoVIRA.iconset" "$bundle/Contents/MacOS" "$bundle/Contents/Resources"
clang -fobjc-arc -framework Cocoa macOS/Icon.m -o "$stage/icon"
"$stage/icon" "$stage/GeoVIRA.iconset"
iconutil -c icns "$stage/GeoVIRA.iconset" -o "$bundle/Contents/Resources/GeoVIRA.icns"
clang -O2 -fobjc-arc -framework Cocoa -mmacosx-version-min=13.0 macOS/GeoVIRA.m -o "$bundle/Contents/MacOS/GeoVIRA"
cp macOS/Info.plist "$bundle/Contents/Info.plist"
plutil -lint "$bundle/Contents/Info.plist"
codesign --force --sign - "$bundle"
codesign --verify --strict --verbose "$bundle"
