#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
app=FluidHorizon
out="dist/$app.app"
res="$out/Contents/Resources"
mkdir -p "$out/Contents/MacOS" "$res/dashboard" .build/AppIcon.iconset
swift build -c release
cp "$(swift build -c release --show-bin-path)/$app" "$out/Contents/MacOS/$app"
swift scripts/generate_icon.swift .build/AppIcon.iconset
iconutil -c icns .build/AppIcon.iconset -o "$res/AppIcon.icns"
.venv/bin/python -m fluidhorizon.dashboard --geometry
cp -R locales "$res/"
cp work/dashboard/{meshes,scores,diagnostic}.json docs/replays/*.json "$res/dashboard/"
cp LICENSE docs/{NOTICE,SO101-LICENSE}.txt "$res/"
cat >"$out/Contents/Info.plist" <<'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
<key>CFBundleName</key><string>FluidHorizon</string>
<key>CFBundleDisplayName</key><string>FluidHorizon</string>
<key>CFBundleIdentifier</key><string>com.infinition.FluidHorizon</string>
<key>CFBundleExecutable</key><string>FluidHorizon</string>
<key>CFBundleIconFile</key><string>AppIcon</string>
<key>CFBundlePackageType</key><string>APPL</string>
<key>CFBundleShortVersionString</key><string>0.2.0</string>
<key>CFBundleVersion</key><string>2</string>
<key>CFBundleDevelopmentRegion</key><string>en</string>
<key>CFBundleLocalizations</key><array><string>fr</string><string>en</string></array>
<key>LSMinimumSystemVersion</key><string>14.0</string>
<key>NSHighResolutionCapable</key><true/>
<key>NSPrincipalClass</key><string>NSApplication</string>
<key>NSHumanReadableCopyright</key><string>Copyright (c) 2026 infinition</string>
</dict></plist>
PLIST
codesign --force --sign - --identifier com.infinition.FluidHorizon "$out"
codesign --verify --strict "$out"
ditto -c -k --keepParent "$out" dist/FluidHorizon.zip
for opt in "$@"; do
 case "$opt" in
 --install) ditto "$out" "/Applications/$app.app" ;;
 --dmg)
   stage=$(mktemp -d)
   ditto "$out" "$stage/$app.app"
   ln -s /Applications "$stage/Applications"
   hdiutil create -quiet -ov -format UDZO -volname "$app" -srcfolder "$stage" "dist/$app.dmg"
   rm -r "$stage"
   (cd dist && shasum -a 256 FluidHorizon.{dmg,zip} >checksums-sha256.txt) ;;
 *) exit 2 ;;
 esac
done
