#!/bin/sh
# Fetches the book's fonts at pinned versions, checks them by SHA-256 and
# unpacks them into math/fonts/ (not tracked by git). All are under the SIL
# Open Font License 1.1; the licences are unpacked with the fonts.
#
#   Source Sans 3 (text), Source Serif 4 (headings), Source Code Pro (code):
#     the families of the HTML documentation, from Adobe's releases.
#   Noto Sans Math (mathematics): version 3.000, which has the OpenType MATH
#     table that unicode-math needs (some distributions ship 2.x without it).
#
# Usage: sh math/fetch_fonts.sh   (from anywhere; needs curl, unzip, sha256sum)

set -eu

here=$(cd "$(dirname "$0")" && pwd)
dest="$here/fonts"
work="$dest/.download"
mkdir -p "$work"

fetch() {
    # fetch URL FILE SHA256
    if [ -f "$work/$2" ] && echo "$3  $work/$2" | sha256sum -c --status; then
        return
    fi
    echo "fetching $2"
    curl -sSfL -o "$work/$2" "$1"
    if ! echo "$3  $work/$2" | sha256sum -c --status; then
        echo "SHA-256 mismatch for $2" >&2
        rm -f "$work/$2"
        exit 1
    fi
}

fetch https://github.com/adobe-fonts/source-sans/releases/download/3.052R/OTF-source-sans-3.052R.zip \
    source-sans.zip a4ebbdea20b08ccbd7bf3665a9462454eefdd01d9a6307129d3b3d4672981074
fetch https://raw.githubusercontent.com/adobe-fonts/source-sans/3.052R/LICENSE.md \
    SourceSans3-LICENSE.md 89ad2c4f66dd29127527493e729c31e731f111cf10faf5774c3db9275ed0c22c
fetch https://github.com/adobe-fonts/source-serif/releases/download/4.005R/source-serif-4.005_Desktop.zip \
    source-serif.zip 549fdb8f9a682bd06944298621404969f6de77c2e422ff3b8244a1dcd6a0c425
fetch "https://github.com/adobe-fonts/source-code-pro/releases/download/2.042R-u%2F1.062R-i%2F1.026R-vf/OTF-source-code-pro-2.042R-u_1.062R-i.zip" \
    source-code-pro.zip 754a2e3ebb945ae905d720ac5896b3b34acc9546dd6551ef9536869788629dae
fetch https://raw.githubusercontent.com/adobe-fonts/source-code-pro/2.042R-u/1.062R-i/1.026R-vf/LICENSE.md \
    SourceCodePro-LICENSE.md 7c940e28a5388e9bba866cf0e408edda45fe0899ba98665b8f6ab31dc5e4b8ff
fetch https://github.com/notofonts/math/releases/download/NotoSansMath-v3.000/NotoSansMath-v3.000.zip \
    noto-sans-math.zip ac351837b41f8a897f020b97fb0f075ad574c1e9669fb5839ada1f92fd748356

unzip -joq "$work/source-sans.zip" 'OTF/SourceSans3-*.otf' -d "$dest"
unzip -joq "$work/source-serif.zip" 'source-serif-4.005_Desktop/OTF/SourceSerif4-*.otf' -d "$dest"
unzip -joq "$work/source-serif.zip" 'source-serif-4.005_Desktop/LICENSE.md' -d "$work"
mv "$work/LICENSE.md" "$dest/SourceSerif4-LICENSE.md"
unzip -joq "$work/source-code-pro.zip" 'OTF/SourceCodePro-*.otf' -d "$dest"
unzip -joq "$work/noto-sans-math.zip" 'NotoSansMath/unhinted/otf/NotoSansMath-Regular.otf' -d "$dest"
unzip -joq "$work/noto-sans-math.zip" 'OFL.txt' -d "$work"
mv "$work/OFL.txt" "$dest/NotoSansMath-OFL.txt"
cp "$work/SourceSans3-LICENSE.md" "$work/SourceCodePro-LICENSE.md" "$dest/"

echo "fonts in $dest"
