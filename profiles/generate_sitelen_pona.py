#!/usr/bin/env python3
"""Render the sitelen pona reference chart and test page.

Build-time tooling only (python3 + Pillow + fontTools); shipped
tompouce code is pure Go stdlib and never runs this.

Font: nasin-nanpa 4.0.2 UCSUR (jan Itan), MIT licence.
  https://github.com/ETBCOR/nasin-nanpa
  release asset nasin-nanpa-4.0.2-UCSUR.otf
  sha256 f43918ef06c1db6205b0800083283c81800ba647d138acf3739021a582adea82
Download it next to this script (or pass its path) and run:
  python3 generate_sitelen_pona.py [font.otf]
Outputs (committed artefacts, see profiles/README.md):
  tok-qabp-words.tsv          word <TAB> U+XXXX, from font glyph names
  ../testdata/sitelen-pona-chart.png   glyph chart, cells 170px
  ../testdata/sitelen-pona-page.png    two spaced lines + unknown mark
Then: go run ./profiles/gen   (Learn()s the chart into tok-qabp.json)
"""
import sys
from PIL import Image, ImageDraw, ImageFont
from fontTools.ttLib import TTFont

FONT = sys.argv[1] if len(sys.argv) > 1 else "nasin-nanpa-4.0.2-UCSUR.otf"
CONTROL = {"startCart", "endCart", "combCartExt", "startLongPi",
           "combLongPiExt", "joinStack", "joinScale", "startLongGlyph",
           "endLongGlyph", "combLongGlyphExt", "startRevLongGlyph",
           "endRevLongGlyph", "middleDot", "colon"}

tt = TTFont(FONT)
words = []  # (word, codepoint) in UCSUR order, from glyph names
for cp, glyph in sorted(tt.getBestCmap().items()):
    if 0xF1900 <= cp <= 0xF19FF and glyph.endswith("Tok"):
        word = glyph[:-3]
        if word not in CONTROL:
            words.append((word, cp))
print(len(words), "word glyphs")

with open("tok-qabp-words.tsv", "w") as fh:
    for word, cp in words:
        fh.write(f"{word}\tU+{cp:04X}\n")

font = ImageFont.truetype(FONT, 100)
by_word = dict(words)

# Chart: 12 columns, 170px pitch — glyphs spaced wider than
# their internal component gaps, as clustering requires.
cols, pitch = 12, 170
rows = (len(words) + cols - 1) // cols
chart = Image.new("L", (cols * pitch + 40, rows * pitch + 40), 255)
d = ImageDraw.Draw(chart)
for i, (word, cp) in enumerate(words):
    x = 20 + (i % cols) * pitch
    y = 20 + (i // cols) * pitch
    d.text((x, y), chr(cp), font=font, fill=0)
chart.save("../testdata/sitelen-pona-chart.png")
print("chart", chart.size)

# Test page: two lines, glyph pitch 150, plus a hand-drawn X
# (unknown glyph) at the end of line two.
lines = [["toki", "pona", "li", "pona"],
         ["jan", "li", "sitelen", "e", "lipu"]]
page = Image.new("L", (6 * 150 + 40, 2 * 190 + 40), 255)
d = ImageDraw.Draw(page)
for li, line in enumerate(lines):
    for gi, word in enumerate(line):
        d.text((20 + gi * 150, 20 + li * 190), chr(by_word[word]),
               font=font, fill=0)
# Unknown: checkerboard in the next cell of line two (an X
# reads as ala and a solid block as pu; a checkerboard matches
# no glyph, distance > unknown threshold).
x, y = 20 + 5 * 150 + 15, 20 + 190 + 5
for i in range(4):
    for j in range(4):
        if (i + j) % 2 == 0:
            d.rectangle([x + i * 22, y + j * 22,
                         x + (i + 1) * 22, y + (j + 1) * 22], fill=0)
page.save("../testdata/sitelen-pona-page.png")
print("page", page.size)
