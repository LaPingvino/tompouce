#!/usr/bin/env python3
"""Render the traditional Mongolian (mn-Mong) reference profile
and test page.

Build-time tooling only (python3 + Pillow + HarfBuzz via ctypes);
shipped tompouce code is pure Go stdlib and never runs this.

Font: Noto Sans Mongolian, SIL Open Font License 1.1 (checked at
source, github.com/notofonts/mongolian, OFL.txt). The font itself
is not committed; the profile is 16x16 template bitmaps sliced
from shaped renderings. Pass the font path as argv[1] or place
NotoSansMongolian-Regular.ttf next to this script.

Why slicing: Mongolian letters join along a vertical stem and
change shape by position (initial/medial/final/isolate) and by
context (vowel harmony, ligatures like ba+vowel). A chart of
isolated letters does not contain the shapes words are made of.
So this generator shapes generic context frames (letter alone,
letter+vowel, vowel+letter, letter between vowels, consonant-
vowel-consonant syllables) with HarfBuzz, slices each glyph
cluster at its advance boundary, rotates the slice to vertical,
and stores it as a template labelled with its letter(s) and
position. No test words are in the frames.

Outputs (committed artefacts, see profiles/README.md):
  mn-mong.json                  bundled profile (version 1 format)
  ../testdata/mongolian-page.png  vertical columns test page
"""
import ctypes
import json
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT = sys.argv[1] if len(sys.argv) > 1 else "NotoSansMongolian-Regular.ttf"
SIZE = 80

# --- HarfBuzz shaping (cluster advances) ---
hb = ctypes.CDLL("libharfbuzz.so.0")


class GlyphInfo(ctypes.Structure):
    _fields_ = [("codepoint", ctypes.c_uint32), ("mask", ctypes.c_uint32),
                ("cluster", ctypes.c_uint32), ("var1", ctypes.c_uint32),
                ("var2", ctypes.c_uint32)]


class GlyphPos(ctypes.Structure):
    _fields_ = [("x_advance", ctypes.c_int32), ("y_advance", ctypes.c_int32),
                ("x_offset", ctypes.c_int32), ("y_offset", ctypes.c_int32),
                ("var", ctypes.c_uint32)]


hb.hb_blob_create_from_file.restype = ctypes.c_void_p
hb.hb_face_create.restype = ctypes.c_void_p
hb.hb_font_create.restype = ctypes.c_void_p
hb.hb_buffer_create.restype = ctypes.c_void_p
hb.hb_buffer_get_glyph_infos.restype = ctypes.POINTER(GlyphInfo)
hb.hb_buffer_get_glyph_positions.restype = ctypes.POINTER(GlyphPos)
_blob = hb.hb_blob_create_from_file(FONT.encode())
_face = hb.hb_face_create(_blob, 0)
_hbfont = hb.hb_font_create(_face)
hb.hb_font_set_scale(_hbfont, SIZE * 64, SIZE * 64)


def shape(text):
    """[(glyph_id, cluster_byte_offset, x_advance_px)]"""
    buf = hb.hb_buffer_create()
    b = text.encode("utf-8")
    hb.hb_buffer_add_utf8(buf, b, len(b), 0, -1)
    hb.hb_buffer_guess_segment_properties(buf)
    hb.hb_shape(_hbfont, buf, None, 0)
    n = ctypes.c_uint(0)
    infos = hb.hb_buffer_get_glyph_infos(buf, ctypes.byref(n))
    m = ctypes.c_uint(0)
    pos = hb.hb_buffer_get_glyph_positions(buf, ctypes.byref(m))
    out = [(infos[i].codepoint, infos[i].cluster, pos[i].x_advance / 64)
           for i in range(n.value)]
    hb.hb_buffer_destroy(buf)
    return out


pilfont = ImageFont.truetype(FONT, SIZE)
# Basic Hudum letters U+1820..U+1838 (vowels + basic consonants).
# Galig/foreign letters U+1839.. are not covered yet.
LETTERS = [chr(c) for c in range(0x1820, 0x1839)]
VOWELS = "ᠠᠡᠢᠣᠤᠥᠦᠧ"


def render_h(text):
    im = Image.new("L", (1200, 220), 255)
    d = ImageDraw.Draw(im)
    d.text((20, 20), text, font=pilfont, fill=0)
    return im


def bitmap(im):
    """16x16 box-average bitmap, rows of '0'/'1'. The Go reader
    normalises column slices the same way (normaliseBox)."""
    small = np.array(im.resize((16, 16), Image.BOX)) < 160
    return ["".join("1" if small[y, x] else "0" for x in range(16))
            for y in range(16)]


def slices(text):
    """Shape text, slice each glyph cluster at its advance
    boundary, rotate to vertical. Yields (label, glyph_id,
    position, image, aspect)."""
    glyphs = shape(text)
    im = render_h(text)
    a = np.array(im) < 128
    ys, _ = np.where(a)
    y0, y1 = ys.min(), ys.max() + 1
    b = text.encode("utf-8")
    x = 20.0
    for idx, (gid, cluster, adv) in enumerate(glyphs):
        ci = len(b[:cluster].decode("utf-8"))
        nxt = len(text)
        for g2 in glyphs:
            if g2[1] > cluster:
                nxt = len(b[:g2[1]].decode("utf-8"))
                break
        label = text[ci:nxt]
        seg = im.crop((int(round(x)), y0, int(round(x + adv)), y1))
        seg = seg.rotate(-90, expand=True)  # left -> top
        aa = np.array(seg) < 128
        if aa.any():
            yy, xx = np.where(aa)
            seg = seg.crop((xx.min(), yy.min(), xx.max() + 1, yy.max() + 1))
        if len(glyphs) == 1:
            pos = "iso"
        elif idx == 0:
            pos = "init"
        elif idx == len(glyphs) - 1:
            pos = "fin"
        else:
            pos = "med"
        yield label, gid, pos, seg, seg.size[0] / seg.size[1]
        x += adv


contexts = []
for ch in LETTERS:
    for frame in ["{}", "{}ᠠ", "{}ᠡ", "{}ᠢ", "{}ᠣ",
                  "ᠠ{}", "ᠡ{}", "ᠢ{}", "ᠣ{}",
                  "ᠠ{}ᠠ", "ᠡ{}ᠡ", "ᠢ{}ᠢ", "ᠣ{}ᠣ",
                  "ᠠ{}ᠢ", "ᠢ{}ᠠ"]:
        contexts.append(frame.format(ch))
    for v in VOWELS:
        contexts.append(ch + v)
        contexts.append(v + ch)
        for c2 in "ᠨᠮᠯᠷᠰᠲᠶᠩᠭᠬᠪᠳᠴᠵᠱᠫᠸ":
            contexts.append(ch + v + c2)
        for c1 in "ᠨᠮᠯᠷᠰᠩᠭᠬᠪᠳᠴᠵᠱᠫᠸᠶᠲ":
            contexts.append(c1 + v + ch)

for v in VOWELS:
    for seq in ["ᠩᠭ", "ᠩᠬ", "ᠭᠩ", "ᠬᠩ", "ᠩᠭᠩ", "ᠷᠭ", "ᠯᠭ"]:
        contexts.append(v + seq + v)
        contexts.append(seq + v)
        contexts.append(v + seq)

templates = []
seen = set()
for ctx in contexts:
    for label, gid, pos, seg, aspect in slices(ctx):
        key = (gid, label, pos)
        if key in seen:
            continue
        seen.add(key)
        templates.append({
            "rune": label[0],
            "aspect": aspect,
            "system": "mn-Mong",
            "gloss": label,
            "position": pos,
            "bitmap": bitmap(seg),
        })
print(len(templates), "templates")

profile = {
    "version": 1,
    "language": "mn-Mong",
    "script": "Mongolian",
    "direction": 3,  # DirectionVertical (see page.go)
    "columnSlice": True,
    "charset": "".join(LETTERS),
    "warnings": [
        "bundled profile: templates sliced from Noto Sans Mongolian "
        "shaped renderings (OFL-1.1); same-font print, basic Hudum "
        "letters only, no galig/foreign letters, handwriting unproven",
    ],
    "templates": templates,
}
with open("mn-mong.json", "w", encoding="utf-8") as fh:
    json.dump(profile, fh, ensure_ascii=False)
    fh.write("\n")
print("mn-mong.json written")

# Test page: vertical columns left-to-right, words top-to-bottom
# with gaps. Column 1: ᠮᠣᠩᠭᠣᠯ ᠪᠢᠴᠢᠭ (Mongol bichig).
# Column 2: ᠰᠠᠶᠢᠨ ᠪᠠᠶᠢᠨᠠ ᠤᠤ (sain bayina uu, hello).
# Column 3: ᠨᠠᠷᠠ ᠰᠠᠷᠠ (nara sara, sun moon) + unknown checkerboard.
columns = [["ᠮᠣᠩᠭᠣᠯ", "ᠪᠢᠴᠢᠭ"],
           ["ᠰᠠᠶᠢᠨ", "ᠪᠠᠶᠢᠨᠠ", "ᠤᠤ"],
           ["ᠨᠠᠷᠠ", "ᠰᠠᠷᠠ"]]


def render_word_v(word):
    im = render_h(word)
    a = np.array(im) < 128
    ys, xs = np.where(a)
    crop = im.crop((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))
    return crop.rotate(-90, expand=True)


col_w, gap_x, gap_y, margin = 110, 70, 60, 40
rendered = [[render_word_v(w) for w in col] for col in columns]
height = max(sum(w.size[1] for w in col) + gap_y * (len(col) - 1)
             for col in rendered) + 2 * margin + 160
page = Image.new("L", (margin * 2 + len(columns) * col_w +
                       (len(columns) - 1) * gap_x, height), 255)
for ci, col in enumerate(rendered):
    x = margin + ci * (col_w + gap_x)
    y = margin
    for w in col:
        page.paste(w, (x + (col_w - w.size[0]) // 2, y))
        y += w.size[1] + gap_y
    if ci == len(columns) - 1:
        # Unknown mark below the last column: an X, which
        # matches no Mongolian template (distance > 0.6).
        ux, uy = x + 15, y + 10
        d = ImageDraw.Draw(page)
        d.line([ux, uy, ux + 80, uy + 80], fill=0, width=8)
        d.line([ux + 80, uy, ux, uy + 80], fill=0, width=8)
page.save("../testdata/mongolian-page.png")
print("page", page.size)
