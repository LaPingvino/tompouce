# Bundled reference profiles

## tok-qabp.json — sitelen pona

Reference-sheet profile for sitelen pona (tag `tok-Qabp`, our
provisional ISO 15924 private-use code; aliases `tok-Qaap`,
`tok-Qpon`, `tok-Spon`, `tok-x-sitelen-pona`, `tok-notLatn`),
embedded by `SitelenPonaPack()` in `sitelen.go`.

- **Glyphs:** 148 word glyphs at UCSUR private-use codepoints
  U+F1900.. (word list in `tok-qabp-words.tsv`, mapping taken
  from the font's glyph names), each glossed to its Toki Pona
  word; reads return Latin transcription by default, UCSUR
  PUA under `OutputScript`, both as structured evidence.
- **Font:** nasin-nanpa 4.0.2 UCSUR by jan Itan, **MIT licence**
  (checked at source, github.com/ETBCOR/nasin-nanpa, LICENSE
  "Copyright (c) 2022 jan Itan"). Release asset
  `nasin-nanpa-4.0.2-UCSUR.otf`, sha256
  `f43918ef06c1db6205b0800083283c81800ba647d138acf3739021a582adea82`.
  The font itself is not committed; the profile is 16×16
  template bitmaps learned from a rendered chart.
- **Words:** the pu core dictionary is public domain (Sonja
  Lang, *Toki Pona: The Language of Good*). The profile covers
  the 148 words the font has glyphs for (pu + common ku);
  dictionary weights are uniform — sona Linku usage weights
  (CC BY-SA 4.0) are deliberately not bundled, callers can
  layer them.
- **Regeneration** (build-time tooling only, python3 + Pillow
  + fontTools; shipped code is pure Go stdlib):

  ```
  # download the font asset above into profiles/
  cd profiles && python3 generate_sitelen_pona.py
  cd .. && go run ./profiles/gen
  ```

  The script renders `testdata/sitelen-pona-chart.png` (glyph
  chart, 170px cells) and `testdata/sitelen-pona-page.png`
  (test page); `profiles/gen` Learn()s the chart into
  `tok-qabp.json` with clustering (63 of 148 glyphs are
  detached multi-stroke components) and the gloss map.

Limits: same-font spaced print; cartouches, long pi,
stacked/scaled compounds and glyph variants not handled;
handwriting unproven; tightly-set text can cluster glyphs
together.

## The sitelen family

Provisional private-use codes (Qaaa–Qabx, CLDR-excluded/safe
Qaaq–Qabx), none ISO-assigned:

| tag | system | support |
|---|---|---|
| `tok-Qabp` | sitelen pona | bundled profile + dictionary |
| `tok-Qabs` | sitelen sitelen (Jonathan Gabel) | fallback entry + reference-sheet recipe, no profile yet |
| `tok-Qabn` | sitelen nimi (sitelen pona pi jan Mimoku, Joop's system) | fallback entry + reference-sheet recipe, no profile yet |
| `tok-notLatn` | any sitelen | union recogniser over all three (`SitelenUnionPack`); split is a suggestion, explicit tags restrict |

## mn-mong.json — traditional Mongolian

Column-slice reference profile for traditional Mongolian
(tag `mn-Mong`), embedded by `MongolianPack()` in
`mongolian.go`. Tesseract has no Mongolian model and no
Mongolian script model; this is the reference-sheet route
with the sheet generated.

- **Coverage:** basic Hudum letters U+1820–U+1838, 174
  templates: positional variants (initial/medial/final/
  isolate) and contextual shapes including ba+vowel
  ligatures (one slice, two letters). Not covered:
  galig/foreign letters U+1839–U+1842, FVS/MVS variant
  selectors, suffixes after narrow space, Todo/Sibe/Manchu.
- **Font:** Noto Sans Mongolian Regular, **SIL Open Font
  License 1.1** (checked at source,
  github.com/notofonts/mongolian, OFL.txt). Generated with
  the system font version 2.001,
  `NotoSansMongolian-Regular.ttf` sha256
  `601afb9f08fbbc39f0cf72cb7e11079ada6fa3feed1fadca8e6e5095e7957687`.
  The font itself is not committed; the profile is 16×16
  template bitmaps sliced from shaped renderings.
- **Why slicing:** Mongolian Unicode is logical order with
  positional forms chosen by shaping; letters join along a
  vertical stem, so an isolated-letter chart does not
  contain the shapes words are made of. The generator
  shapes generic context frames (letter alone, letter+vowel,
  vowel+letter, letter between vowels, consonant-vowel-
  consonant syllables, ang/ga/qa sequences) with HarfBuzz,
  slices each glyph cluster at its advance boundary, and
  rotates slices to vertical. No test words are in the
  frames. The reader slices word columns by dynamic
  programming over template distances (`columnslice.go`).
- **Ambiguity:** o/u, ö/ü, medial a/e, final a/e/n, q/γ and
  final ya/i share glyphs per position; exact codepoint
  recovery is impossible from glyphs alone. Vowel harmony
  and context resolve what they mechanically can, canonical
  letters elsewhere, alternatives on each char, named in
  `Page.Warnings`.
- **Regeneration** (build-time tooling only, python3 +
  Pillow + HarfBuzz via ctypes; shipped code is pure Go
  stdlib):

  ```
  cd profiles && python3 generate_mongolian.py /path/to/NotoSansMongolian-Regular.ttf
  ```

  Also renders `testdata/mongolian-page.png`: columns
  ᠮᠣᠩᠭᠣᠯ ᠪᠢᠴᠢᠭ / ᠰᠠᠶᠢᠨ ᠪᠠᠶᠢᠨᠠ ᠤᠤ / ᠨᠠᠷᠠ ᠰᠠᠷᠠ plus an
  unknown X mark. Read back exact except ᠤᠤ as ᠣᠣ (o/u
  glyph sharing, above).

Limits: same-font print proven; other fonts best effort;
handwriting unproven; shaping variants beyond the frames
(FVS/MVS) not handled.
