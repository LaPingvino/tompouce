# tompouce

A pure-Go trace of Tesseract's LSTM OCR engine, meant to replace the
WebAssembly Tesseract that Lexington's `ocrwasm` package ships today —
and then to go past it, to the alternatives, per-character
probabilities and grammar-aware decoding that Tesseract computes
internally but never surfaces through hOCR.

The name is the Dutch pastry sibling of milfolhas, the music-OCR
project; both are OCR readers written in Go so they run everywhere
their host programs run.

## Origin

Accolade reads scanned screenplays through Lexington's `ocrwasm`:
Tesseract's C++ (LSTM engine only) compiled to WebAssembly with
Emscripten by robertknight's tesseract-wasm, forked by Danlock, and
run inside Go by gogosseract on wazero, with the English
`tessdata_fast` model embedded. That works, but it is English-only as
shipped, absent from the web build (a WASM program inside a WASM
program), opaque at exactly the point where screenplay grammar could
help decoding, and built on an upstream that declares itself
unmaintained and broken by wazero 1.8.

tompouce traces the original in Go instead: same traineddata models,
same hOCR out, no WASM blob, no install. The minimum already buys
multilingual hOCR everywhere the host ships (desktop, web, Plan 9);
the upside is a decoder that can take a grammar bias.

## Current state: nonsense baseline, measured

This first slice is the border, a deliberately nonsensical engine,
and the measurement harness — no tracing yet. The engine finds the
ink bounding box and puts one word, `tompouce`, confidence 0, over
it. It reads nothing and claims nothing: no alternatives, no
characters, no orientation, no charset. It exists so the API and the
progress ratchet are real before the hard part starts.

Measured on the fixture page (`testdata/page.png`, a screenplay
page) against the ocrwasm oracle's own transcript
(`testdata/oracle.txt` — oracle output, not ground truth):

| engine | word P | word R | word F1 | CER | hOCR structure |
|---|---|---|---|---|---|
| oracle (ocrwasm, Tesseract 5.3.0) vs itself | 1.000 | 1.000 | 1.000 (51/51) | 0.000 | valid, 12 lines |
| tompouce nonsense baseline | 0.000 | 0.000 | 0.000 (0/51) | 0.981 | valid, 1 line |

`TestRatchet` logs these numbers on every `go test -v` run and
asserts structure passes and the score stays at or above the recorded
floor. The floor may only rise: each tracing slice raises it to its
new measured value in the same change.

## API

Built for optimal InQuire functioning first, engine growing around
it: tompouce supplies evidence and uncertainty, InQuire guesses
document structure. [docs/inquire.md](docs/inquire.md) is the
consumer contract — why the hOCR border loses confidence, grouping
and style evidence (InQuire's `HOCRLines` drops `x_wconf` and
`ocr_carea` grouping; OCR lines carry none of the bold/italic/ink/
rise evidence text-layer lines do), the field-by-field mapping to
pdfread `Line`/`Run`/`Span` and model Blocks, units, and the
recommended future `StructuredOCR` interface on the InQuire side.

Two surfaces, one engine. The structured `Page` is the real result;
hOCR and text are renderings of it, so the surfaces cannot drift.

**Border (ocrwasm-compatible, swap-in):**

- `type OCR struct { Language string; TrainingData []byte }`,
  `New() *OCR`
- `HOCR(ctx, img)`, `HOCRAt(ctx, img, dpi)`, `Text(ctx, img)`,
  `Close(ctx)` — same signatures as `ocrwasm.OCR`, satisfying
  InQuire pdfread's `OCR` and `ResolutionOCR` shapes.
- `TrainingData` is parsed for real (container, charset, recoder,
  network spec; nil will mean a built-in English model later) and
  hashed into `Info`; the weights are not run yet.
  `InspectModel(data)` returns the summary.

**Native (past the border):**

- `Read(ctx, img, *Options) (*Page, error)`. `Page{Bounds, DPI,
  Language, Skew/SkewKnown, Quality, Regions, Graphics}`;
  `Region{Kind (text/caption/header/footer/table/figure/music/formula), Box,
  Lines, Cells, Lang, Order}` is the primary shape, `Page.Lines()`
  flattens in reading order; `Cell{Box, Row, Column, Lines}` for
  tables; `Graphic{Kind (picture/rule/table-grid/staff), Box}`,
  `Page.Warnings` (best-effort caveats as text).
  `Line{Box, Baseline (pixels from page top), Size, Skew/SkewKnown,
  Lang, Direction, CellWidth (monospace grid), Words}`;
  `Word{Text, Box, Confidence 0..1, Alternatives, Chars, Style
  (bold/italic/small-caps + confidence), Rise, Ink, Lang,
  NoSpaceAfter}`; `Char{...}`, `Alternative{Text, Score,
  Confidence}`. Every field documents units and zero meaning;
  zero always means unknown / not computed. Nil `Alternatives`
  means not computed; empty non-nil means computed, none found.
- `Page.HOCR()` / `Page.Text()` renderers (hOCR emits
  `ocr_carea`/`ocr_par` grouping and caption/header line classes),
  and unit helpers `Page.Inches/Points/RectInches` (pixel boxes +
  DPI → pdfread's inches/points; unknown DPI converts to 0).
- `Options`: `DPI`, `Region` (re-read one rectangle, results in
  full-image coordinates), `Languages` (BCP 47; mixed-language
  pages designed for, not built), `Alternatives` (top-n / beam
  width), `Charset`, `Blacklist`, `Segment` (typed segmentation
  modes), `Bias` (grammar hook: log-space bonus per candidate
  rune) composing with `Lexicon` (document vocabulary) during
  future beam decoding, `Progress` (preprocess/layout/recognise),
  `Variables` (Tesseract passthrough for tracing parity; unknown
  keys error — the baseline knows none).
- `ModelCode(tag)` — BCP 47 → traineddata code (`pt-BR`→`por`,
  `zh-Hans`→`chi_sim`, `he`→`heb`, `eo`→`epo`, …), honest not-ok
  for languages with no model (Tetum, Toki Pona), never a silent
  English fallback. Tesseract codes pass through.
- `Info()` — name, version, language, model sha256, model version,
  charset (from the profile, else the parsed model; nil while
  unknown, never faked). Cache keys should include it.
- `Layout(ctx, img, opts)` — lines with boxes, no text claimed.
- `Detect(ctx, img)` — orientation/script/language before reading;
  `DetectOrientation` is its subset. Honest zero from the baseline.
- Concurrency: one `OCR` is safe for concurrent calls (mutex
  serialises), `Close` idempotent, read-after-close reopens —
  ocrwasm's contract.
- Sentinel errors: `ErrNoImage`, `ErrInvalidOptions`,
  `ErrUnknownVariable`.

**Language-agnostic best-effort.** `Language` `""` or `"auto"`
(canonical: `"auto"`) means detect script/language, choose the
closest model, read. Unknown language or script is never an error
by itself — errors are for no/empty image, an explicitly supplied
bad model, invalid options. `Page.Language` reports what was
actually used or detected (`""` = unknown), regions/lines/words
carry their own `Lang`, and a page may contain regions read with
different models. When no language model fits, the fallback
table (`LanguageFallback`/`Fallbacks`, `ResolveModel` ladder:
own model → fallback entry → detected script) says which script
to rely on and which models to try in order, with the reason:
Tetum → `script/Latin`, then `ind`, `por`; Toki Pona →
`script/Latin` plus its 14-letter charset, which does more than
any model; Ido → `epo`; romanisations (`hi-Latn`, `zh-Latn`
pinyin via `script/Vietnamese` for tone marks, …); Inuktitut →
`script/Canadian_Aboriginal`; traditional Mongolian → honest
not-ok, no script model exists. Script codes are tessdata_fast's
full verified list (Korean is `script/Hangul`). Beyond the
table, heuristics derive a plan from a tag's script subtag
(`xx-Cyrl` → `script/Cyrillic` plus close neighbours), and
manual configuration overrides both: `OCR.Fallbacks` per reader,
`Options.Fallbacks` per read, for a house orthography or a
local language. Precedence: own model → manual → table →
heuristic → detected script. Uncertainty surfaces as text
in `Page.Warnings` — undetected language, script fallback, music
located but not read — never silent, never colour-only. The
baseline warns that it is the nonsense baseline and, under auto,
that it detected nothing. Intended flow: `Detect` → choose
model(s) → read regions.

**Mixed text/music.** Hymnals, songbooks and lead sheets mix
notation with words. `RegionMusic` (and `RegionFormula`) regions
are evidence and geometry, not notation reading: tompouce
classifies and locates, milfolhas reads. `Crop(img, region.Box)`
hands a region's pixels over with full-page coordinates intact;
`GraphicStaff` marks staff systems; chord-over-lyrics interleaves
as music/text regions in reading `Order` (chord parsing is
designed-for, not built). A future engine warns "music region
located, not read by tompouce" instead of silently dropping it;
the baseline classifies nothing and fakes no music detection.

**Reference sheets: teach it a script.** The bottom rung of the
ladder, for scripts with no language model and no script model —
traditional Mongolian (`mn-Mong`), Coptic, a local or house
script. The user provides sheets; tompouce learns glyph templates
from them and identifies glyphs on the fly:

- `Reference{Kind: ReferenceChart, Image, Charset}` — an alphabet
  sheet, glyphs in reading order, `Charset` naming them in the
  same order. Or `Reference{Kind: ReferenceSample, Image, Text}`
  — a page/line with its known transcription.
- `Learn(ctx, refs) (*Profile, error)` segments glyphs
  (connected components, direction-aware: `DirectionVertical` is
  Mongolian top-to-bottom, columns left-to-right) and zips them
  with the named runes. A count mismatch is an error with both
  counts, never a silent misalignment. `Profile` reports
  `Charset`, per-rune `TemplateCount`, `Missing()` and
  `Coverage()`, and saves/loads as versioned JSON
  (`Save`/`LoadProfile`) — teach a script once, share the profile.
- `OCR.Profile` or `Options.Profile` makes `Read` use template
  matching instead of the nonsense baseline: chars with boxes,
  confidence from template distance, nearest alternatives, words
  and lines grouped by gaps. A glyph too far from every template
  reads as `□` with low confidence and alternatives — located
  and flagged, never dropped, never silently guessed.
  `Page.Warnings` names the route and the coverage
  (matched/total, unknown count). Fallback plans with no reader
  (mn-Mong, heuristic Mongolian/Coptic) point here.

Honest limits: few-shot template matching, not a trained model.
Separated print glyphs only — connected/cursive scripts segment
poorly by connected components (Mongolian letters join along the
stem; column slicing is designed-for, not built). A reference in
the same font at a similar size works best. Better than nothing,
labelled as exactly that.

Stubbed vs real: the surface, validation, ink-box layout, hOCR
rendering, language-code resolution, reference-sheet template
matching, traineddata parsing and scoring are real. Trained-model recognition,
style/ink/rise evidence, orientation/script detection, quality,
graphics and multi-language reading are not computed yet and say
so in their zero values.

## Scoring tool

```
go run ./cmd/tompouce testdata/page.png            # hOCR out
go run ./cmd/tompouce -text testdata/page.png      # plain text
go run ./cmd/tompouce -score testdata/oracle.txt result.hocr
go run ./cmd/tompouce -inspect testdata/eng.traineddata
```

The scorer (`internal/score`) reports word precision/recall/F1
(multiset), character error rate, and hOCR structural validity
(page bbox, boxes inside page, `x_wconf` present).

## Swap-out plan

Each step replaces nonsense with traced behaviour and raises the
ratchet floor in the same change:

1. **Traineddata parsing** — done. The eng tessdata_fast model
   (4,113,088 bytes, version `4.00.00alpha:eng:synth20170629`)
   holds seven components: `lstm` 401,636 bytes, the three LSTM
   dawgs (system dawg 3,694,794 — most of the file, not the
   network), `lstm-unicharset` 6,360, `lstm-recoder` 1,012 and
   `version` 30. The unicharset has 112 entries (NULL, Joined,
   |Broken|0|1 plus 109 producible runes; no space entry — Joined
   carries that role). The recoder maps all 112 ids to single
   codes 0, 110, 110, 1..109, so the network has 111 outputs with
   CTC blank 110; the spec's own `O1c1` class number is ignored
   upstream, the recoder is the truth. Network spec verbatim:
   `[1,36,0,1Ct3,3,16Mp3,3Lfys48Lfx96Lrx96Lfx192O1c1]` — 36px-high
   variable-width greyscale in, tanh conv 3×3×16, maxpool 3×3,
   y-summarizing LSTM 48, forward/reverse/forward LSTMs
   96/96/192, CTC output. Training flags 65: int8-quantized
   weights plus recoding. `InspectModel` / `-inspect` report all
   of it; `Info.Charset` is real. The parser also reads the fas
   and legacy osd system models unchanged.
2. **Feature extraction** — next: image to the LSTM's input
   features (36px-high line strips), checked against the
   oracle's behaviour on fixtures.
3. **LSTM inference** — the network forward pass in pure Go.
4. **CTC / beam decoding** — greedy first for hOCR parity, then
   beam search with `Alternatives`, `Bias` and `Lexicon` live.

Layout (line finding) grows alongside: the baseline's single
ink-box line becomes real segmentation before recognition needs it.

## Provenance

- `testdata/page.png` — copied unchanged from Lexington's
  `ocrwasm/testdata/page.png`; see `testdata/README.md` for hashes.
- `testdata/oracle.hocr`, `testdata/oracle.txt` — ocrwasm oracle
  output on that page, generated 2026-12-28; oracle output, not
  ground truth.
- `testdata/eng.traineddata` — the English tessdata_fast model
  (Apache-2.0), copied unchanged from Lexington's `ocrwasm`
  package, which embeds it; identical bytes to the system
  tessdata copy. See `testdata/README.md` for the hash. It is a
  test fixture, not embedded in the package (yet).
- Traineddata format knowledge comes from the public Tesseract
  sources: `src/ccutil/tessdatamanager.h/.cpp` (container and
  component enum), `src/lstm/lstmrecognizer.cpp` (recognizer
  serialization order), `src/ccutil/unicharcompress.h` (recoder),
  and the VGSL spec documentation (network spec syntax).
- Everything else is original code written for this project,
  informed by the public Tesseract / tesseract-wasm / gogosseract
  sources named above. No code was copied from them.

## Licence

Licence TBD by the project owner. Note for that decision: Tesseract
and the tessdata models are Apache-2.0. This repository is local and
unpublished for now.
