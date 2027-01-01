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

## Current state: real engine reads pages

With a supplied LSTM traineddata model, `Read` runs the real
engine — layout, feature extraction, forward pass, CTC
decoding — on a full page: ink-projection line finding, columns
split at wide gaps (scene numbers and dual dialogue become
their own segments), each segment recognised in page
coordinates, lines grouped into regions at paragraph gaps. A
line-shaped area (or `Options.Region` crop) reads as one line.
Decoding is CTC prefix beam search with the model's own
system-DAWG dictionary by default (auto-dictionary, since
0.10.0: extracted once per reader and cached by model hash,
named in `Page.Warnings`; measured on a dirty real scan it
was the single biggest quality win, dictionary hit rate
0.800 greedy → 0.837, at roughly twice the greedy page time
on this VM — `Options.NoAutoDictionary` / `OCR.NoAutoDictionary`
opts out to greedy, a supplied `Dictionary` overrides auto,
an explicitly empty `Options.Dictionary` disables dictionary
decoding for that read, and a model with no system DAWG
reads greedy gracefully). Alternatives are nil unless asked;
asking for `Alternatives`, a `BeamWidth` above 1, or any
scoring hook (`Bias`, `Dictionary`/`Lexicon`, `Charset`,
`Blacklist`) composes in the same beam, hooks in log space — image evidence + `Bias(prefix, next)`
per rune + dictionary bonus at word completion — and
`Word.Alternatives` carries the top-n readings per word with
beam score mass. Hooks are never silently ignored by the
model engine; `Page.Warnings` names the decoder and hooks
applied. Words carry char boxes and softmax confidences.
No model still gets the
deliberately nonsensical baseline: ink bounding box, one word
`tompouce`, confidence 0, and a warning saying so. Nothing is
faked in either path. Layout limits, stated in `Warnings` on
every page read: the ink threshold adapts locally (faint
print, grey paper, blur, scanner specks, mixed-contrast
regions read — measured below), skew is measured and
corrected (global shear, local strip warp when the page
disagrees with itself; `Page.Skew`/`Line.Skew` report what
was adjusted, boxes stay in original coordinates,
`NoDeskew` opts out), structure analysis classifies blocks/columns/roles/table
cells/figure/staff/spot ink as evidence (formula regions
undetected), and Read's text order stays
bands-top-to-bottom/segments-left-to-right (dual dialogue as
line pairs, matching the oracle; column-major order is
Structure evidence for the consumer to regroup by). Give a tight crop a couple
of pixels of paper margin: glyphs flush to the border cost a
word on the fixture.

Line-level measurement (2026-12-28): the oracle's 12 line
boxes on the fixture page, padded as a layout crop pads
(4px sides, 8px top/bottom), read by eng + greedy:
**10 of 12 lines exact**, CER 0.076 overall — all 19 edits in
the two dual-dialogue lines, where one oracle box spans two
columns (`ANNA BRAM` reads with garble between the columns
until layout splits them). The ten single-column lines are
exact, `(30s)` and `(40s)` included. `TestOracleLinesGreedy`
logs every line. With layout splitting the columns, the full
page read matches all 51 oracle words; the only differences
from the oracle transcript are the three scene numbers the
oracle dropped (right-hand 1, both 2s — tompouce reads 54
words in 17 segment lines against the oracle's 51 in 12).

Measured on the fixture page (`testdata/page.png`, a screenplay
page) against the ocrwasm oracle's own transcript
(`testdata/oracle.txt` — oracle output, not ground truth):

| engine | word P | word R | word F1 | CER | hOCR structure |
|---|---|---|---|---|---|
| oracle (ocrwasm, Tesseract 5.3.0) vs itself | 1.000 | 1.000 | 1.000 (51/51) | 0.000 | valid, 12 lines |
| tompouce layout + eng + greedy (opt-out) | 0.944 | 1.000 | 0.971 (51/51) | 0.023 | valid, 17 lines |
| tompouce layout + eng + auto-dictionary (default) | 0.944 | 1.000 | 0.971 (51/51) | 0.023 | valid, 17 lines |
| tompouce layout + eng + beam (`Alternatives: 3`) | 0.944 | 1.000 | 0.971 (51/51) | 0.023 | valid, 17 lines |
| tompouce nonsense baseline (no model) | 0.000 | 0.000 | 0.000 (0/51) | 0.981 | valid, 1 line |

`TestRatchet` logs these numbers on every `go test -v` run and
asserts structure passes and the score stays at or above the recorded
floor. The floor may only rise: each tracing slice raises it to its
new measured value in the same change. `TestBeamRatchet` holds the
beam path to the same floor; measured identical (F1 0.971,
CER 0.023) — the fixture is clean enough that greedy, beam
and the auto-dictionary default all agree here. Where they
differ is dirty paper: below.

Degraded pages (2026-12-29): the fixture page with variants
generated in code (`degraded_test.go`, fixed seeds, no binary
fixtures) against the same oracle transcript. The layout ink
threshold adapts locally: per-cell Otsu where a cell's
histogram is genuinely bimodal and its paper differs from
the page paper (mixed-contrast regions threshold by their
own paper), global median-paper/core midpoint elsewhere
(capped at mid-grey when the core is truly dark, so clean
pages classify as before), isolated single ink pixels
dropped as scanner dust, solid full-width bands dropped as
rules. Skew is estimated by projection-profile variance
and corrected by shear, locally by strip warp when strip
angles disagree with the global angle:

| variant | before | after (F1 / CER) |
|---|---|---|
| clean | 0.971 | 0.971 / 0.023 |
| specks, 0.1% black pixels | 0.085 | 0.865 / 0.042 |
| spot clusters (dirty paper) | page-fusing | 0.897 / 0.054 |
| low contrast, ink 175 on 255 | 0.000 | 0.971 / 0.023 |
| faint, ink 215–240 on 255 | 0.000 | 0.971 / 0.023 |
| grey paper, ink 0 on 140 | 0.914 | 0.971 / 0.023 |
| blur, 3x3 box twice | 0.200 | 0.854 / 0.050 |
| Gaussian noise sigma 15 / 30 | — | 0.981 / 0.942 |
| skew 1° / 2° (deskewed) | 0.820 / 0.375 greedy uncorrected | 0.952 / 0.933 |
| mixed contrast (faint top, dark paper below) | 0.000 global threshold | 0.971 / 0.023 |
| gradient paper 140→255 | — | 0.971 / 0.023 |
| tight crop, glyphs at border / +2px | — | 0.952 / 0.971 |

After values are the auto-dictionary default read with
deskew (greedy uncorrected measured lower on spots/noise/
skew: 0.879, 0.971/0.933, 0.820/0.375). Deskew synthetic:
1° F1 0.952, 2° 0.933, 3° 0.933, −2° 0.933, estimator within
0.03°; curved page (angle varying −2.5°..+2.5° down the
height) local strip warp F1 0.971 against 0.895 uncorrected,
line skew evidence varying down the page. Real-scan
benchmark (private 18-page spread, 200dpi, proxy metrics):
deskew + local threshold took words 2538→2764, dictionary
hit rate 0.937→0.947, mean confidence 0.925→0.958,
low-confidence words 145→48; several pages measured
0.5–0.9° skew and recovered whole line blocks. Boundaries:
angles beyond ±6° are orientation, not skew; curvature
across x within a line is approximated by the strip warp;
the template-matcher paths do not deskew.
`TestDegradedPages`/`TestDeskew*` pin floors under the
after values.

Beam measured on rendered lines (2026-12-29, eng model,
DejaVu/Liberation/Lato, degraded size/contrast/noise/blur):
over 240 hard-line candidates beam beat greedy on edit
distance 97 times, tied 132, lost 11. One: serif 26px, grey
130, blur 1.3, truth `The little village bell tolls at
midnight` — greedy `“The ittle village belltolls at
midnight.`, beam `“The little village bell tolls at
midnight`. Hooks on rendered lines: Ido with the eng model
plus a pruned Ido dictionary (90,759-word list pruned to
20,000 by weight; the list is CC BY-SA, separable, and not
bundled in this repo) turned greedy `La hundo dormas en la
domo apud Ia rivero` into the exact `... apud la rivero`,
and a degraded `_ta hundo dormas en la domo apud la rivero_`
into the exact clean line. Toki Pona charset restriction
(`aeijklmnopstuw`) turned `jan pona Ii toki e toki pona`
into exact `jan pona li toki e toki pona`, and stripped
stray punctuation/quote emissions on degraded lines; a
within-charset confusion (`jan` → `ian`) stays, honestly —
charset restricts the alphabet, it is not a dictionary.

Speed (2026-12-29, fixture page + eng, this VM: 4 vCPU
visible, ~1.5 CPU quota, so wall times are quota-bound and
user time is the steadier number). Profile first: cold and
warm greedy reads cost the same — model parse is
milliseconds. Dictionary extraction joined the first-read
path with the auto-dictionary default, so it was made cheap
enough to be there: DAWG walk over a shared byte buffer plus
a sort-and-dedupe uniform build took eng's 338,080 words
from ~2.0s/201MB to ~0.5s/76MB, cached per reader after
that; override and opt-out reads never pay it. The
auto-dictionary page itself measures ~1.8s warm against
~0.95s greedy on this quota-bound VM (beam prefix strings
are the allocation bulk) — roughly twice the greedy time
for the dirty-scan quality above; `NoAutoDictionary` is the
speed side of the trade. The read itself was 87% `matVec`,
60% of all CPU in `Matrix.Weight` re-deriving
`int8 * scale` with bounds checks per multiply, plus an
allocation per gate per timestep and ~10⁶ interface-boxing
`image.At` allocations per page. Fixes: weights dequantized
once at load (`Matrix.Dequantized`, exact values), dot
product over row slices with four accumulators into reused
buffers (reassociated sum: probabilities may move in the
last ulps, hence the version bump; text/boxes/rounded
confidences measured identical), line segments recognised
in parallel by index (deterministic order; a caller `Bias`
func keeps the read serial, its thread-safety is the
caller's unknown), and `Pix`-direct pixel reads for
RGBA/NRGBA/Gray replicating `RGBA()` arithmetic exactly.

| measure (same machine, interleaved A/B) | before | after |
|---|---|---|
| CLI cold page, wall median of 7 | 2.39s | 0.71s |
| CLI cold page, user median of 7 | 1.63s | 0.64s |
| `BenchmarkReadPageWarmGreedy` (opt-out) | 2.99s/op, 109MB, 1,220,207 allocs | ~0.95s/op, 49MB, 5,631 allocs |
| `BenchmarkReadPageWarm` (auto-dictionary default) | — | ~1.8s/op, 240MB, 2,625,504 allocs |
| `BenchmarkModelDictionary` (first read only, cached) | ~2.0s/op, 201MB | ~0.5s/op, 76MB |

Accuracy unchanged exactly: ratchet F1 0.971 / CER 0.023,
oracle lines 10/12 exact (CER 0.076), fixture hOCR
byte-identical except the version meta line. Remaining
bytes are mostly per-layer activation grids; remaining CPU
is the dot product itself.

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
  `HOCRWithOptions(ctx, img, opts)` / `TextWithOptions` are the
  same renderings with per-read `Options` (Progress/Yield,
  Languages, Region, hooks) for border consumers.
- `TrainingData` is parsed for real (container, charset, recoder,
  network spec; nil will mean a built-in English model later) and
  hashed into `Info`; with a runnable LSTM model, `Read` runs
  it (layout + forward pass + CTC greedy/beam) on lines and pages.
  `InspectModel(data)` returns the summary.

**Native (past the border):**

- `Read(ctx, img, *Options) (*Page, error)`. `Page{Bounds, DPI,
  Language, Skew/SkewKnown, Quality, Diagnostics, Regions, Graphics}`;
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
  pages designed for, not built), `Alternatives` (top-n word
  alternatives; engages beam), `BeamWidth` (0 derives: greedy
  with no hooks/alternatives, else max(16, 2·(n+1)) capped at
  64; 1 is greedy with hooks as per-step adjustments),
  `Charset`/`Blacklist` (decoder emission restriction),
  `Segment` (typed segmentation modes), `Bias` (grammar hook:
  log-space bonus per candidate rune) composing with
  `Dictionary` (merged weighted word list, below; bonus at
  word completion, `BonusIn`/`WeightedBonus` by language;
  supplied dictionary overrides the auto-dictionary default,
  `NoAutoDictionary` opts out to greedy) and
  `Lexicon` (document vocabulary layered over it) during beam
  decoding, `Progress` (preprocess/layout once; recognise per line
  segment as each completes, `(linesDone, linesTotal)` on the
  caller's goroutine), `Yield` (called at the same per-line
  points; blocking/sleeping there is the intended browser
  use),
  `Variables` (Tesseract passthrough for tracing parity; unknown
  keys error — the baseline knows none), `NoDeskew` (measure
  skew, don't correct), `Diagnostics` / `Trace` (instrumentation,
  below).
- `ModelCode(tag)` — BCP 47 → traineddata code (`pt-BR`→`por`,
  `zh-Hans`→`chi_sim`, `he`→`heb`, `eo`→`epo`, …), honest not-ok
  for languages with no model (Tetum, Toki Pona), never a silent
  English fallback. Tesseract codes pass through.
- **Installed-model discovery (0.15.0)** — `DiscoverModels(dirs)`
  scans `$TESSDATA_PREFIX`, `~/.local/share/tessdata`,
  `/usr/share/tessdata`, `/usr/share/tesseract-ocr/*/tessdata`
  (plus consumer-supplied dirs) for `*.traineddata`, script
  models included; corrupt files are skipped with warnings.
  `ForLanguage(tag, dirs)` resolves BCP 47 → own model, else
  fallback/script model, else `ErrModelNotFound` naming the
  searched directories — tompouce reads the original
  traineddata files an installed tesseract would have used,
  without the binary. No network in the library.
  `cmd/tompouce -models` lists what is installed.
- **Frequency priors + dot leaders (0.24.0)** — a model
  DAWG carries no frequencies, so rare dictionary words
  ("hus", "tt") tied with the closed-class words broken
  glyphs came from ("his", "it") and image evidence alone
  decided, systematically wrong on degraded print. The
  auto-dictionary now layers a small authored rank list of
  common words per model code (eng first; function words
  are a closed class, not a corpus extract) as weights:
  top word ~3x a rare word, rank 250 ~1.3x. Fixture
  identical, ratchet F1 0.971/CER 0.023 held; a private
  degraded-book sample improved in aggregate (function-
  word confusions down, no regressions in counts).
  Dot-leader tokens (contents furniture) are suppressed
  and counted in `Warnings`; title and page number stay.
- **tessdata_best retry (0.23.0)** — best models ship in
  training state with plain float64 matrices and a bigger
  network (eng: Lfys64/Lfx512, 15.4MB vs fast Lfys48/Lfx192,
  4.1MB int8); the parser now accepts them (a true checkpoint
  with Adam matrices still fails the consumed-bytes check,
  honestly). Measured eng best vs fast on the fixture: clean
  fast 54/54 words vs best 53/54, half-size fast 50 vs best
  33, 0.4× best 44 vs fast 36, best ~1.8× page time — so best
  is a retry, not a replacement. `OCR.RetryTrainingData`
  (or `Options.RetryTrainingData`): when a read's mean
  calibrated confidence falls below `Options.RetryBelow`
  (default 0.85), re-read with the retry model and keep the
  better score (mean confidence × dictionary hit, 2%
  margin), named in `Warnings` either way. On the 0.4×
  downscale the best retry wins and is kept; clean and
  half-size never trigger or never win. Best eng is
  recipe-only in testdata (size), skip-if-absent test.
- **Low-DPI upscale (0.22.0)** — two layers. Line crops
  under 20px high (24px hurt skew2: 0.933→0.914) bilinear-upscale 2× before feature
  extraction (boxes map back; ordinary pages byte-identical).
  A small page (area ≤ 700×950) is additionally read whole at
  2× bilinear and the better reading wins by mean calibrated
  confidence × dictionary hit rate (2% margin), named in
  `Warnings`, boxes in original pixels;
  `Options.NoLowDPIUpscale` opts out of both, `RegionHints`
  skips the page retry (hints would see upscaled blocks).
  Measured on the fixture area-average downscaled (~100dpi
  original): 0.5× F1 0.614 → 0.895 oracle-scored via the
  retry, 0.4× 0.292 → 0.629; at 0.33×/0.25×/0.2× the
  selector keeps the as-is read, and a second retry level
  measured worse (0.4× 0.571) so there is exactly one.
  Nearest-neighbour upscale measured identical to none —
  bilinear smoothing is the mechanism.
- **Faint-page threshold (0.21.0)** — ink within ~40 levels
  of paper read nothing at all (ink 215 on 255: 0 words, the
  old contrast floor capped cell thresholds at paper−40).
  Now a strongly bimodal histogram (Otsu η ≥ 0.85, class
  means ≥ 10 levels apart) at low contrast is faint print:
  threshold at the Otsu midpoint, cell paper floor relaxed
  to a third of the class separation, faint cells threshold
  locally even where page paper matches. Unimodal spread at
  the same contrast stays blank (blank noise σ15: 0 lines;
  Gaussian η ≈ 0.64 under the gate). Measured: ink
  215/225/235/240 on 255 all read the fixture at F1 0.971 /
  CER 0.023 (was 0.000 from 215 up); every other degraded
  variant and the ratchet identical (blur briefly regressed
  0.854→0.846 under an unbounded faint-cell rule; sep ≤ 50
  restored it).
- **Confidence calibration (0.20.0)** — raw word confidence
  (mean char peak softmax) measured badly overconfident in
  the middle: on 535 words from the fixture page and degraded
  variants (noise/spots/downscale/faint/grey), raw 0.5–0.6
  words were right 20% of the time, raw 0.8–0.9 right 65%,
  raw 0.9+ right 96% at mean raw 0.991 (ECE 0.098, Brier
  0.092). `Word.Confidence` on model reads is now the
  Platt-calibrated estimate of P(word correct),
  `sigmoid(0.848·logit(raw) − 1.208)` (`CalibrateConfidence`
  exported; raw 0.5→0.23, 0.85→0.57, 0.99→0.94), ECE 0.021 /
  Brier 0.070 on the fit set; the raw mean stays in
  `Word.RawConfidence`, `Char.Confidence` stays raw peak
  softmax, junk-line suppression keeps its raw-measured
  threshold, hOCR `x_wconf` renders the calibrated value.
  One fixture page's variants — refit on a wider corpus; the
  mid-range discount is the claim.
- **Dictionary prefix pruning (0.19.0)** — when a dictionary
  is in effect, beam hypotheses are shaped while a word is
  still building: +0.5 nats while the partial word is a
  prefix of some dictionary word (case variants, leading
  punctuation ignored), −0.5 once none starts with it, 0 for
  digits/punctuated words. Interim guidance only: shaping is
  removed at word completion, where the dictionary bonus
  alone counts, so final scores compare with unshaped runs
  and out-of-dictionary names stay readable on strong image
  evidence. `Options.NoDictionaryPrefixPruning` opts out;
  RTL models keep completion-only bonus (a visual-order
  partial word is a logical suffix; no suffix index yet).
  Measured on the degraded set: spot clusters F1
  0.897→0.906, every other variant and the ratchet
  (0.971/0.023) identical.
- **Posterior lattice, opt-in (0.18.0)** — `Options.Lattice: k`
  fills `Line.Lattice` with the top-k posterior arcs per
  timestep (blank arcs carry folded Joined/Broken mass, space
  symbol marked, boxes in page pixels): the CTC lattice for
  rescoring by a grammar/dictionary/second model, computed
  from the same forward pass as the reading (no second pass).
  Off by default (timesteps × k probabilities per line is real
  memory), engages neither beam nor dictionary by itself, and
  never changes the reading — measured: top-1 arc path
  collapses to the greedy reading exactly, full-row arcs sum
  to 1 per step, ratchet unchanged.
- **Exact-installed-model resolution (0.17.0)** — the
  BCP 47 → traineddata table now covers the whole
  tessdata_fast language list (`sv`→`swe`, `fi`→`fin`,
  `el`→`ell`, `uk`→`ukr`, …; it covered Accolade's
  languages plus some, and Swedish was the measured gap).
  `ModelCatalog.Resolve(tag)` / `ForLanguage` try, in order:
  an installed code spelled as asked (`swe`, `script/latin`,
  a custom code), the forward table, then reverse mapping
  over actually-installed codes (`LanguageForModelCode`:
  `swe`→`sv`, `por`→`pt`, `chi_sim`→`zh-Hans`; suffixed
  codes match by base) — exact installed model always beats
  the fallback plan, so a language with its own model never
  reads through its script fallback. Unknown with nothing
  installed stays honest `ErrModelNotFound` naming the codes
  tried. Haitian/Inuktitut fallback entries retired in
  the same change: both have own models (`hat`, `iku`) and
  a fallback must not shadow a real model.
- **ScoreText / Options.Lines (0.16.0)** — `OCR.ScoreText`
  CTC forced alignment for closed-set candidates;
  `Options.Lines` re-reads caller line boxes with
  Bias/Charset/Dictionary; `Line.Score`/`Line.Alternatives`
  whole-line beam evidence; caps-abbreviation punctuation
  bonus (INT. over INT,).
- `Info()` — name, version, language, model sha256, model version,
  charset (from the profile, else the parsed model; nil while
  unknown, never faked). Cache keys should include it.
- `Layout(ctx, img, opts)` — found line segments with ink
  boxes, columns split, roles, no text claimed.
- `Structure(ctx, img, opts)` — the structure stage alone:
  blocks/columns/line roles/table cells/graphics and
  spot-vs-text ink classification, confidence + evidence
  text, no text claimed, no model needed. `Read` attaches
  it as `Page.Structure`; `Options.RegionHints` tunes
  per-block decoding (charset/lexicon/bias/dictionary/skip).
- **Instrumentation** (`Options.Diagnostics` → `Page.Diagnostics`,
  `Options.Trace func(TraceEvent)`, `cmd/tompouce -debug DIR`):
  decoder mode/beam/dictionary, model identity, ink evidence
  (paper/core/threshold/contrast, specks and spots removed,
  local-threshold cells), layout bands with base vs merged
  height and rejected ink with reasons (speck/dirt/solid/spot),
  per-line Band/Crop/GapBefore/words/mean confidence/tensor
  stats (geometry, black/white stretch, value range/mean/ink
  fraction, timesteps), failed lines with errors, junk lines
  marked suppressed, and timings (deskew/layout/recognise/total,
  workers). Opt-in; the reading is identical with it on.
  `Page.Quality` fills on every model read from the ink
  evidence (contrast normalised; sharpness from mean edge
  gradient). Trace events: read-start, deskew, layout,
  band-rejected, line-recognised, line-failed, junk-suppressed,
  read-done — serialised callbacks, possibly on a worker
  goroutine. `-debug DIR` writes diagnostics.txt, trace.txt,
  page.txt, page.hocr, overlay.png.
- **Confidence semantics:** `Char.Confidence` is the peak
  softmax probability of the winning label at the timestep(s)
  that emitted the char; `Word.RawConfidence` is the mean of
  its chars' confidences and `Word.Confidence` that mean
  calibrated to P(word correct) (0.20.0, above). It is
  **not** Tesseract's `x_wconf` statistic — hOCR renders the
  calibrated value ×100 into `x_wconf` because that is the
  slot hOCR has, and thresholds tuned on Tesseract output
  still do not transfer; calibrated-probability thresholds
  do.
- `Detect`/`DetectOrientation` are still stubs (orientation/
  script/language detection not built; honest zero return).
  Skew is not part of Detect: `Read` and `Layout` measure and
  report it (`Page.Skew`/`Line.Skew`, deskew above).
- `Detect(ctx, img)` — orientation/script/language before reading;
  `DetectOrientation` is its subset. Honest zero from the baseline.
- Concurrency: one `OCR` is safe for concurrent calls (mutex
  serialises), `Close` idempotent, read-after-close reopens —
  ocrwasm's contract. Inside one page read, line segments
  recognise in parallel (deterministic, by index) unless a
  `Bias` func is supplied; Progress/Yield callbacks fire on
  the caller's goroutine as segments complete and never stall
  the workers.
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
`script/Canadian_Aboriginal`; traditional Mongolian → no
script model exists, bundled column-slice profile instead
(below). Script codes are tessdata_fast's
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
  (heuristic Mongolian/Coptic) point here.

Honest limits: few-shot template matching, not a trained model.
Separated print glyphs by connected components; connected
scripts need `ColumnSlice` profiles (below). A reference in
the same font at a similar size works best. Better than nothing,
labelled as exactly that.

**Traditional Mongolian (`mn-Mong`): column slicing.** No
Tesseract model and no Mongolian script model exist, so
`MongolianPack()` (also `PackFor("mn-Mong")`, and explicit
`Languages: ["mn-Mong"]` reads route there; bare `mn` is
Cyrillic and does not) bundles a column-slice reference
profile: 174 positional templates (initial/medial/final/
isolate, ligatures included) for the basic Hudum letters
U+1820–U+1838, sliced from shaped renderings in Noto Sans
Mongolian (OFL-1.1, checked at source; font not
redistributed, templates only — `profiles/README.md`).
Letters join along a stem, so each word column is sliced
top-to-bottom by dynamic programming over template
distances, columns left-to-right, words by empty row gaps.
Measured (`TestMongolianPageReadBack`): a rendered page
reads back `ᠮᠣᠩᠭᠣᠯ ᠪᠢᠴᠢᠭ / ᠰᠠᠶᠢᠨ ᠪᠠᠶᠢᠨᠠ ᠣᠣ / ᠨᠠᠷᠠ ᠰᠠᠷᠠ □`
— exact except ᠤᠤ (uu) as ᠣᠣ, because o/u share a glyph:
canonical o, u in the char alternatives, ambiguity named in
`Page.Warnings`. That is inherent: o/u, ö/ü, medial a/e,
final a/e/n, q/γ and final ya/i share glyphs per position,
so exact codepoint recovery is impossible from glyphs
alone; vowel harmony and context resolve what they
mechanically can. Not covered: galig/foreign letters
(U+1839–U+1842), FVS/MVS variant selectors, suffixes after
narrow space, Todo/Sibe/Manchu, handwriting. Same-font
print is the proven case; other fonts are best effort.

**Flexible dictionary: a word list is most of a language
model.** The eng model's bulk is its system DAWG — 3,694,794 of
4,113,088 bytes. Extracted, it is 338,080 words with no
frequencies (the punc/number dawgs are patterns: 561 and 442,
NULL wildcard). `ModelDictionary(data)` extracts it into a
`Dictionary`: weighted entries, `Contains` / `HasPrefix` /
`Completions` (the beam-pruning questions), `Score`/`Bonus`
(log-space decode bias, absent words below the rarest present
one), `Add`/`Merge` (layer a document lexicon over a base),
`Prune` (charset, length, weight, language), `Save`/
`LoadDictionary` (own versioned format: front-coded sorted
spellings + flate), and `ParseWordList` for plain word lists
with optional frequencies and hunspell `.dic` basics (count
header, `/flags` stripped, no affix expansion). `OCR.Dictionary`
/ `Options.Dictionary` wire a supplied one in (overriding
the auto-dictionary default, which extracts exactly this
from the model's DAWG when none is supplied),
`Options.Lexicon` layers over it at boosted weight, and
`Bias` composes per-rune on top; the model engine decodes
with it in beam search, the baseline names a supplied
dictionary in `Page.Warnings` and claims no effect.

Measured extract-and-rebuild (eng, `TestModelDictionarySizes`
logs it every run):

| form | words | bytes | bytes/word |
|---|---|---|---|
| system DAWG as shipped | 338,080 | 3,694,794 | 10.93 |
| rebuilt Dictionary, all words | 338,080 | 884,610 | 2.62 |
| ascii letters/apostrophe/hyphen | 321,432 | 802,880 | 2.50 |
| length ≤ 8 | 219,171 | 445,056 | 2.03 |
| length ≤ 6 | 126,034 | 203,211 | 1.61 |

Prunes are by charset/length, honestly: the dawg carries no
frequencies, so there is no frequency cut to make until real
frequencies are merged in. Even unpruned, the dictionary is
24% of the dawg's size — the dawg bulk question answers
itself: ship the network (0.4 MB) plus a rebuilt, pruned,
extended dictionary, not the dawg.

**Merged weighted word list: one file, many languages.** A
`Dictionary` holds several languages in one shared structure:
a spelling shared across languages (cognates, loanwords,
names — "hotel", "radio") is stored once, carrying a weight
per language (`DictEntry{Word, Lang, Weight}`,
`AddLanguage`, `Languages()`, `ContainsIn`, `ScoreIn`/
`BonusIn`, `CompletionsTagged`). `WeightedBonus(word, priors)`
is the mixed-page decode story: one structure, per-region
language prior reweights it. Serialisation supports the
merged form natively (language table, shared front-coded
spellings, per-language membership bitmap or sparse indexes
plus weights) and round-trips per-language scores exactly.

Merged-vs-separate, measured (`TestMergedVsSeparateSizes`):
no second real word list is installed on this system (no
hunspell/myspell/dict directories), so two honest data
points. Eng plus tiny example tet/tok/eo lists (a dozen words
each, examples only): separate 884,860 bytes, merged 885,146
— merging dozen-word lists into a 338k base costs slightly
more than three tiny files; the overhead is the language
table and base bitmap. A labelled simulation — a second
48,298-word list of every 7th eng word, standing in for a
cognate/loanword-heavy language whose spellings largely
already exist in the base: separate 1,069,387 bytes, merged
885,120 (82.8%), spellings unchanged at 338,080. The saving
is shared spellings stored once plus shared prefixes in the
merged sorted order; it grows with overlap and with the
second list's size. Estimate, labelled as such: a real
second language of ~100k words sharing a third of its
spellings with the base would land between those points,
closer to the simulation the more cognate-heavy it is.

That makes the unsupported-language recipe concrete: script
model + charset restriction + dictionary. Tetum is
`script/Latin` plus a Tetum word list; Toki Pona is
`script/Latin`, its 14-letter charset, and ~140 words.
`LanguagePack` bundles the recipe (fallback plan, charset,
dictionary, optional reference profile; `PackFor("tok")`
fills the skeleton from the fallback table — tompouce bundles
no word lists it has no provenance for). An unsupported
language joins the shipped merged dictionary by appending a
word list, not by training a model.

Stubbed vs real: the surface, validation, ink-projection
layout with column split, hOCR rendering, language-code
resolution, reference-sheet template matching, traineddata
parsing (including the serialized weights tree), line feature
extraction, LSTM inference with CTC greedy and beam decoding
(alternatives, bias, dictionary, charset restriction) and
scoring are real. Style/ink/rise evidence,
orientation/script detection, quality, graphics/table
classification and multi-language reading are not computed
yet and say so in their zero values.

## Sitelen Pona support

Toki Pona not in Latin letters is sitelen pona until proven
otherwise, so the tag forms `tok-Qabp` (canonical provisional
ISO 15924 private-use code — no ISO code exists for sitelen
pona; Qabp sits in the CLDR-excluded/safe private-use range
Qaaq–Qabx, p for pona), `tok-Qaap`, `tok-Qpon`, `tok-Spon`,
`tok-x-sitelen-pona` (the only strictly valid BCP47 private
form) and the joke-but-real heuristic `tok-notLatn` all
resolve to the same Sitelen_Pona plan. The sitelen family:
`tok-Qabp` sitelen pona (bundled profile, below), `tok-Qabs`
sitelen sitelen (Jonathan Gabel's system) and `tok-Qabn`
sitelen nimi (sitelen pona pi jan Mimoku, the author's own
system) — the latter two are fallback-table entries with the
reference-sheet recipe, no bundled profile yet. The split in
three is a suggestion, not a wall: `tok-notLatn` is the union
recogniser over all three systems at once
(`SitelenUnionPack`, generic mechanism `UnionProfiles` —
merged templates tagged by system, per-glyph attribution in
word `Lang`, line/page language by confident-glyph vote,
mixed-system pages read per glyph), and bare `tok` tries the
union and keeps it only when the glyphs actually match, so
Latin Toki Pona falls through to the Latin plan. Explicit
`tok-Qabp`/`Qabs`/`Qabn` restrict to one system. Adding
sitelen sitelen or sitelen nimi later is just adding its
profile to the union; a synthetic second profile in tests
proves attribution, mixed pages and restriction today.

`SitelenPonaPack()` (also `PackFor("tok-Qabp")`) bundles a
reference-sheet profile learned from nasin-nanpa 4.0.2 UCSUR
(jan Itan, MIT) — 148 word glyphs at UCSUR codepoints
U+F1900.., each glossed to its Toki Pona word — plus a uniform
148-word dictionary (pu core public domain; sona Linku usage
weights are CC BY-SA and deliberately not bundled). The
profile generalises the reference-sheet path: `Reference`
gains `ClusterGlyphs` (63 of the 148 glyphs are detached
multi-stroke components that must merge into one logograph)
and `Gloss` (glyph rune → word; each glossed glyph is its
own word). Measured (`TestSitelenPonaPackRead`): a synthetic
two-line page reads back exactly, `toki pona li pona / jan li
sitelen e lipu □`, coverage 9/10 with the unknown mark
reported. Honest limits: same-font spaced print; cartouches,
long pi, stacked/scaled compounds and glyph variants not
handled; handwriting unproven; tightly-set text can cluster
neighbouring glyphs together. Provenance and regeneration:
`profiles/README.md`.

Dual output: we might need both. Reads carry both forms as
structured evidence always (`Word.Transcription` +
`Word.ScriptText`, likewise `Char`/`Alternative`), and
`Options.OutputForm` picks the primary rendering:
`OutputTranscription` (default) Latin words,
`OutputScript` UCSUR private-use codepoints (U+F1900..,
[Under-ConScript Unicode Registry](https://www.kreativekorp.com/ucsur/charts/sitelen.html)),
`OutputBoth` transcription primary with script alongside.
`Page.Text()`/`Page.HOCR()` follow the form (hOCR
`lang="tok-Qabp"` either way); `Page.ScriptText()` always
renders PUA. PUA is what sitelen fonts render and sitelen
corpora search; Latin is for everyone else. The word↔codepoint
table is exported (`SitelenPonaCodepoints`/`SitelenPonaWords`,
148 glyphs) with conversion helpers
(`LatinToSitelenPona`/`SitelenPonaToLatin`, unknown words and
unprofiled PUA preserved, never dropped). UCSUR also assigns
format controls (cartouche/long-glyph start/end, stacking and
scaling joiners, middle dot, colon — named constants
`SitelenCartoucheStart` etc.) and word glyphs beyond the
font's 148; the profile does not read those yet, so OCR
cannot produce them, but PUA text containing them round-trips
through the helpers.

## Scoring tool

```
go run ./cmd/tompouce -model testdata/eng.traineddata testdata/page.png            # hOCR out
go run ./cmd/tompouce -text -model testdata/eng.traineddata testdata/page.png      # plain text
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
2. **Serialized weights + feature extraction** — done. The LSTM
   component is: serialized network tree 401,555 bytes, then the
   49-byte spec string (length-prefixed) and the 28-byte
   recognizer tail — 401,636 total, no byte unaccounted. The
   tree is `Series[Input, ConvSeries[Convolve, Tanh], Maxpool,
   XYTranspose[SummLSTM Lfys48], LSTM Lfx96,
   RTLReversed[LSTM Lrx96], LSTM Lfx192, Softmax Output]`, every
   node flagged 192 (layer-specific learning rates, serialized
   after each plumbing node's children, plus Adam). Weights:
   18 int8 matrices (mode 133 = int8|Adam|double scales),
   385,807 values including biases (last column, no separate
   bias vector), 1,855 per-row float64 scales as stored
   (dequantized weight = int8 × file_scale; an earlier /127
   was proved 127× too small by inference — bias-only output). Shapes:
   conv is window stacking (half 1,1 → 9 features) plus Tanh
   16×10 — 16 learned 3×3×1 filters; maxpool 3×3; gates
   CI/GI/GF1/GO at 48×65, 96×145, 96×193, 192×289
   (ns × na+1, na = ni+ns); output Softmax 111×193. Input
   StaticShape `[1,36,0,1]` plus loss type 0. X-scale factor 3.
   Feature extraction (`internal/lstm`): a line image scales
   uniformly to height 36 (factor 36/source_height, width
   rounded), greyscale depth 1, black/white points from
   middle-row local-extrema quartiles, contrast stretch, int8
   mapping `clip(round(128·((pixel−black)/contrast−1)), −127,
   127)` — black −127, white +127, mid grey 0, no padding.
   Scaled width below the x-scale (3) errors, mirroring
   upstream's min_width. Deviations stated in code: area-weighted
   resampling and 299/587/114 luminance instead of Leptonica's
   untraced filters; geometry and value mapping match upstream.
3. **LSTM inference + CTC greedy** — done. Forward pass in
   pure Go over the parsed tree (conv patch stacking, maxpool
   floor division, XYTranspose+SummLSTM column summary,
   forward/reverse/forward LSTMs, softmax), greedy argmax
   decode with repeats collapsed, blanks dropped, the emitted
   NULL code as word space. Deviations stated in code: float
   path from dequantized weights instead of int8 accumulation,
   convolve border +1 paper white instead of upstream's
   randomized fill, exact tanh/logistic instead of lookup
   tables. Measured above: 10/12 oracle lines exact.
4. **Layout** — done. Ink-projection line finding (row bands,
   dot-gap merging), column split at x gaps over twice the
   band height, reading order bands top-to-bottom and
   segments left-to-right (dual dialogue as line pairs,
   matching the oracle), regions at paragraph gaps. Page
   ratchet climbed from the nonsense floor (F1 0.000,
   CER 0.981) to F1 0.971 / CER 0.023, structure valid,
   17 segment lines and 54 words against the oracle's 12
   and 51 — every oracle word matched, plus three scene
   numbers the oracle dropped. Adaptive ink threshold
   (2026-12-29): faint print, grey paper, blur and scanner
   specks read at the degraded floors measured above; clean
   page unchanged. Deskew + local threshold (2026-12-29):
   projection-variance global shear, strip-warp local
   correction with outlier rejection, per-cell Otsu where
   paper differs; skew 2° F1 0.375→0.933, mixed-contrast
   0.000→0.971, real-scan low-confidence words 145→48.
   Merge chaining fixed (0.11.1): dot-band merge qualifies
   on constituent band heights, never the merged height, so
   a band grown by dot merges cannot qualify the next text
   line as its dot band (synthetic regression; real-scan
   spread unchanged within a word, low-confidence 48→45).
   Limits: tight crops want a few pixels of paper margin,
   formula regions undetected, general multi-column
   reading order is structure evidence (below), not a
   reordering of Read's text.
   **Structure-first (0.13.0):** `Structure(ctx, img, opts)`
   runs deskew + layout + classification alone — blocks
   (body/heading/dialogue/header/footer/caption/table/
   figure/music roles with confidence + evidence text),
   columns with column-major suggested order, line roles,
   table cells, staff/figure graphics, and spot-vs-text
   classification of every ink component (garbage predicted
   spot, not characters) — no text claimed, no model
   needed, layout cost not recognition cost. `Read` runs
   the same analysis first and recognises in context:
   `Page.Structure`, region/line roles, figure-ink segments
   not recognised by default (counted), and
   `Options.RegionHints func(StructureBlock) *RegionOptions`
   tunes decoding per block (charset replaces, blacklist
   unions, lexicon appends, bias adds, dictionary replaces,
   `NoDictionary`, `Skip` for header/footer junk). No hints
   = previous text exactly (ratchet F1 0.971/CER 0.023
   unchanged); structure is evidence, the consumer still
   guesses the document model. Measured on a private
   dirty-scan subset (6 pages, local only): structure found
   header/footer blocks on every page and 1,211 spot ink
   pieces; a `RegionHints` skip of header/footer blocks
   moved dictionary hit 0.885→0.901, junk lines 32→23,
   low-confidence words 14→6.
   **Typographic evidence (0.14.0):** model reads fill
   Evidence primary, names convenience: `Word.Weight`
   (stroke width vs page median; bold derived at >= 1.35),
   `Word.Shear` (italic derived at >= 0.12), small-caps
   sub-cap-height uppercase on the baseline;
   `Style.Confidence` > 0 means measured, flags may all be
   false. `Word.Ink`/`Line.Ink` mean ink colour
   (`#rrggbb` when clearly chromatic, else ""), `Word.Rise`
   px vs baseline (footnote-marker evidence),
   `Line.Baseline` mode of word ink bottoms, `Line.Size`
   x-height-derived em with `Line.XHeight`/`CapHeight`
   evidence (not band height), `Line.CellWidth` median
   character advance when uniform, else 0. Structure
   misuse risks (uncalibrated role/spot confidence, Order
   is a suggestion, dialogue = narrow measure only) are in
   docs/inquire.md.
   Region Kind header/footer/caption/table, table Cells
   and Page.Graphics come from structure on Read.
   `Page.WarningDetails` mirrors `Warnings` as
   {Kind, Severity, Source, Text}: filter Kind "info" to
   drop engine/structure narration without text matching.
5. **Beam decoding** — done. CTC prefix beam search
   (blank/non-blank mass split, specials folded into blank,
   deterministic tie-breaking; width 1 is greedy exactly)
   with `Alternatives` (top-n per word, beam score mass),
   `Bias`, `Lexicon`/`Dictionary` (bonus at word completion,
   by language) and `Charset`/`Blacklist` emission
   restriction live in the model engine. Since 0.10.0 the
   default read is beam + the model's own dictionary
   (auto-dictionary, cached extraction, `NoAutoDictionary`
   opt-out to greedy); hooks compose in the beam and are
   named in `Warnings`, auto-dictionary included.
   Measured above: fixture ratchet identical under beam,
   97/240 hard rendered lines improved over greedy (11
   worse), Ido dictionary and Toki Pona charset demos exact.
   Limits: dictionary credit lands at word completion, with
   prefix pruning shaping the beam meanwhile (0.19.0), char
   alternatives not computed, `Bias` prefix is scan order
   (visual for RTL models; dictionary words convert to
   logical order).
6. **More pages and models against the ratchet** — next:
   wider fixture corpus, dictionary prefix pruning, then
   style/ink/rise evidence.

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
- `testdata/fas.traineddata` — the Persian tessdata_fast model
  (Apache-2.0, identity recoder, blank = nullChar 2, RTL),
  downloaded from the official tessdata_fast repo; por/epo
  models are recipe-only (pinned URL + sha256, skip-if-absent
  tests). Rendered line fixtures `fas-line*.png`,
  `por-page.png`, `epo-*.png` are our own PIL renders (DejaVu /
  Noto Naskh Arabic, fonts not redistributed). See
  `testdata/README.md` for hashes and intended texts.
- Traineddata format knowledge comes from the public Tesseract
  sources: `src/ccutil/tessdatamanager.h/.cpp` (container and
  component enum), `src/lstm/lstmrecognizer.cpp` (recognizer
  serialization order), `src/ccutil/unicharcompress.h` (recoder),
  `src/dict/dawg.h/.cpp` (squished DAWG: magic 42, edge records,
  flag bits; the walk verified against the eng fixture), and
  the VGSL spec documentation (network spec syntax). Weights
  serialization and feature extraction (read 2026-12-28):
  `src/lstm/network.cpp`, `plumbing.cpp`, `input.cpp`,
  `convolve.cpp`, `reconfig.cpp`, `maxpool.cpp`,
  `fullyconnected.cpp`, `lstm.cpp`, `functions.h`, `reversed.cpp`,
  `weightmatrix.cpp`,
  `networkio.cpp`, `static_shape.h`, `lstmrecognizer.cpp`,
  `src/ccstruct/imagedata.cpp`, `src/ccstruct/matrix.h`,
  `src/ccstruct/statistc.cpp`, `src/ccutil/genericvector.h` —
  format and constants only, verified byte-for-byte against
  the eng fixture where they describe bytes. No second
  word list was available locally for the merged-dictionary
  measurement; the tet/tok/eo lists in tests are labelled
  examples, and the shared-spelling simulation is labelled as
  a simulation.
- `profiles/tok-qabp.json`, `testdata/sitelen-pona-*.png` —
  sitelen pona profile/chart/page generated from nasin-nanpa
  4.0.2 UCSUR (jan Itan, MIT); see `profiles/README.md`.
- `profiles/mn-mong.json`, `testdata/mongolian-page.png` —
  Mongolian column-slice profile/page generated from Noto
  Sans Mongolian (OFL-1.1); see `profiles/README.md`.
- Everything else is original code written for this project,
  informed by the public Tesseract / tesseract-wasm / gogosseract
  sources named above. No code was copied from them.

## Licence

Apache-2.0 (see [LICENSE](LICENSE)), following Tesseract and the
tessdata models. [NOTICE](NOTICE) credits the third-party material:
Tesseract/tessdata_fast (Apache-2.0, including the
`testdata/eng.traineddata`/`fas.traineddata` fixtures), the nasin-nanpa font
(jan Itan, MIT; glyph templates and sitelen test images derived
from it, font itself not redistributed), Noto Sans Mongolian
(OFL-1.1; Mongolian templates and test page derived from it,
font itself not redistributed), the public-domain Toki
Pona dictionary words, and Lexington's fixture page (MIT).
[docs/licence-audit.md](docs/licence-audit.md) is the pre-publication
audit: every file's provenance, the dependency audit (Go standard
library only), and consumer compatibility.
