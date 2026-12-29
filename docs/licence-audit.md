# Licence audit — tompouce, 2026-12-28

Pre-publication audit. Every file in the repository, provenance and
licence status; dependency audit; trace-derivative analysis;
consumer compatibility; licence decision.

## Decision: Apache-2.0

Joop, 2026-12-28: follow Tesseract / normal norms rather than
milfolhas's AGPL (which was because of its Java reference, Audiveris —
no equivalent here). "Apache is usually better than MIT patent-wise,
but can sometimes cause integration/compatibility issues because of
that. still, I think it works great here" and "compiling together
should not be an issue at all, they don't infect each other".

Apache-2.0 fits because:

- It follows the traced upstream: Tesseract and the tessdata /
  tessdata_fast models are Apache-2.0 (verified at source:
  github.com/tesseract-ocr/tessdata_fast is Apache-2.0; the eng
  fixture's sha256 `7d4322bd…` is the official file). One licence
  across engine trace + models keeps NOTICE handling simple for
  consumers embedding models.
- Patent grant + retaliation clause, which MIT lacks — relevant for
  an OCR engine reimplementation.
- NOTICE mechanism carries the third-party credits below in every
  redistribution, which is exactly the attribution shape this repo
  needs (model fixture, font templates).
- Permissive: no copyleft infection of consumers (below).

MIT (Akvarelo/fraxel/Lexington/InQuire norm) was the alternative;
rejected here only because Apache matches upstream and adds the
patent grant. No AGPL trigger exists: no copyleft reference code,
no copyleft data bundled.

## Consumer compatibility (the integration question)

- Lexington: MIT. InQuire: MIT. Accolade: MIT OR GPL-3.0-or-later,
  already bundles Apache-2.0 Material icons with its own LICENSING.md.
- An Apache-2.0 dependency in an MIT program: fine; the Apache
  component stays Apache, its LICENSE/NOTICE must be retained in
  redistributions (source or binary). It does not relicense the
  consumer. (Apache code cannot be relicensed *as* MIT, which is not
  what a dependency does.)
- Apache-2.0 + GPL-3.0: compatible (FSF position; one-way into
  GPLv3 combined works). Accolade's GPL option is unaffected.
- Conclusion: obligations are NOTICE/attribution bookkeeping in
  consumers that ship tompouce (and any embedded model), not a
  compatibility blocker. Consumer swap programme must add tompouce
  LICENSE/NOTICE to each consumer's third-party notices.

## Dependency audit

`go.mod`: module `github.com/LaPingvino/tompouce`, go 1.26.0, **no
require lines, no go.sum**. All imports are Go standard library
(bufio, bytes, compress/flate, context, crypto/sha256, embed,
encoding/*, errors, flag, fmt, html, image/*, io, math, math/bits,
os, regexp, sort, strconv, strings, sync, unicode,
unicode/utf8) plus tompouce's own internal packages. Build-time
tooling only (not shipped, not imported): python3 + Pillow +
fontTools in `profiles/generate_sitelen_pona.py`.

## Trace-derivative analysis

tompouce is a reimplementation ("trace") of Tesseract's LSTM engine:
traineddata container/DAWG/weights formats, VGSL spec, feature
extraction geometry/mapping, LSTM gate equations and CTC decoding
were read from the public Tesseract sources (Apache-2.0) and
re-expressed in original Go. Citations are in code headers
(`internal/traineddata/*.go`, `internal/lstm/*.go` name the upstream
files each format/equation came from) and README Provenance.
Audit grep found citation comments and format constants, no copied
code blocks; deviations from upstream are documented in code
(float path vs int8 accumulation, convolve border, resampling).
Format facts, constants and equations are functional/interoperability
information; even where expression might be argued derivative,
upstream is Apache-2.0 and tompouce is Apache-2.0, so the licence
chain is clean either way, with attribution in NOTICE.
Interface shape (`OCR{Language, TrainingData}`, HOCR/HOCRAt/Text/
Close) mirrors Lexington ocrwasm's API for swap-in compatibility —
Lexington is Joop's own MIT code; API shapes are not copied
expression in any case. hOCR output format is a public spec.

## Every file: provenance + licence

Original code/docs written for this project (Apache-2.0 under the
repo LICENSE), unless noted:

| file | provenance | licence |
|---|---|---|
| README.md | original; reader-facing text read end to end in audit | Apache-2.0 |
| docs/inquire.md | original consumer contract | Apache-2.0 |
| docs/licence-audit.md | this audit | Apache-2.0 |
| LICENSE, NOTICE | Apache-2.0 text + credits below | — |
| go.mod | stdlib only, no deps | Apache-2.0 |
| tompouce.go, page.go, lang.go, model.go, model_read.go, layout.go, dictionary.go, reference.go, sitelen.go, mongolian.go, columnslice.go | original | Apache-2.0 |
| cmd/tompouce/main.go | original | Apache-2.0 |
| internal/lstm/{features,infer,decode}.go | original; equations/format cited from Tesseract (Apache-2.0) | Apache-2.0 |
| internal/traineddata/{traineddata,weights,dawg}.go | original; formats cited from Tesseract (Apache-2.0) | Apache-2.0 |
| internal/score/score.go | original | Apache-2.0 |
| *_test.go (root, cmd none, internal/*, sitelen/reference/model/dictionary/layout) | original; example word lists in dictionary_test.go are a dozen labelled example words per language (facts), simulation labelled | Apache-2.0 |
| profiles/gen/main.go | original generator driver | Apache-2.0 |
| profiles/generate_sitelen_pona.py | original build-time script | Apache-2.0 |
| profiles/generate_mongolian.py | original build-time script | Apache-2.0 |
| profiles/mn-mong.json | 16×16 glyph templates sliced from shaped renderings in Noto Sans Mongolian (OFL-1.1) | templates derived from OFL font — credited in NOTICE; font not redistributed |
| profiles/README.md | original provenance doc | Apache-2.0 |
| profiles/tok-qabp.json | 16×16 glyph templates learned from a chart rendered with nasin-nanpa 4.0.2 UCSUR (jan Itan) + gloss words | templates derived from MIT font — MIT credit in NOTICE; words pu public domain / ku CC0 |
| profiles/tok-qabp-words.tsv | 148 word→UCSUR codepoint rows from font glyph names | facts; MIT font provenance, words public domain/CC0 |
| testdata/README.md | original provenance doc | Apache-2.0 |
| testdata/eng.traineddata | tessdata_fast eng model, byte-identical official file, sha256 7d4322bd… | **Apache-2.0 (tesseract-ocr/tessdata_fast)** — ship: tests/ratchet pin its hashes, self-contained clone; credited in NOTICE |
| testdata/fas.traineddata | tessdata_fast fas model, byte-identical official file, sha256 db1c0a91… | **Apache-2.0 (tesseract-ocr/tessdata_fast)** — ship: pins blank/RTL tests, self-contained clone; credited in NOTICE |
| testdata/fas-line1/2.png, ara-line/digits/page.png, por-page.png, epo-line.png, epo-diacritics.png (+ .txt) | our renders (PIL; DejaVu Sans/Serif, Noto Naskh Arabic — fonts not redistributed, only output) | original renders; provenance + hashes in testdata/README.md |
| testdata/page.png | copied unchanged from Lexington ocrwasm testdata (Joop's screenplay fixture, fictional ANNA/BRAM) | Lexington MIT, © Joop Kiefte — credited in NOTICE |
| testdata/oracle.hocr, oracle.txt | Tesseract 5.3.0 (via ocrwasm) output on page.png, generated 2026-12-28 | output/facts on own fixture; provenance in testdata/README.md |
| testdata/sitelen-pona-chart.png, sitelen-pona-page.png | rendered by generate_sitelen_pona.py from nasin-nanpa | derived from MIT font — credited in NOTICE |
| testdata/mongolian-page.png | rendered by generate_mongolian.py from Noto Sans Mongolian | derived from OFL-1.1 font — credited in NOTICE |

Not bundled, verified absent: no word lists (eo/tet/tok research
lists stay outside the repo, separable; dictionary code only, plus
the 148 sitelen gloss words above); sona Linku CC BY-SA usage
weights not bundled (uniform weights); no font file; no
gogosseract/wazero/tesseract-wasm code; no private material —
grep for personal paths/places/contacts found only Joop's name as
author of sitelen nimi (jan Mimoku) and project names
(Lexington/Accolade/InQuire/milfolhas), which Joop authorised
publishing; commit history author is Muĉjo <lapingvino@muse.ai>
(and mucjo@lapingvino.github.io on three commits).

## Third-party credits carried in NOTICE

- Tesseract OCR + tessdata_fast models — Apache-2.0.
- nasin-nanpa font (jan Itan) — MIT, full text in NOTICE
  (templates/chart/page derived from it; font not redistributed).
- Toki Pona pu dictionary — public domain (Sonja Lang); ku words
  CC0. No credit legally required; credited anyway.
- Lexington fixture page.png — MIT, © Joop Kiefte.

## Verdict

Clean. No blocker. Publish as Apache-2.0 with LICENSE + NOTICE,
eng fixture shipped (Apache-2.0, hash-pinned tests), nothing
dropped or scrubbed beyond updating README's licence section.
