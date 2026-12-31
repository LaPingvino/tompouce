# Testdata provenance

- `page.png` — copied unchanged from Lexington's
  `ocrwasm/testdata/page.png` (850x1100 screenplay page, same
  project family). sha256
  `b72dbf9452dce4e3c1cdd01c7b3530493778bc6f1f26136e4bc486bb1b5d7a18`,
  identical to the source.
- `oracle.hocr`, `oracle.txt` — output of the actual ocrwasm oracle
  (Tesseract 5.3.0 via gogosseract/wazero, embedded English
  tessdata_fast model) run on `page.png` on 2026-12-28 with a
  temporary program against the Lexington module; Lexington itself
  was not modified. This is oracle output, not ground truth: the
  ratchet measures tompouce's distance to the engine it traces.
  sha256 `8bb7391bbee33a47fecfd6521de2fbfb5d69a2c8586653beeeb5207b10b43d8d`
  (hOCR) and `2b03e5247deee2c5e87a646ea74f47ab66fc4efa14e6c467ff80307b6d9e06b2`
  (text).
- `eng.traineddata` — English tessdata_fast model (Apache-2.0,
  version component `4.00.00alpha:eng:synth20170629`), copied
  unchanged from Lexington's `ocrwasm/eng.traineddata` on
  2026-12-28 for the traineddata-parsing slice; byte-identical
  to the system copy at
  `/usr/share/tesseract-ocr/5/tessdata/eng.traineddata`. Copied
  in (4.1 MB) so the parser tests are self-contained and pin
  exact component offsets/sizes/hashes; test fixture only, not
  embedded in the package. sha256
  `7d4322bd2a7749724879683fc3912cb542f19906c83bcc1a52132556427170b2`.
- `fas.traineddata` — Persian tessdata_fast model (Apache-2.0,
  version component `4.00.00alpha:fas:synth20170629` plus
  network spec), downloaded 2026-12-28 from
  https://raw.githubusercontent.com/tesseract-ocr/tessdata_fast/main/fas.traineddata
  (licence verified at source: upstream README "All data in the
  repository are licensed under the Apache-2.0 License").
  431,500 bytes, sha256
  `db1c0a91208aff00d3cf1ed2c1d23f76419afd5f024688b4f71adc3f2ce4a505`.
  Committed because it is the only fixture with different
  anatomy: identity recoder (code range 95 = unichar count),
  CTC blank = network nullChar 2 (Broken's code), Lfx128,
  RTL visual-order emission — it pins the blank/RTL regression
  tests. Test fixture only, not embedded.
- `fas-line1.png`, `fas-line2.png`, `por-page.png`,
  `epo-line.png`, `epo-diacritics.png` (+ `.txt` expected
  read-backs) — our own renders (PIL, 2026-12-28): DejaVu
  Sans/Serif 48px (por/epo, wide 160px margins / page-like;
  tight crops gain spurious edge punctuation), Noto Naskh
  Arabic Regular 56px with RTL shaping (fas). Fonts are not
  redistributed, only rendered output. Intended texts:
  fas-line1 `سلام دنیا`, fas-line2 `امروز هوا خوب است و ما به
  شهر می‌رویم.` (read-back pins initial ا→آ model error),
  por-page `O coração da cidade bate depressa. / Amanhã o pão
  e o café chegam cedo.`, epo-line `La rapida bruna vulpo
  saltas super la pigra hundo.`, epo-diacritics `Ĉiu ĵaŭdo la
  eĥo ŝanĝas la ĥoron kaj la ĝardenon.` (read-back pins ĥ→h
  model confusion, both fonts tried). sha256: fas-line1
  `99d7ac438e4ce22ab70d647f90a4eec270c468f15e9f7d871347a02a5af2b85d`,
  fas-line2
  `7f44e8273164ca6d739a94cb4fe524ddf246119c8a6eb772bda2cf766712535a`,
  por-page
  `9e77d5ddb0962b9489fcaed2774dfdd5efb92a796069eb49bc666ce38d9c89e6`,
  epo-line
  `b015a6d69f6ccebc9ab7c27c1b0709254fba747b31050617402207eea7439a37`,
  epo-diacritics
  `f93d8cedbdd687eabe6f803878fc103ad8b9281eb3fe0464b6d842c88c6a549d`.
- por/epo models are recipe-only (1.98 MB / 4.73 MB, anatomy
  duplicates eng; 91% of epo is its dictionary dawg). To run
  their tests, fetch into this directory (tests skip when
  absent) and verify sha256:
  - `por.traineddata` (1,982,756 B)
    https://raw.githubusercontent.com/tesseract-ocr/tessdata_fast/main/por.traineddata
    sha256 `c4932b937207a9514b7514d518b931a99938c02a28a5a5a553f8599ed58b7deb`
  - `epo.traineddata` (4,728,393 B)
    https://raw.githubusercontent.com/tesseract-ocr/tessdata_fast/main/epo.traineddata
    sha256 `71181a6a07af3812aeedfa1aa993623424f4b8a6aac3e271b36ec11774e674d9`
  Both Apache-2.0, same source/licence as fas above; both read
  their fixture lines exact (epo-diacritics ĥ→h as noted).
- `ara-line.png`, `ara-digits.png`, `ara-page.png` (+ `.txt`) —
  our renders (PIL + libraqm RTL shaping, Noto Naskh Arabic,
  wide margins; ara-page 3 lines right-aligned), intended
  `اليوم هو يوم جديد والشمس مشرقة في المدينة.` /
  `في سنة 2001 كتب بيت العدل الأعظم رسالة رضوان.` / page as
  in `ara-page.txt` with المدينة. Read-backs pin ن→ئ and the
  bidi digit run (2001 stays 2001). ara model recipe-only:
  `ara.traineddata` (1,432,056 B, Apache-2.0, same source)
  https://raw.githubusercontent.com/tesseract-ocr/tessdata_fast/main/ara.traineddata
  sha256 `e3206d3dc87fd50c24a0fb9f01838615911d25168f4e64415244b67d2bb3e729`.
  Anatomy: identity recoder like fas (85 codes, blank/nullChar
  2), but input height 48, Lfys64/Lfx192. Charset gaps: no ،,
  no tatweel/kashida, no ZWNJ, Arabic-Indic digits except ٠١ —
  expect ؛/ء for ، and garbled eastern-digit dates on real
  holywritings pages (measured 2026-12-29 on Ridván 2001 p.1:
  26 lines, 350 words, mean confidence 95.0, most words exact).
  ara PNG sha256: ara-line
  `dbb98475ab35561fa957cfa2aa8c33bfab55f31ceb01d0feab8d24ab3ae8ab0c`,
  ara-digits
  `3ef71dc44c03c7806882df541d374035db913caccaea98b8b0d4f316d1a37fa3`,
  ara-page
  `576d72cd08bbf6cc4b8e1dec32a35aee26048727d8e17c34ec4e0a8f6a80ba55`.
- `mongolian-page.png` — our render (PIL + HarfBuzz shaping,
  Noto Sans Mongolian Regular 2.001 OFL-1.1, font not
  redistributed; `profiles/generate_mongolian.py`): vertical
  columns ᠮᠣᠩᠭᠣᠯ ᠪᠢᠴᠢᠭ / ᠰᠠᠶᠢᠨ ᠪᠠᠶᠢᠨᠠ ᠤᠤ / ᠨᠠᠷᠠ ᠰᠠᠷᠠ plus an
  unknown X mark. Read back exact except ᠤᠤ as ᠣᠣ (o/u share
  a glyph; canonical o, alternative on the char).
- `eng-best.traineddata` is recipe-only (15,400,601 B,
  Apache-2.0, tessdata_best — licence verified at source
  2026-12-31: "All data in the repository are licensed under
  the Apache-2.0 License"). Fetch into this directory (test
  skips when absent) and verify sha256:
  https://raw.githubusercontent.com/tesseract-ocr/tessdata_best/main/eng.traineddata
  sha256 `8280aed0782fe27257a68ea10fe7ef324ca0f8d85bd2fd145d1c2b560bcb66ba`.
  Anatomy: training-state nodes, float64 matrices, Lfys64/
  Lfx512 — the retry-model fixture (0.23.0).
