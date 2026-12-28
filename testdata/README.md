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
