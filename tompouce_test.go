package tompouce_test

import (
	"context"
	"errors"
	"image"
	"image/color"
	"image/png"
	"os"
	"strings"
	"sync"
	"testing"

	"github.com/LaPingvino/tompouce"
	"github.com/LaPingvino/tompouce/internal/score"
)

// The border must keep satisfying InQuire pdfread's OCR and
// ResolutionOCR shapes, so tompouce swaps in where ocrwasm sits.
// Declared locally: tompouce imports nothing outside the stdlib.
type pdfreadOCR interface {
	HOCR(ctx context.Context, img image.Image) (string, error)
}
type pdfreadResolutionOCR interface {
	pdfreadOCR
	HOCRAt(ctx context.Context, img image.Image, dpi float64) (string, error)
}

var (
	_ pdfreadOCR           = (*tompouce.OCR)(nil)
	_ pdfreadResolutionOCR = (*tompouce.OCR)(nil)
)

func fixture(t *testing.T) image.Image {
	t.Helper()
	f, err := os.Open("testdata/page.png")
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	img, err := png.Decode(f)
	if err != nil {
		t.Fatal(err)
	}
	return img
}

func TestBorderNonsenseHOCR(t *testing.T) {
	img := fixture(t)
	o := tompouce.New()
	defer o.Close(context.Background())
	hocr, err := o.HOCR(context.Background(), img)
	if err != nil {
		t.Fatal(err)
	}
	for _, want := range []string{"ocr_page", "bbox 0 0 850 1100", "ocr_line", "x_size", "ocrx_word", "x_wconf 0", "tompouce"} {
		if !strings.Contains(hocr, want) {
			t.Errorf("hOCR has no %q:\n%s", want, hocr)
		}
	}
	text, err := o.Text(context.Background(), img)
	if err != nil || text != "tompouce\n" {
		t.Errorf("Text = %q, %v; want the nonsense word", text, err)
	}
	// HOCRAt accepts a resolution and renders the same shape.
	if _, err := o.HOCRAt(context.Background(), img, 300); err != nil {
		t.Errorf("HOCRAt: %v", err)
	}
}

func TestReadPageRendersBorder(t *testing.T) {
	img := fixture(t)
	o := tompouce.New()
	page, err := o.Read(context.Background(), img, &tompouce.Options{DPI: 300})
	if err != nil {
		t.Fatal(err)
	}
	if page.Bounds != img.Bounds() || page.DPI != 300 || page.Language != "" {
		t.Errorf("page header = %v dpi %v lang %q", page.Bounds, page.DPI, page.Language)
	}
	hocr, err := o.HOCRAt(context.Background(), img, 300)
	if err != nil {
		t.Fatal(err)
	}
	if page.HOCR() != hocr {
		t.Errorf("Page.HOCR() and OCR.HOCRAt drifted:\n%s\nvs\n%s", page.HOCR(), hocr)
	}
	words := page.Words()
	if len(words) != 1 || words[0].Text != "tompouce" {
		t.Fatalf("words = %+v", words)
	}
	w := words[0]
	if w.Confidence != 0 || w.Alternatives != nil || w.Chars != nil {
		t.Errorf("baseline must claim nothing: conf %v alternatives %v chars %v",
			w.Confidence, w.Alternatives, w.Chars)
	}
	if !w.Box.In(page.Bounds) || w.Box.Empty() {
		t.Errorf("word box %v not inside page %v", w.Box, page.Bounds)
	}
	// The rendering round-trips: scoring it finds the word, with
	// structure intact.
	r := score.HOCR("tompouce", page.HOCR(), page.Bounds)
	if r.F1 != 1 || !r.Structure.Valid() {
		t.Errorf("round-trip score = %s", r)
	}
}

func TestReadOptions(t *testing.T) {
	img := fixture(t)
	o := tompouce.New()
	ctx := context.Background()

	if _, err := o.Read(ctx, img, &tompouce.Options{Segment: tompouce.SegmentMode(99)}); !errors.Is(err, tompouce.ErrInvalidOptions) {
		t.Errorf("invalid segment: err = %v", err)
	}
	if _, err := o.Read(ctx, img, &tompouce.Options{Languages: []string{""}}); !errors.Is(err, tompouce.ErrInvalidOptions) {
		t.Errorf("empty language: err = %v", err)
	}
	if _, err := o.Read(ctx, img, &tompouce.Options{Variables: map[string]string{"tessedit_pageseg_mode": "6"}}); !errors.Is(err, tompouce.ErrUnknownVariable) {
		t.Errorf("unknown variable: err = %v", err)
	}
	// Hint-like options are accepted and ignored by the baseline,
	// and the multi-language request is recorded on the page.
	page, err := o.Read(ctx, img, &tompouce.Options{
		Languages:    []string{"nld", "eng"},
		Alternatives: 5,
		Charset:      "abc",
		Lexicon:      []string{"INT.", "DAY"},
		Bias:         func(string, rune) float64 { return 0 },
		Segment:      tompouce.SegmentSingleBlock,
	})
	if err != nil {
		t.Fatal(err)
	}
	if page.Language != "nld+eng" {
		t.Errorf("page language = %q, want nld+eng", page.Language)
	}
}

func TestProgressStagesInOrder(t *testing.T) {
	var stages []tompouce.Stage
	_, err := tompouce.New().Read(context.Background(), fixture(t), &tompouce.Options{
		Progress: func(stage tompouce.Stage, done, total int) {
			stages = append(stages, stage)
			if done != total {
				t.Errorf("stage %v reported %d/%d", stage, done, total)
			}
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	want := []tompouce.Stage{tompouce.StagePreprocess, tompouce.StageLayout, tompouce.StageRecognise}
	if len(stages) != len(want) {
		t.Fatalf("stages = %v, want %v", stages, want)
	}
	for i := range want {
		if stages[i] != want[i] {
			t.Fatalf("stages = %v, want %v", stages, want)
		}
	}
}

func TestInfo(t *testing.T) {
	a := tompouce.New().Info()
	if a.Name != "tompouce" || a.Version != tompouce.Version || a.Language != "auto" || a.ModelHash != "" || a.Charset != nil {
		t.Errorf("default Info = %+v", a)
	}
	b := (&tompouce.OCR{Language: "nld", TrainingData: []byte("model-a")}).Info()
	c := (&tompouce.OCR{Language: "nld", TrainingData: []byte("model-b")}).Info()
	if b.Language != "nld" || b.ModelHash == "" || b.ModelHash == c.ModelHash {
		t.Errorf("model Info hashes: %q vs %q", b.ModelHash, c.ModelHash)
	}
}

func TestLayoutAndOrientation(t *testing.T) {
	img := fixture(t)
	o := tompouce.New()
	lines, err := o.Layout(context.Background(), img, nil)
	if err != nil {
		t.Fatal(err)
	}
	// 17 segments: scene numbers and dual-dialogue columns
	// split from their bands (layout_test.go pins the boxes).
	if len(lines) != 17 {
		t.Fatalf("layout lines %d, want 17", len(lines))
	}
	for _, l := range lines {
		if l.Words != nil || !l.Box.In(img.Bounds()) || l.Box.Empty() {
			t.Errorf("layout line = %+v", l)
		}
	}
	ori, err := o.DetectOrientation(context.Background(), img)
	if err != nil {
		t.Fatal(err)
	}
	if ori != (tompouce.Orientation{}) {
		t.Errorf("baseline orientation must be honest zero, got %+v", ori)
	}
}

func TestBlankAndBadImages(t *testing.T) {
	o := tompouce.New()
	ctx := context.Background()
	if _, err := o.Read(ctx, nil, nil); !errors.Is(err, tompouce.ErrNoImage) {
		t.Errorf("nil image: err = %v", err)
	}
	if _, err := o.HOCR(ctx, image.NewGray(image.Rectangle{})); !errors.Is(err, tompouce.ErrNoImage) {
		t.Errorf("empty image: err = %v", err)
	}
	blank := image.NewGray(image.Rect(0, 0, 100, 80))
	for y := 0; y < 80; y++ {
		for x := 0; x < 100; x++ {
			blank.SetGray(x, y, color.Gray{255})
		}
	}
	page, err := o.Read(ctx, blank, nil)
	if err != nil {
		t.Fatal(err)
	}
	if r := score.HOCR("tompouce", page.HOCR(), page.Bounds); !r.Structure.Valid() {
		t.Errorf("blank page structure: %s", r)
	}
	if lines, err := o.Layout(ctx, blank, nil); err != nil || lines != nil {
		t.Errorf("blank layout = %v, %v; want no lines", lines, err)
	}
}

func TestContextAndConcurrency(t *testing.T) {
	img := fixture(t)
	o := tompouce.New()
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err := o.Read(ctx, img, nil); !errors.Is(err, context.Canceled) {
		t.Errorf("cancelled Read: err = %v", err)
	}
	var wg sync.WaitGroup
	for i := 0; i < 8; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			if _, err := o.HOCR(context.Background(), img); err != nil {
				t.Error(err)
			}
		}()
	}
	wg.Wait()
}

// TestRatchet is the progress measurement. The floor may only rise
// as tracing lands: when a slice improves the score, raise
// baselineF1 (and lower baselineCER) to the new measured value in
// the same change, so a later regression fails here instead of
// slipping through. Structure must pass at every step — a reader
// downstream parses this shape whatever the words say.
//
// The expected transcript is the ocrwasm oracle's own text for this
// page (testdata/oracle.txt, provenance in README), not ground
// truth: the ratchet measures distance to the engine being traced.
func TestRatchet(t *testing.T) {
	const (
		// Layout + eng, measured 2026-12-28 greedy and
		// 2026-12-29 auto-dictionary beam (identical here): all 51
		// oracle words matched, 54 got (three scene numbers
		// the oracle dropped), 17 segment lines vs oracle 12.
		baselineF1  = 0.97
		baselineCER = 0.03
	)
	img := fixture(t)
	expected, err := os.ReadFile("testdata/oracle.txt")
	if err != nil {
		t.Fatal(err)
	}
	oracle, err := os.ReadFile("testdata/oracle.hocr")
	if err != nil {
		t.Fatal(err)
	}
	oracleScore := score.HOCR(string(expected), string(oracle), img.Bounds())
	t.Logf("oracle (ocrwasm/Tesseract 5.3.0) vs its own transcript: %s", oracleScore)
	if oracleScore.F1 < 0.95 || !oracleScore.Structure.Valid() {
		t.Errorf("oracle reference does not score near-perfect against itself: %s", oracleScore)
	}

	// The no-model nonsense baseline, logged for the record:
	// F1 0.000, CER 0.981, structure valid, 1 line.
	baseHOCR, err := tompouce.New().HOCR(context.Background(), img)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("tompouce nonsense baseline (no model) vs oracle transcript: %s",
		score.HOCR(string(expected), baseHOCR, img.Bounds()))

	eng, err := os.ReadFile("testdata/eng.traineddata")
	if err != nil {
		t.Fatal(err)
	}
	reader := &tompouce.OCR{Language: "en", TrainingData: eng}
	hocr, err := reader.HOCR(context.Background(), img)
	if err != nil {
		t.Fatal(err)
	}
	r := score.HOCR(string(expected), hocr, img.Bounds())
	t.Logf("tompouce layout+eng+auto-dictionary vs oracle transcript: %s", r)
	if !r.Structure.Valid() {
		t.Errorf("hOCR structure broken: %s", r)
	}
	if r.F1 < baselineF1 {
		t.Errorf("word F1 %.3f fell below ratchet floor %.3f", r.F1, baselineF1)
	}
	if r.CER > baselineCER {
		t.Errorf("CER %.3f rose above ratchet ceiling %.3f", r.CER, baselineCER)
	}
}

func TestRegionsAndEvidenceHonesty(t *testing.T) {
	img := fixture(t)
	page, err := tompouce.New().Read(context.Background(), img, nil)
	if err != nil {
		t.Fatal(err)
	}
	if len(page.Regions) != 1 || page.Regions[0].Kind != tompouce.RegionText || page.Regions[0].Order != 0 {
		t.Fatalf("regions = %+v", page.Regions)
	}
	if page.Graphics != nil || page.SkewKnown || page.Quality != (tompouce.Quality{}) {
		t.Errorf("page evidence must be zero/unmeasured: %+v", page)
	}
	lines := page.Lines()
	if len(lines) != 1 {
		t.Fatalf("Lines() = %d lines", len(lines))
	}
	l := lines[0]
	if l.Baseline != 0 || l.SkewKnown || l.Direction != tompouce.DirectionUnknown || l.CellWidth != 0 || l.Lang != "" {
		t.Errorf("line evidence must be zero/unknown: %+v", l)
	}
	w := l.Words[0]
	if w.Style != (tompouce.Style{}) || w.Rise != 0 || w.Ink != "" || w.Lang != "" || w.NoSpaceAfter {
		t.Errorf("word evidence must be zero/unknown: %+v", w)
	}
}

func TestLinesFlattenInReadingOrder(t *testing.T) {
	mk := func(order int, text string) tompouce.Region {
		return tompouce.Region{Kind: tompouce.RegionText, Order: order,
			Lines: []tompouce.Line{{Words: []tompouce.Word{{Text: text}}}}}
	}
	page := &tompouce.Page{Regions: []tompouce.Region{mk(2, "third"), mk(0, "first"), mk(1, "second")}}
	if got := page.Text(); got != "first\nsecond\nthird\n" {
		t.Errorf("reading order text = %q", got)
	}
	// NoSpaceAfter joins without a space.
	page.Regions[1].Lines[0].Words = []tompouce.Word{{Text: "hyphen-", NoSpaceAfter: true}, {Text: "ated"}}
	if got := page.Lines()[0].Words; len(got) != 2 {
		t.Errorf("words = %+v", got)
	}
	if got := page.Text(); got != "hyphen-ated\nsecond\nthird\n" {
		t.Errorf("joined text = %q", got)
	}
}

func TestUnitsHelpers(t *testing.T) {
	page := &tompouce.Page{Bounds: image.Rect(0, 0, 2550, 3300), DPI: 300}
	if page.Inches(300) != 1 || page.Points(300) != 72 {
		t.Errorf("300px at 300dpi = %v in, %v pt", page.Inches(300), page.Points(300))
	}
	x, y, w, h := page.RectInches(image.Rect(300, 600, 900, 1200))
	if x != 1 || y != 2 || w != 2 || h != 2 {
		t.Errorf("RectInches = %v %v %v %v", x, y, w, h)
	}
	unknown := &tompouce.Page{Bounds: page.Bounds}
	if unknown.Inches(300) != 0 || unknown.Points(300) != 0 {
		t.Errorf("unknown DPI must not guess a scale")
	}
}

func TestRegionRestrictedRead(t *testing.T) {
	img := fixture(t)
	o := tompouce.New()
	ctx := context.Background()
	region := image.Rect(100, 100, 700, 200)
	page, err := o.Read(ctx, img, &tompouce.Options{Region: region, DPI: 300})
	if err != nil {
		t.Fatal(err)
	}
	if page.Bounds != img.Bounds() {
		t.Errorf("page bounds = %v, want full image %v", page.Bounds, img.Bounds())
	}
	if box := page.Words()[0].Box; !box.In(region) {
		t.Errorf("word box %v not inside requested region %v (full-image coordinates)", box, region)
	}
	if _, err := o.Read(ctx, img, &tompouce.Options{Region: image.Rect(0, 0, 900, 200)}); !errors.Is(err, tompouce.ErrInvalidOptions) {
		t.Errorf("region outside image: err = %v", err)
	}
}

func TestModelCode(t *testing.T) {
	known := map[string]string{
		"en": "eng", "ar": "ara", "de": "deu", "eo": "epo", "es": "spa",
		"fr": "fra", "he": "heb", "hi": "hin", "id": "ind", "it": "ita",
		"ja": "jpn", "ko": "kor", "nl": "nld", "pt-BR": "por", "pt-PT": "por",
		"pt": "por", "ru": "rus", "zh-Hans": "chi_sim", "zh-Hant": "chi_tra",
		"af": "afr", "fa": "fas", "eng": "eng", "chi_sim": "chi_sim",
	}
	for tag, want := range known {
		if code, ok := tompouce.ModelCode(tag); !ok || code != want {
			t.Errorf("ModelCode(%q) = %q, %v; want %q, true", tag, code, ok, want)
		}
	}
	for _, tag := range []string{"tet", "tok", "xx", ""} {
		if code, ok := tompouce.ModelCode(tag); ok {
			t.Errorf("ModelCode(%q) = %q, true; want not-ok, never a silent fallback", tag, code)
		}
	}
}

func TestDetectAndCloseReuse(t *testing.T) {
	img := fixture(t)
	o := tompouce.New()
	ctx := context.Background()
	d, err := o.Detect(ctx, img)
	if err != nil || d != (tompouce.Detection{}) {
		t.Errorf("baseline Detect = %+v, %v; want honest zero", d, err)
	}
	if err := o.Close(ctx); err != nil {
		t.Fatal(err)
	}
	if err := o.Close(ctx); err != nil {
		t.Errorf("second Close: %v", err)
	}
	if _, err := o.Read(ctx, img, nil); err != nil {
		t.Errorf("Read after Close must reopen: %v", err)
	}
}

func TestAutoLanguageBestEffort(t *testing.T) {
	img := fixture(t)
	ctx := context.Background()
	for _, lang := range []string{"", "auto", "AUTO"} {
		page, err := (&tompouce.OCR{Language: lang}).Read(ctx, img, nil)
		if err != nil {
			t.Fatalf("Language %q: %v (unknown language is never an error)", lang, err)
		}
		if page.Language != "" {
			t.Errorf("Language %q: page language = %q, want unknown", lang, page.Language)
		}
		if len(page.Warnings) < 2 {
			t.Errorf("Language %q: warnings = %v, want baseline + undetected-language caveats", lang, page.Warnings)
		}
	}
	// An explicit language is recorded as used; an unsupported
	// one is still not an error, and its fallback plan is named
	// in the warnings.
	page, err := tompouce.New().Read(ctx, img, &tompouce.Options{Languages: []string{"tet"}})
	if err != nil {
		t.Fatal(err)
	}
	if page.Language != "tet" || len(page.Warnings) != 2 {
		t.Errorf("explicit tet: language %q warnings %v", page.Language, page.Warnings)
	}
	if !strings.Contains(page.Warnings[0], "nonsense baseline") {
		t.Errorf("baseline warning missing: %v", page.Warnings)
	}
	if len(page.Warnings) > 1 && !strings.Contains(page.Warnings[1], "script/Latin") {
		t.Errorf("fallback warning should name the plan: %v", page.Warnings)
	}
}

func TestScriptModelFallback(t *testing.T) {
	if code, ok := tompouce.ResolveModel("tet", "Latin"); !ok || code != "script/Latin" {
		t.Errorf("tet+Latin = %q, %v; want script/Latin", code, ok)
	}
	if code, ok := tompouce.ResolveModel("pt-BR", "Latin"); !ok || code != "por" {
		t.Errorf("pt-BR+Latin = %q, %v; language model must win", code, ok)
	}
	// The fallback table knows Tetum's script, so detection is
	// not needed for a best-effort model.
	if code, ok := tompouce.ResolveModel("tet", ""); !ok || code != "script/Latin" {
		t.Errorf("tet alone = %q, %v; want script/Latin from the fallback table", code, ok)
	}
	if _, ok := tompouce.ResolveModel("xx", ""); ok {
		t.Errorf("unknown tag with no script must report not-ok")
	}
	if code, ok := tompouce.ResolveModel("xx", "Latin"); !ok || code != "script/Latin" {
		t.Errorf("unknown tag + Latin = %q, %v; want script/Latin", code, ok)
	}
	if _, ok := tompouce.ResolveModel("mn-Mong", "Mongolian"); ok {
		t.Errorf("mn-Mong has no reader; best effort must not invent one")
	}
	if code, ok := tompouce.ScriptModelCode("cyrillic"); !ok || code != "script/Cyrillic" {
		t.Errorf("ScriptModelCode(cyrillic) = %q, %v", code, ok)
	}
	if code, ok := tompouce.ScriptModelCode("Korean"); !ok || code != "script/Hangul" {
		t.Errorf("ScriptModelCode(Korean) = %q, %v; want script/Hangul", code, ok)
	}
}

func TestFallbackTable(t *testing.T) {
	for _, tag := range []string{"tet", "tok", "io", "hi-Latn", "zh-Latn", "mn-Mong", "tok-Qabp"} {
		if _, ok := tompouce.LanguageFallback(tag); !ok {
			t.Errorf("no fallback entry for %q", tag)
		}
	}
	// iu/ht retired from the fallback table in 0.17.0: iku/hat
	// are real tessdata models, resolved as own models now.
	if code, ok := tompouce.ModelCode("iu"); !ok || code != "iku" {
		t.Errorf("ModelCode(iu) = %q, %v; want iku", code, ok)
	}
	if f, _ := tompouce.LanguageFallback("tok"); f.Charset == "" {
		t.Errorf("tok fallback should carry its 14-letter charset")
	}
	// Table invariants: no entry shadows a real language model,
	// every model named is a known language or script model, and
	// every script named resolves (except Mongolian, which has
	// no script model and says so with empty Models).
	for _, f := range tompouce.Fallbacks() {
		if _, ok := tompouce.ModelCode(f.Tag); ok {
			t.Errorf("fallback %q shadows a real language model", f.Tag)
		}
		if f.Note == "" {
			t.Errorf("fallback %q has no note", f.Tag)
		}
		for _, m := range f.Models {
			if _, ok := tompouce.ModelCode(m); ok {
				continue
			}
			if _, ok := tompouce.ScriptModelCode(m[len("script/"):]); len(m) > 7 && m[:7] == "script/" && ok {
				continue
			}
			t.Errorf("fallback %q names unknown model %q", f.Tag, m)
		}
		if len(f.Models) > 0 {
			if _, ok := tompouce.ScriptModelCode(f.Script); !ok {
				t.Errorf("fallback %q script %q does not resolve", f.Tag, f.Script)
			}
		}
	}
}

func TestHeuristicAndManualFallback(t *testing.T) {
	// Heuristics: a script subtag names the script to rely on.
	if f, ok := tompouce.HeuristicFallback("xx-Cyrl"); !ok || f.Script != "Cyrillic" ||
		len(f.Models) == 0 || f.Models[0] != "script/Cyrillic" {
		t.Errorf("xx-Cyrl heuristic = %+v, %v", f, ok)
	}
	if code, ok := tompouce.ResolveModel("yy-Latn", ""); !ok || code != "script/Latin" {
		t.Errorf("yy-Latn resolve = %q, %v; want script/Latin by heuristic", code, ok)
	}
	if _, ok := tompouce.HeuristicFallback("xx"); ok {
		t.Errorf("bare unknown tag gives heuristics nothing; want not-ok")
	}
	if f, ok := tompouce.HeuristicFallback("zz-Mong"); !ok || len(f.Models) != 0 {
		t.Errorf("zz-Mong heuristic = %+v, %v; want known script, no reader", f, ok)
	}
	// Manual configuration beats table and heuristics, per
	// reader and per read.
	o := &tompouce.OCR{Fallbacks: map[string]tompouce.Fallback{
		"tet": {Script: "Latin", Models: []string{"por"}, Note: "house choice"},
	}}
	if code, ok := o.ResolveModelFor("tet", ""); !ok || code != "por" {
		t.Errorf("manual tet = %q, %v; want por", code, ok)
	}
	img := fixture(t)
	page, err := o.Read(context.Background(), img, &tompouce.Options{
		Languages: []string{"tet"},
		Fallbacks: map[string]tompouce.Fallback{
			"tet": {Script: "Latin", Models: []string{"ind"}, Note: "this read only"},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	joined := strings.Join(page.Warnings, " ")
	if !strings.Contains(joined, "ind") || strings.Contains(joined, "por") {
		t.Errorf("per-read manual fallback should win in warnings: %v", page.Warnings)
	}
}

func TestCrop(t *testing.T) {
	img := fixture(t)
	crop := tompouce.Crop(img, image.Rect(100, 100, 700, 200))
	if crop.Bounds() != image.Rect(100, 100, 700, 200) {
		t.Errorf("crop bounds = %v, want full-page coordinates kept", crop.Bounds())
	}
	// Clamped to the image.
	crop = tompouce.Crop(img, image.Rect(-50, -50, 900, 200))
	if crop.Bounds() != image.Rect(0, 0, 850, 200) {
		t.Errorf("clamped crop bounds = %v", crop.Bounds())
	}
	if crop := tompouce.Crop(img, image.Rect(2000, 2000, 2100, 2100)); !crop.Bounds().Empty() {
		t.Errorf("no-overlap crop bounds = %v, want empty", crop.Bounds())
	}
	if crop := tompouce.Crop(nil, image.Rect(0, 0, 10, 10)); !crop.Bounds().Empty() {
		t.Errorf("nil crop bounds = %v, want empty", crop.Bounds())
	}
	// Music/formula kinds exist as classification evidence.
	if tompouce.RegionMusic.String() != "music" || tompouce.RegionFormula.String() != "formula" {
		t.Errorf("region kinds: %v %v", tompouce.RegionMusic, tompouce.RegionFormula)
	}
}
