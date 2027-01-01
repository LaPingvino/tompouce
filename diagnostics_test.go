package tompouce_test

import (
	"context"
	"image"
	"image/color"
	"math"
	"os"
	"strings"
	"sync"
	"testing"

	"github.com/LaPingvino/tompouce"
)

func engPage(t *testing.T, opts *tompouce.Options) (*tompouce.Page, image.Image) {
	t.Helper()
	model, err := os.ReadFile("testdata/eng.traineddata")
	if err != nil {
		t.Fatal(err)
	}
	f, err := os.Open("testdata/page.png")
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	img, _, err := image.Decode(f)
	if err != nil {
		t.Fatal(err)
	}
	ocr := &tompouce.OCR{Language: "en", TrainingData: model}
	page, err := ocr.Read(context.Background(), img, opts)
	if err != nil {
		t.Fatal(err)
	}
	return page, img
}

// Diagnostics off by default, on when asked, and the
// reading does not change either way.
func TestDiagnosticsOptIn(t *testing.T) {
	plain, _ := engPage(t, nil)
	if plain.Diagnostics != nil {
		t.Error("diagnostics filled without being asked")
	}
	if plain.Quality.Contrast == 0 || plain.Quality.Sharpness == 0 {
		t.Errorf("quality unfilled on model read: %+v", plain.Quality)
	}
	page, _ := engPage(t, &tompouce.Options{Diagnostics: true})
	d := page.Diagnostics
	if d == nil {
		t.Fatal("diagnostics asked, none filled")
	}
	if page.Text() != plain.Text() {
		t.Error("diagnostics changed the reading")
	}
	if d.Decoder.Mode != "beam" || !d.Decoder.AutoDictionary || d.Decoder.DictionaryWords == 0 {
		t.Errorf("decoder diag %+v", d.Decoder)
	}
	if d.Model.Hash == "" || d.Model.InputHeight != 36 || d.Model.XScale != 3 || d.Model.OutputClasses != 111 {
		t.Errorf("model diag %+v", d.Model)
	}
	if d.Ink.Paper != 255 || d.Ink.Core != 0 || d.Ink.Contrast != 255 || d.Ink.InkPixels == 0 {
		t.Errorf("ink diag %+v", d.Ink)
	}
	if d.Layout.TypicalBandHeight == 0 || len(d.Layout.Bands) == 0 || d.Layout.Segments != len(d.Lines) {
		t.Errorf("layout diag %+v lines %d", d.Layout, len(d.Lines))
	}
	if d.Timings.Total == 0 || d.Timings.Recognise == 0 || d.Timings.Workers == 0 {
		t.Errorf("timings %+v", d.Timings)
	}
	for _, ln := range d.Lines {
		if ln.Box.Empty() || ln.Band.Empty() || ln.Crop.Empty() {
			t.Errorf("line diag boxes %+v", ln)
		}
		if ln.Tensor.Width == 0 || ln.Tensor.Height != 36 || ln.Tensor.Timesteps == 0 {
			t.Errorf("line tensor %+v", ln.Tensor)
		}
		if ln.Failed {
			t.Errorf("fixture line failed: %+v", ln)
		}
	}
	if len(d.Failed) != 0 {
		t.Errorf("failed %v", d.Failed)
	}
	t.Logf("quality %+v ink %+v", page.Quality, d.Ink)
}

// Word raw confidence is mean char confidence, and
// Word.Confidence is its calibration — documented semantics,
// pinned.
func TestWordConfidenceIsMeanChar(t *testing.T) {
	page, _ := engPage(t, nil)
	checked := 0
	for _, w := range page.Words() {
		if len(w.Chars) == 0 {
			continue
		}
		mean := 0.0
		for _, c := range w.Chars {
			mean += c.Confidence
		}
		mean /= float64(len(w.Chars))
		if math.Abs(mean-w.RawConfidence) > 1e-9 {
			t.Errorf("word %q raw confidence %v, mean char %v", w.Text, w.RawConfidence, mean)
		}
		if math.Abs(tompouce.CalibrateConfidence(mean)-w.Confidence) > 1e-9 {
			t.Errorf("word %q confidence %v, calibrated %v", w.Text, w.Confidence, tompouce.CalibrateConfidence(mean))
		}
		checked++
	}
	if checked == 0 {
		t.Fatal("no words with chars")
	}
}

// Trace events arrive, serialised, with the documented
// kinds; setting Trace fills Diagnostics too.
func TestTraceEvents(t *testing.T) {
	var mu sync.Mutex
	var kinds []string
	inCallback := false
	page, _ := engPage(t, &tompouce.Options{Trace: func(ev tompouce.TraceEvent) {
		mu.Lock()
		defer mu.Unlock()
		if inCallback {
			t.Error("trace callbacks concurrent")
		}
		inCallback = true
		kinds = append(kinds, ev.Kind)
		inCallback = false
	}})
	if page.Diagnostics == nil {
		t.Error("Trace set but Diagnostics nil")
	}
	joined := strings.Join(kinds, " ")
	for _, want := range []string{"read-start", "deskew", "layout", "line-recognised", "read-done"} {
		if !strings.Contains(joined, want) {
			t.Errorf("trace missing %q: %s", want, joined)
		}
	}
	if kinds[0] != "read-start" || kinds[len(kinds)-1] != "read-done" {
		t.Errorf("trace order %v", kinds)
	}
}

// Rejected ink carries reasons: a speck band and a solid
// band on a synthetic page.
func TestDiagnosticsRejectedInk(t *testing.T) {
	img := image.NewGray(image.Rect(0, 0, 400, 300))
	for y := 0; y < 300; y++ {
		for x := 0; x < 400; x++ {
			img.SetGray(x, y, color.Gray{255})
		}
	}
	block := func(x0, y0, x1, y1 int) {
		for y := y0; y < y1; y++ {
			for x := x0; x < x1; x++ {
				img.SetGray(x, y, color.Gray{0})
			}
		}
	}
	block(10, 10, 200, 30)    // text line
	block(10, 60, 200, 80)    // text line
	block(10, 110, 390, 130)  // solid rule across the width
	block(300, 200, 302, 201) // 2px speck band
	model, err := os.ReadFile("testdata/eng.traineddata")
	if err != nil {
		t.Fatal(err)
	}
	ocr := &tompouce.OCR{Language: "en", TrainingData: model}
	page, err := ocr.Read(context.Background(), img, &tompouce.Options{Diagnostics: true})
	if err != nil {
		t.Fatal(err)
	}
	reasons := map[string]bool{}
	for _, rj := range page.Diagnostics.Layout.Rejected {
		reasons[rj.Reason] = true
	}
	if !reasons["solid-band"] {
		t.Errorf("solid band not rejected with reason: %+v", page.Diagnostics.Layout.Rejected)
	}
	// The speck may die as spot removal instead of a band;
	// either way it is counted somewhere, never silent.
	if !reasons["speck-band"] && !reasons["spot-segment"] && page.Diagnostics.Ink.SpotPixels == 0 && page.Diagnostics.Ink.SpecksRemoved == 0 {
		t.Errorf("speck vanished silently: rejected %+v ink %+v", page.Diagnostics.Layout.Rejected, page.Diagnostics.Ink)
	}
}

// Baseline diagnostics: mode named, ink measured, quality
// filled, no model claimed.
func TestDiagnosticsBaseline(t *testing.T) {
	_, img := engPage(t, nil)
	page, err := tompouce.New().Read(context.Background(), img, &tompouce.Options{Diagnostics: true})
	if err != nil {
		t.Fatal(err)
	}
	d := page.Diagnostics
	if d == nil || d.Decoder.Mode != "baseline" || d.Model.Hash != "" {
		t.Fatalf("baseline diag %+v", d)
	}
	if d.Ink.Paper != 255 || page.Quality.Contrast != 1 {
		t.Errorf("baseline ink/quality %+v %+v", d.Ink, page.Quality)
	}
}
