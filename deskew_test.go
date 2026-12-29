package tompouce_test

// Deskew measured on the fixture page rotated/warped in
// code (deterministic, no binary fixtures): global shear
// correction, local strip warp for a page whose angle varies
// down its height (bound-book shape), opt-out, and a clean
// page left alone. Floors sit under measured values.

import (
	"context"
	"image"
	"math"
	"os"
	"strings"
	"testing"

	"github.com/LaPingvino/tompouce"
	"github.com/LaPingvino/tompouce/internal/score"
)

func deskewReader(t *testing.T) (*tompouce.OCR, []byte) {
	t.Helper()
	eng, err := os.ReadFile("testdata/eng.traineddata")
	if err != nil {
		t.Fatal(err)
	}
	expected, err := os.ReadFile("testdata/oracle.txt")
	if err != nil {
		t.Fatal(err)
	}
	return &tompouce.OCR{Language: "en", TrainingData: eng}, expected
}

func readScore(t *testing.T, reader *tompouce.OCR, img image.Image, opts *tompouce.Options, expected []byte) (*tompouce.Page, score.Report) {
	t.Helper()
	page, err := reader.Read(context.Background(), img, opts)
	if err != nil {
		t.Fatal(err)
	}
	return page, score.HOCR(string(expected), page.HOCR(), img.Bounds())
}

// curved warps the page so skew varies linearly from topDeg
// at the top to bottomDeg at the bottom: dest(x,y) samples
// source at y - tan(deg(y))*(x-cx), so ink lines slope by
// deg(y). Bilinear, white fill.
func curved(src *image.Gray, topDeg, bottomDeg float64) *image.Gray {
	b := src.Bounds()
	w, h := b.Dx(), b.Dy()
	out := image.NewGray(b)
	cx := float64(w) / 2
	for y := 0; y < h; y++ {
		deg := topDeg + (bottomDeg-topDeg)*float64(y)/float64(h-1)
		tan := math.Tan(deg * math.Pi / 180)
		for x := 0; x < w; x++ {
			sy := float64(y) - tan*(float64(x)-cx)
			v := 255.0
			if sy >= 0 && sy < float64(h-1) {
				y0 := int(sy)
				f := sy - float64(y0)
				v = float64(src.GrayAt(x, y0).Y)*(1-f) + float64(src.GrayAt(x, y0+1).Y)*f
			}
			out.Pix[y*out.Stride+x] = uint8(math.Round(v))
		}
	}
	return out
}

func TestDeskewSyntheticPages(t *testing.T) {
	reader, expected := deskewReader(t)
	src := greyFixture(t)
	cases := []struct {
		name    string
		img     *image.Gray
		wantDeg float64
		floorF1 float64
	}{
		{"skew1", skew(src, 1), 1, 0.94},
		{"skew2", skew(src, 2), 2, 0.92},
		{"skew3", skew(src, 3), 3, 0.90},
		{"skew-2", skew(src, -2), -2, 0.92},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			page, r := readScore(t, reader, c.img, nil, expected)
			t.Logf("%s: %s skew=%.2f known=%v warnings=%v", c.name, r, page.Skew, page.SkewKnown, page.Warnings)
			if !page.SkewKnown || math.Abs(page.Skew-c.wantDeg) > 0.35 {
				t.Errorf("page skew %.2f known=%v, want ~%.1f", page.Skew, page.SkewKnown, c.wantDeg)
			}
			if r.F1 < c.floorF1 {
				t.Errorf("word F1 %.3f below floor %.3f", r.F1, c.floorF1)
			}
			if !strings.Contains(strings.Join(page.Warnings, " | "), "deskewed") {
				t.Errorf("warnings do not name deskew: %v", page.Warnings)
			}
			for _, w := range page.Words() {
				if !w.Box.In(c.img.Bounds()) {
					t.Errorf("word %q box %v outside page (mapping back broken)", w.Text, w.Box)
				}
			}
			for _, ln := range page.Lines() {
				if !ln.SkewKnown {
					t.Errorf("line %v skew unknown", ln.Box)
				}
			}
		})
	}
}

func TestDeskewOptOutAndClean(t *testing.T) {
	reader, expected := deskewReader(t)
	src := greyFixture(t)
	// Opt-out: measured and reported, not corrected, and the
	// 2-degree page reads materially worse than corrected.
	page, r := readScore(t, reader, skew(src, 2), &tompouce.Options{NoDeskew: true}, expected)
	t.Logf("opt-out skew2: %s skew=%.2f warnings=%v", r, page.Skew, page.Warnings)
	if !page.SkewKnown || math.Abs(page.Skew-2) > 0.35 {
		t.Errorf("opt-out skew %.2f known=%v, want measured ~2", page.Skew, page.SkewKnown)
	}
	if !strings.Contains(strings.Join(page.Warnings, " | "), "not corrected") {
		t.Errorf("opt-out warnings %v, want not-corrected named", page.Warnings)
	}
	if r.F1 > 0.80 {
		t.Errorf("opt-out F1 %.3f unexpectedly high; correction may not be off", r.F1)
	}
	// Clean page: measured near level, no correction applied,
	// reading unchanged.
	page, r = readScore(t, reader, cloneGrey(src), nil, expected)
	t.Logf("clean: %s skew=%.2f warnings=%v", r, page.Skew, page.Warnings)
	if !page.SkewKnown || math.Abs(page.Skew) > 0.2 {
		t.Errorf("clean skew %.2f known=%v, want ~0 measured", page.Skew, page.SkewKnown)
	}
	if strings.Contains(strings.Join(page.Warnings, " | "), "deskewed") {
		t.Errorf("clean page was deskewed: %v", page.Warnings)
	}
	if r.F1 < 0.97 {
		t.Errorf("clean F1 %.3f below 0.97", r.F1)
	}
}

func TestDeskewLocalCurved(t *testing.T) {
	reader, expected := deskewReader(t)
	src := greyFixture(t)
	img := curved(src, -2.5, 2.5)
	page, r := readScore(t, reader, img, nil, expected)
	t.Logf("curved -2.5..+2.5: %s skew=%.2f warnings=%v", r, page.Skew, page.Warnings)
	if !strings.Contains(strings.Join(page.Warnings, " | "), "deskewed locally") {
		t.Errorf("curved warnings %v, want local deskew named", page.Warnings)
	}
	if r.F1 < 0.88 {
		t.Errorf("curved F1 %.3f below floor 0.88", r.F1)
	}
	// Line skew evidence varies down the page.
	lines := page.Lines()
	if len(lines) < 4 {
		t.Fatalf("curved lines %d, want the page's lines", len(lines))
	}
	first, last := lines[0].Skew, lines[len(lines)-1].Skew
	if !(first < last-0.5) {
		t.Errorf("line skews first %.2f last %.2f, want angle rising down page", first, last)
	}
	// Global-only comparison: opt out of local by reading
	// with NoDeskew is the uncorrected floor; local must beat
	// it clearly.
	_, rOff := readScore(t, reader, img, &tompouce.Options{NoDeskew: true}, expected)
	t.Logf("curved uncorrected: %s", rOff)
	if r.F1 <= rOff.F1 {
		t.Errorf("local deskew F1 %.3f did not beat uncorrected %.3f", r.F1, rOff.F1)
	}
}

func TestDeskewLayout(t *testing.T) {
	reader, _ := deskewReader(t)
	src := greyFixture(t)
	lines, err := reader.Layout(context.Background(), skew(src, 2), nil)
	if err != nil {
		t.Fatal(err)
	}
	if len(lines) < 15 {
		t.Errorf("skewed layout lines %d, want ~17 segments", len(lines))
	}
	for _, ln := range lines {
		if !ln.SkewKnown || math.Abs(ln.Skew-2) > 0.4 {
			t.Errorf("layout line skew %.2f known=%v, want ~2", ln.Skew, ln.SkewKnown)
		}
		if !ln.Box.In(src.Bounds()) {
			t.Errorf("layout line box %v outside page", ln.Box)
		}
	}
}
