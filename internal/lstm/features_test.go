package lstm_test

import (
	"image"
	"image/color"
	"image/png"
	"math"
	"os"
	"testing"

	"github.com/LaPingvino/tompouce/internal/lstm"
)

func grey(w, h int, v uint8) *image.Gray {
	img := image.NewGray(image.Rect(0, 0, w, h))
	for i := range img.Pix {
		img.Pix[i] = v
	}
	return img
}

// Geometry: uniform scale to height 36, width rounded, scale
// factor recorded. Dimensions are exact assertions — a wrong
// rounding mode or a swapped axis fails here.
func TestExtractGeometry(t *testing.T) {
	cases := []struct {
		w, h      int
		wantWidth int
		wantScale float64
	}{
		{360, 36, 360, 1},      // already line height
		{720, 72, 360, 0.5},    // downscale
		{180, 18, 360, 2},      // upscale
		{100, 30, 120, 1.2},    // 100*36/30
		{25, 24, 38, 1.5},      // 37.5 rounds to 38 (half away from zero)
		{3600, 10, 12960, 3.6}, // wide/short extreme
		{30, 360, 3, 0.1},      // tall/narrow: width exactly min_width
	}
	for _, c := range cases {
		tn, err := lstm.ExtractEngLine(grey(c.w, c.h, 255))
		if err != nil {
			t.Errorf("%dx%d: %v", c.w, c.h, err)
			continue
		}
		if tn.Height != 36 || tn.Width != c.wantWidth || tn.Depth != 1 {
			t.Errorf("%dx%d: tensor %dx%dx%d, want %dx36x1", c.w, c.h, tn.Width, tn.Height, tn.Depth, c.wantWidth)
		}
		if math.Abs(tn.Scale-c.wantScale) > 1e-12 {
			t.Errorf("%dx%d: scale %v, want %v", c.w, c.h, tn.Scale, c.wantScale)
		}
		if len(tn.Data) != tn.Width*36 || tn.XScale != 3 ||
			tn.SourceWidth != c.w || tn.SourceHeight != c.h {
			t.Errorf("%dx%d: data %d xscale %d source %dx%d", c.w, c.h, len(tn.Data), tn.XScale, tn.SourceWidth, tn.SourceHeight)
		}
	}
}

// Blank lines: no middle-row extrema, so black/white default
// through ile to 1/256, contrast 127.5. White maps to +127,
// black to -127, uniform mid grey near 0.
func TestExtractBlank(t *testing.T) {
	white, err := lstm.ExtractEngLine(grey(360, 36, 255))
	if err != nil {
		t.Fatal(err)
	}
	if white.Black != 1 || white.White != 256 || white.Contrast != 127.5 {
		t.Errorf("blank white black/white/contrast %v/%v/%v, want 1/256/127.5",
			white.Black, white.White, white.Contrast)
	}
	for i, v := range white.Data {
		if v != 127 {
			t.Fatalf("blank white data[%d]=%d, want 127", i, v)
		}
	}
	black, err := lstm.ExtractEngLine(grey(360, 36, 0))
	if err != nil {
		t.Fatal(err)
	}
	for i, v := range black.Data {
		if v != -127 {
			t.Fatalf("blank black data[%d]=%d, want -127", i, v)
		}
	}
	mid, err := lstm.ExtractEngLine(grey(360, 36, 128))
	if err != nil {
		t.Fatal(err)
	}
	if v := mid.At(0, 0); v < -2 || v > 2 {
		t.Errorf("uniform 128 maps to %d, want near 0", v)
	}
}

// Value mapping with real extrema: a line whose middle row
// alternates black/white strokes gives black/white points at
// the stroke values (through ile), strokes map to -127/+127,
// and every value stays in [-127,127].
func TestExtractValues(t *testing.T) {
	img := grey(360, 36, 255)
	for x := 0; x < 360; x += 20 {
		for y := 0; y < 36; y++ {
			for dx := 0; dx < 8; dx++ {
				img.SetGray(x+dx, y, color.Gray{0})
			}
		}
	}
	tn, err := lstm.ExtractEngLine(img)
	if err != nil {
		t.Fatal(err)
	}
	// 18 black strokes: minima all 0, ile(0.25) target 4.5 in
	// bucket 0 of 18 -> 1-(18-4.5)/18 = 0.25. Maxima all 255
	// similarly -> 256-(18-13.5)/18 = 255.75.
	if math.Abs(tn.Black-0.25) > 1e-9 || math.Abs(tn.White-255.75) > 1e-9 {
		t.Errorf("black/white %v/%v, want 0.25/255.75", tn.Black, tn.White)
	}
	if v := tn.At(4, 18); v != -127 {
		t.Errorf("black stroke maps to %d, want -127", v)
	}
	if v := tn.At(14, 18); v != 127 {
		t.Errorf("white gap maps to %d, want 127", v)
	}
	for i, v := range tn.Data {
		if v < -127 || v > 127 {
			t.Fatalf("data[%d]=%d outside [-127,127]", i, v)
		}
	}
	if got := tn.FloatAt(14, 18); got != 1 {
		t.Errorf("FloatAt white %v, want 1", got)
	}
}

// Colour and alpha: red luminance 0.299*255, transparent over
// white is white.
func TestExtractColourAlpha(t *testing.T) {
	red := image.NewRGBA(image.Rect(0, 0, 360, 36))
	for y := 0; y < 36; y++ {
		for x := 0; x < 360; x++ {
			red.Set(x, y, color.RGBA{255, 0, 0, 255})
		}
	}
	tn, err := lstm.ExtractEngLine(red)
	if err != nil {
		t.Fatal(err)
	}
	// grey 76.245, blank defaults black 1 white 256:
	// round(128*((76.245-1)/127.5-1)) = round(-52.4) = -52.
	if v := tn.At(0, 0); v != -52 {
		t.Errorf("red maps to %d, want -52 (299/587/114 luminance)", v)
	}
	clear := image.NewRGBA(image.Rect(0, 0, 360, 36)) // all transparent
	tn, err = lstm.ExtractEngLine(clear)
	if err != nil {
		t.Fatal(err)
	}
	if v := tn.At(0, 0); v != 127 {
		t.Errorf("transparent maps to %d, want 127 (composited over white)", v)
	}
}

func TestExtractErrors(t *testing.T) {
	if _, err := lstm.ExtractEngLine(nil); err == nil {
		t.Error("nil image: no error")
	}
	if _, err := lstm.ExtractEngLine(image.NewGray(image.Rectangle{})); err == nil {
		t.Error("empty image: no error")
	}
	// 10x360 scales to width 1 < min_width 3.
	if _, err := lstm.ExtractEngLine(grey(10, 360, 255)); err == nil {
		t.Error("too narrow after scaling: no error")
	}
	if _, err := lstm.ExtractLine(grey(360, 36, 255), 0, 3); err == nil {
		t.Error("height 0: no error")
	}
	if _, err := lstm.ExtractLine(grey(360, 36, 255), 36, 0); err == nil {
		t.Error("x-scale 0: no error")
	}
}

// Fixture smoke: crop the oracle's line_1_3 box
// (155,151)-(640,165) from page.png and extract. No accuracy
// claim — geometry, range, and ink presence only.
func TestExtractFixtureLine(t *testing.T) {
	f, err := os.Open("../../testdata/page.png")
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	page, err := png.Decode(f)
	if err != nil {
		t.Fatal(err)
	}
	crop := image.NewRGBA(image.Rect(0, 0, 640-155, 165-151))
	for y := 0; y < 14; y++ {
		for x := 0; x < 485; x++ {
			crop.Set(x, y, page.At(155+x, 151+y))
		}
	}
	tn, err := lstm.ExtractEngLine(crop)
	if err != nil {
		t.Fatal(err)
	}
	// 485 * 36/14 = 1247.14 -> 1247.
	if tn.Width != 1247 || tn.Height != 36 {
		t.Errorf("fixture line tensor %dx%d, want 1247x36", tn.Width, tn.Height)
	}
	dark, light := 0, 0
	for _, v := range tn.Data {
		if v < -100 {
			dark++
		}
		if v > 100 {
			light++
		}
	}
	if dark == 0 || light == 0 {
		t.Errorf("fixture line dark %d light %d, want both present", dark, light)
	}
	t.Logf("fixture line: %dx%d scale %.3f black %.2f white %.2f dark %d light %d",
		tn.Width, tn.Height, tn.Scale, tn.Black, tn.White, dark, light)
}
