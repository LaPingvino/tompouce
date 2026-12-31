package tompouce_test

import (
	"context"
	"image"
	"image/color"
	_ "image/png"
	"math"
	"math/rand"
	"os"
	"testing"

	"github.com/LaPingvino/tompouce"
	"github.com/LaPingvino/tompouce/internal/score"
)

// Degraded-page robustness, measured 2026-12-29 on the fixture
// page with the variants generated below (deterministic seeds,
// no binary fixtures). Before the adaptive ink threshold in
// layout.go: specks F1 0.085, low contrast 0.000 (no ink found
// at all), grey paper 0.914, blur 0.200. After: specks 0.865,
// low contrast 0.971, grey paper 0.971, blur 0.857, clean page
// unchanged at 0.971 / CER 0.023. Skew is not corrected and
// stays a stated limit: 1° reads 0.820, 2° 0.375. Gaussian
// noise sigma 15/30 reads 0.971/0.933. Glyphs cropped flush
// to the border read 0.952; 2px of paper margin restores
// 0.971. Floors sit under the measured values; they may only
// rise.
//
// Auto-dictionary default (2026-12-29, same variants, default
// read = beam + model dictionary): spots 0.897, noise15
// 0.981, noise30 0.942, skew1 0.925, skew2 0.451, blur 0.854,
// rest unchanged — the dictionary rescues words the layout
// still mangles. Floors raised to sit under those values.
// Deskew (same day, projection-variance shear): skew1
// 0.952, skew2 0.933, rest unchanged. Skew floors raised
// again; it is no longer the standing limit.
func TestDegradedPages(t *testing.T) {
	eng, err := os.ReadFile("testdata/eng.traineddata")
	if err != nil {
		t.Fatal(err)
	}
	expected, err := os.ReadFile("testdata/oracle.txt")
	if err != nil {
		t.Fatal(err)
	}
	src := greyFixture(t)
	variants := []struct {
		name    string
		img     *image.Gray
		floorF1 float64
		ceilCER float64
	}{
		{"clean", cloneGrey(src), 0.97, 0.03},
		{"specks0.1pct", specks(src), 0.80, 0.10},
		{"spots-clusters", spots(src), 0.88, 0.06},
		{"lowcontrast-ink175", remap(src, 175, 255), 0.94, 0.06},
		// Faint page (0.21.0): ink within 40/30/20 levels of
		// paper read nothing under the old contrast floor;
		// strongly bimodal histogram now thresholds at Otsu.
		{"faint-ink215", remap(src, 215, 255), 0.94, 0.06},
		{"faint-ink225", remap(src, 225, 255), 0.94, 0.06},
		{"faint-ink235", remap(src, 235, 255), 0.94, 0.06},
		{"greypaper140", remap(src, 0, 140), 0.94, 0.06},
		{"blur3x3x2", blur(src), 0.80, 0.10},
		{"noise15", noise(src, 15), 0.94, 0.06},
		{"noise30", noise(src, 30), 0.90, 0.08},
		{"skew1deg", skew(src, 1), 0.93, 0.20},
		{"skew2deg", skew(src, 2), 0.90, 0.65},
		{"mixedcontrast", mixedContrast(src), 0.94, 0.06},
		{"gradientpaper", gradientPaper(src), 0.94, 0.06},
		{"tightcrop-limit", tightCrop(src, 0), 0.90, 0.08},
		{"tightcrop2px-limit", tightCrop(src, 2), 0.94, 0.06},
		// Low-DPI (0.22.0): area-average downscale; whole-page
		// 2x upscale retry wins by confidence x dictionary hit.
		{"lowdpi-half", downArea(src, 0.5), 0.87, 0.10},
		{"lowdpi-0.4", downArea(src, 0.4), 0.58, 0.20},
	}
	reader := &tompouce.OCR{Language: "en", TrainingData: eng}
	for _, v := range variants {
		t.Run(v.name, func(t *testing.T) {
			hocr, err := reader.HOCR(context.Background(), v.img)
			if err != nil {
				t.Fatal(err)
			}
			r := score.HOCR(string(expected), hocr, v.img.Bounds())
			t.Logf("%s: %s", v.name, r)
			if !r.Structure.Valid() {
				t.Errorf("hOCR structure broken: %s", r)
			}
			if r.F1 < v.floorF1 {
				t.Errorf("word F1 %.3f below floor %.3f", r.F1, v.floorF1)
			}
			if r.CER > v.ceilCER {
				t.Errorf("CER %.3f above ceiling %.3f", r.CER, v.ceilCER)
			}
		})
	}
}

// Faint coherent ink (contrast under the old 40-level floor)
// yields lines when the histogram is strongly bimodal;
// blank noise at the same contrast yields none (unimodal,
// Otsu eta ~0.64, under the 0.85 faint gate).
func TestLayoutContrastFloor(t *testing.T) {
	page := func(ink, paper uint8) *image.Gray {
		img := image.NewGray(image.Rect(0, 0, 400, 120))
		for i := range img.Pix {
			img.Pix[i] = paper
		}
		for y := 10; y < 20; y++ {
			for x := 10; x < 110; x++ {
				img.SetGray(x, y, color.Gray{ink})
			}
		}
		return img
	}
	lines, err := tompouce.New().Layout(context.Background(), page(215, 240), nil)
	if err != nil {
		t.Fatal(err)
	}
	if len(lines) != 1 {
		t.Errorf("contrast-25 coherent ink lines %v, want 1 (faint page)", lines)
	}
	blank := image.NewGray(image.Rect(0, 0, 850, 1100))
	rng := rand.New(rand.NewSource(3))
	for i := range blank.Pix {
		v := 250 + rng.NormFloat64()*15
		blank.Pix[i] = uint8(math.Max(0, math.Min(255, v)))
	}
	lines, err = tompouce.New().Layout(context.Background(), blank, nil)
	if err != nil {
		t.Fatal(err)
	}
	if len(lines) != 0 {
		t.Errorf("blank noise sigma15 lines %v, want none", lines)
	}
	lines, err = tompouce.New().Layout(context.Background(), page(175, 255), nil)
	if err != nil {
		t.Fatal(err)
	}
	if len(lines) != 1 {
		t.Errorf("faint print lines %v, want 1", lines)
	}
}

func greyFixture(t *testing.T) *image.Gray {
	t.Helper()
	f, err := os.Open("testdata/page.png")
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	img, _, err := image.Decode(f)
	if err != nil {
		t.Fatal(err)
	}
	b := img.Bounds()
	g := image.NewGray(image.Rect(0, 0, b.Dx(), b.Dy()))
	for y := 0; y < b.Dy(); y++ {
		for x := 0; x < b.Dx(); x++ {
			g.Set(x, y, img.At(b.Min.X+x, b.Min.Y+y))
		}
	}
	return g
}

func cloneGrey(g *image.Gray) *image.Gray {
	c := image.NewGray(g.Bounds())
	copy(c.Pix, g.Pix)
	return c
}

// remap sends ink (0) to lo and paper (255) to hi, linearly.
func remap(src *image.Gray, lo, hi float64) *image.Gray {
	out := cloneGrey(src)
	for i, p := range out.Pix {
		out.Pix[i] = uint8(lo + float64(p)/255*(hi-lo))
	}
	return out
}

// specks: 0.1% of pixels black, scanner dust. Seed fixed.
func specks(src *image.Gray) *image.Gray {
	out := cloneGrey(src)
	rng := rand.New(rand.NewSource(7))
	for i := range out.Pix {
		if rng.Float64() < 0.001 {
			out.Pix[i] = 0
		}
	}
	return out
}

// spots: clustered dirt, 2-4px squares scattered over the
// page including between lines — spotty paper, not single
// pixel dust. Clusters between lines used to chain band
// merges and fuse whole pages (real scan, 2026-12-29).
func spots(src *image.Gray) *image.Gray {
	out := cloneGrey(src)
	b := src.Bounds()
	rng := rand.New(rand.NewSource(11))
	for i := 0; i < 250; i++ {
		x, y := rng.Intn(b.Dx()-4), rng.Intn(b.Dy()-4)
		s := 2 + rng.Intn(2)
		for dy := 0; dy < s; dy++ {
			for dx := 0; dx < s; dx++ {
				out.SetGray(x+dx, y+dy, color.Gray{0})
			}
		}
	}
	return out
}

func noise(src *image.Gray, sigma float64) *image.Gray {
	out := cloneGrey(src)
	rng := rand.New(rand.NewSource(42))
	for i, p := range out.Pix {
		v := float64(p) + rng.NormFloat64()*sigma
		out.Pix[i] = uint8(math.Max(0, math.Min(255, math.Round(v))))
	}
	return out
}

// blur: 3x3 box twice, roughly Gaussian sigma 1.
func blur(src *image.Gray) *image.Gray {
	b := src.Bounds()
	w, h := b.Dx(), b.Dy()
	cur := src
	for pass := 0; pass < 2; pass++ {
		nxt := image.NewGray(b)
		for y := 0; y < h; y++ {
			for x := 0; x < w; x++ {
				s, n := 0, 0
				for dy := -1; dy <= 1; dy++ {
					for dx := -1; dx <= 1; dx++ {
						xx, yy := x+dx, y+dy
						if xx >= 0 && yy >= 0 && xx < w && yy < h {
							s += int(cur.GrayAt(xx, yy).Y)
							n++
						}
					}
				}
				nxt.SetGray(x, y, color.Gray{uint8(s / n)})
			}
		}
		cur = nxt
	}
	return cur
}

// skew rotates about the centre, bilinear, white fill.
func skew(src *image.Gray, deg float64) *image.Gray {
	b := src.Bounds()
	w, h := b.Dx(), b.Dy()
	th := deg * math.Pi / 180
	out := image.NewGray(b)
	cx, cy := float64(w)/2, float64(h)/2
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			dx, dy := float64(x)-cx, float64(y)-cy
			sx := cx + dx*math.Cos(th) + dy*math.Sin(th)
			sy := cy - dx*math.Sin(th) + dy*math.Cos(th)
			v := 255.0
			if sx >= 0 && sy >= 0 && sx < float64(w-1) && sy < float64(h-1) {
				x0, y0 := int(sx), int(sy)
				fx, fy := sx-float64(x0), sy-float64(y0)
				v = float64(src.GrayAt(x0, y0).Y)*(1-fx)*(1-fy) +
					float64(src.GrayAt(x0+1, y0).Y)*fx*(1-fy) +
					float64(src.GrayAt(x0, y0+1).Y)*(1-fx)*fy +
					float64(src.GrayAt(x0+1, y0+1).Y)*fx*fy
			}
			out.SetGray(x, y, color.Gray{uint8(math.Round(v))})
		}
	}
	return out
}

// mixedContrast: top half faint ink 175 on 255, bottom half
// dark paper 140. Global thresholding read nothing (the dark
// region caps the threshold under the faint ink); local
// per-cell thresholding reads it whole (F1 0.971).
func mixedContrast(src *image.Gray) *image.Gray {
	b := src.Bounds()
	out := image.NewGray(b)
	for y := 0; y < b.Dy(); y++ {
		for x := 0; x < b.Dx(); x++ {
			v := float64(src.GrayAt(x, y).Y) / 255
			var nv float64
			if y < b.Dy()/2 {
				nv = 175 + v*(255-175)
			} else {
				nv = v * 140
			}
			out.Pix[y*out.Stride+x] = uint8(nv)
		}
	}
	return out
}

// gradientPaper: paper shading 140 at the left to 255 at
// the right (bound-book gutter shading), ink 0.
func gradientPaper(src *image.Gray) *image.Gray {
	b := src.Bounds()
	out := image.NewGray(b)
	for y := 0; y < b.Dy(); y++ {
		for x := 0; x < b.Dx(); x++ {
			v := float64(src.GrayAt(x, y).Y) / 255
			paper := 140 + 115*float64(x)/float64(b.Dx())
			out.Pix[y*out.Stride+x] = uint8(v * paper)
		}
	}
	return out
}

// tightCrop crops to the ink bounding box plus pad pixels of
// paper on each side; pad 0 has glyphs touching the border.
func tightCrop(src *image.Gray, pad int) *image.Gray {
	b := src.Bounds()
	w, h := b.Dx(), b.Dy()
	minX, minY, maxX, maxY := w, h, 0, 0
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			if src.GrayAt(x, y).Y < 128 {
				minX = min(minX, x)
				minY = min(minY, y)
				maxX = max(maxX, x)
				maxY = max(maxY, y)
			}
		}
	}
	out := image.NewGray(image.Rect(0, 0, maxX-minX+1+2*pad, maxY-minY+1+2*pad))
	for i := range out.Pix {
		out.Pix[i] = 255
	}
	for y := minY; y <= maxY; y++ {
		for x := minX; x <= maxX; x++ {
			out.SetGray(x-minX+pad, y-minY+pad, src.GrayAt(x, y))
		}
	}
	return out
}

// downArea area-average downscales by f (scanner-like).
func downArea(src *image.Gray, f float64) *image.Gray {
	b := src.Bounds()
	w, h := int(float64(b.Dx())*f), int(float64(b.Dy())*f)
	out := image.NewGray(image.Rect(0, 0, w, h))
	box := 1 / f
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			sum, n := 0.0, 0
			for yy := int(float64(y) * box); yy < int(float64(y+1)*box); yy++ {
				for xx := int(float64(x) * box); xx < int(float64(x+1)*box); xx++ {
					sum += float64(src.GrayAt(xx, yy).Y)
					n++
				}
			}
			out.Pix[y*out.Stride+x] = uint8(math.Round(sum / float64(n)))
		}
	}
	return out
}
