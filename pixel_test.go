package tompouce

import (
	"image"
	"image/color"
	"math/rand"
	"testing"
)

// inkAt must agree with isInk(img.At(x, y)) on every pixel of
// the concrete types it fast-paths, alpha included — the
// whole point is identical output, fewer allocations.
func TestInkAtMatchesAt(t *testing.T) {
	rng := rand.New(rand.NewSource(1))
	rect := image.Rect(3, 5, 43, 35) // non-zero origin: PixOffset paths
	rgba := image.NewRGBA(rect)
	nrgba := image.NewNRGBA(rect)
	gray := image.NewGray(rect)
	for y := rect.Min.Y; y < rect.Max.Y; y++ {
		for x := rect.Min.X; x < rect.Max.X; x++ {
			rgba.SetRGBA(x, y, color.RGBA{uint8(rng.Intn(256)), uint8(rng.Intn(256)), uint8(rng.Intn(256)), uint8(rng.Intn(256))})
			nrgba.SetNRGBA(x, y, color.NRGBA{uint8(rng.Intn(256)), uint8(rng.Intn(256)), uint8(rng.Intn(256)), uint8(rng.Intn(256))})
			gray.SetGray(x, y, color.Gray{uint8(rng.Intn(256))})
		}
	}
	for _, img := range []image.Image{rgba, nrgba, gray} {
		for y := rect.Min.Y; y < rect.Max.Y; y++ {
			for x := rect.Min.X; x < rect.Max.X; x++ {
				if got, want := inkAt(img, x, y), isInk(img.At(x, y)); got != want {
					t.Fatalf("%T inkAt(%d,%d)=%v, isInk(At)=%v", img, x, y, got, want)
				}
				// lumAt must agree with the At-derived
				// un-premultiplied luminance inkMap thresholds.
				r, g, bl, a := img.At(x, y).RGBA()
				if got, want := lumAt(img, x, y), lumRGBA(r, g, bl, a); got != want {
					t.Fatalf("%T lumAt(%d,%d)=%d, At luminance=%d", img, x, y, got, want)
				}
			}
		}
	}
	// Sub-images (Crop's output shape) keep the concrete type
	// with an offset Pix; inkAt must still agree.
	sub := rgba.SubImage(image.Rect(10, 10, 30, 30))
	for y := 10; y < 30; y++ {
		for x := 10; x < 30; x++ {
			if got, want := inkAt(sub, x, y), isInk(sub.At(x, y)); got != want {
				t.Fatalf("subimage inkAt(%d,%d)=%v, isInk(At)=%v", x, y, got, want)
			}
		}
	}
}
