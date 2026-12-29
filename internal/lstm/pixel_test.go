package lstm

import (
	"image"
	"image/color"
	"math/rand"
	"testing"
)

// fillGrey must produce exactly greyAt per pixel on the
// concrete types it fast-paths, alpha included.
func TestFillGreyMatchesGreyAt(t *testing.T) {
	rng := rand.New(rand.NewSource(2))
	rect := image.Rect(3, 5, 43, 35)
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
	for _, img := range []image.Image{rgba, nrgba, gray, rgba.SubImage(image.Rect(10, 10, 30, 30))} {
		b := img.Bounds()
		grey := make([]float64, b.Dx()*b.Dy())
		fillGrey(grey, img, b)
		for y := 0; y < b.Dy(); y++ {
			for x := 0; x < b.Dx(); x++ {
				if got, want := grey[y*b.Dx()+x], greyAt(img, b.Min.X+x, b.Min.Y+y); got != want {
					t.Fatalf("%T fillGrey(%d,%d)=%v, greyAt=%v", img, x, y, got, want)
				}
			}
		}
	}
}
