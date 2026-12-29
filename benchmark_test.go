package tompouce

// Page-read benchmarks on the fixture page + eng model, the
// numbers the README speed section quotes. Warm reuses one
// OCR (model parsed/dequantized and auto-dictionary
// extracted once, cached) and reads with the default
// auto-dictionary beam decode; WarmGreedy is the
// NoAutoDictionary opt-out, the speed side of the trade.
// Cold builds a fresh OCR per read, so it includes model
// parse + dequantize + dictionary extraction.

import (
	"context"
	"image"
	_ "image/png"
	"os"
	"testing"
)

func benchFixture(b *testing.B) ([]byte, image.Image) {
	b.Helper()
	data, err := os.ReadFile("testdata/eng.traineddata")
	if err != nil {
		b.Fatal(err)
	}
	f, err := os.Open("testdata/page.png")
	if err != nil {
		b.Fatal(err)
	}
	defer f.Close()
	img, _, err := image.Decode(f)
	if err != nil {
		b.Fatal(err)
	}
	return data, img
}

func BenchmarkReadPageWarm(b *testing.B) {
	data, img := benchFixture(b)
	ocr := &OCR{Language: "eng", TrainingData: data}
	if _, err := ocr.Read(context.Background(), img, nil); err != nil {
		b.Fatal(err)
	}
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if _, err := ocr.Read(context.Background(), img, nil); err != nil {
			b.Fatal(err)
		}
	}
}

// BenchmarkReadPageWarmGreedy is the opt-out read: same warm
// reader shape, NoAutoDictionary, CTC greedy.
func BenchmarkReadPageWarmGreedy(b *testing.B) {
	data, img := benchFixture(b)
	ocr := &OCR{Language: "eng", TrainingData: data, NoAutoDictionary: true}
	if _, err := ocr.Read(context.Background(), img, nil); err != nil {
		b.Fatal(err)
	}
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if _, err := ocr.Read(context.Background(), img, nil); err != nil {
			b.Fatal(err)
		}
	}
}

func BenchmarkReadPageCold(b *testing.B) {
	data, img := benchFixture(b)
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		ocr := &OCR{Language: "eng", TrainingData: data}
		if _, err := ocr.Read(context.Background(), img, nil); err != nil {
			b.Fatal(err)
		}
	}
}

// BenchmarkModelDictionary is the DAWG extraction cost the
// first auto-dictionary read pays once per reader (cached by
// model hash after that); override and opt-out reads never
// pay it.
func BenchmarkModelDictionary(b *testing.B) {
	data, _ := benchFixture(b)
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		d, err := ModelDictionary(data)
		if err != nil {
			b.Fatal(err)
		}
		if d.Len() == 0 {
			b.Fatal("empty dictionary")
		}
	}
}

// BenchmarkReadPage300dpi is the scan-DPI cost: fixture
// upscaled 3x nearest (2550x3300, letter at 300dpi).
// Recognition timesteps are DPI-invariant (line height
// scales to the model), so the delta over Warm is the
// pixel-touching stages: deskew/layout/structure ink maps.
func BenchmarkReadPage300dpi(b *testing.B) {
	data, img := benchFixture(b)
	src := img.Bounds()
	big := image.NewRGBA(image.Rect(0, 0, src.Dx()*3, src.Dy()*3))
	for y := 0; y < src.Dy()*3; y++ {
		for x := 0; x < src.Dx()*3; x++ {
			big.Set(x, y, img.At(src.Min.X+x/3, src.Min.Y+y/3))
		}
	}
	ocr := &OCR{Language: "eng", TrainingData: data}
	if _, err := ocr.Read(context.Background(), big, nil); err != nil {
		b.Fatal(err)
	}
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if _, err := ocr.Read(context.Background(), big, nil); err != nil {
			b.Fatal(err)
		}
	}
}
