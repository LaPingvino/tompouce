package tompouce

// Page-read benchmarks on the fixture page + eng model, the
// numbers the README speed section quotes. Warm reuses one
// OCR (model parsed and dequantized once, cached); Cold
// builds a fresh OCR per read, so it includes model parse +
// dequantize. Neither extracts the model dictionary: that is
// ModelDictionary, benchmarked separately because it is
// deliberately not on the load path.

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

// BenchmarkModelDictionary is the DAWG extraction cost a read
// does NOT pay: dictionary bias uses a caller-supplied
// Dictionary, extracted explicitly (and cacheable by the
// caller), never implicitly on model load.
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
