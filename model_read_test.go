package tompouce

import (
	"context"
	"image"
	_ "image/png"
	"os"
	"strings"
	"testing"
)

func engOCR(t *testing.T) (*OCR, image.Image) {
	t.Helper()
	data, err := os.ReadFile("testdata/eng.traineddata")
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
	return &OCR{Language: "en", TrainingData: data}, img
}

// A Region crop with a model reads for real: words, char
// evidence, confidence, honest warnings.
func TestReadModelRegionLine(t *testing.T) {
	o, img := engOCR(t)
	// Oracle line_1_3 box, padded as layout would.
	region := image.Rect(151, 143, 644, 173)
	page, err := o.Read(context.Background(), img, &Options{Region: region})
	if err != nil {
		t.Fatal(err)
	}
	want := "A biscuit tin on the counter. ANNA (30s) eyes it."
	if got := strings.TrimSpace(page.Text()); got != want {
		t.Errorf("region read %q, want %q", got, want)
	}
	words := page.Words()
	if len(words) != 10 {
		t.Fatalf("words %d, want 10: %+v", len(words), words)
	}
	for _, w := range words {
		if w.Confidence <= 0 || w.Confidence > 1 {
			t.Errorf("word %q confidence %v", w.Text, w.Confidence)
		}
		if len(w.Chars) == 0 {
			t.Errorf("word %q has no chars", w.Text)
		}
		if w.Alternatives != nil {
			t.Errorf("word %q alternatives %v, want nil (greedy)", w.Text, w.Alternatives)
		}
		if !w.Box.In(img.Bounds()) {
			t.Errorf("word %q box %v outside page", w.Text, w.Box)
		}
	}
	if !strings.Contains(strings.Join(page.Warnings, " "), "greedy") {
		t.Errorf("warnings %v do not name greedy decode", page.Warnings)
	}
	if h := page.HOCR(); !strings.Contains(h, "biscuit") {
		t.Errorf("hOCR does not carry the reading:\n%s", h)
	}
}

// A line-shaped whole image with a model also reads; a full
// page with a model still gets the honest nonsense baseline
// (layout not built), and no model changes nothing.
func TestReadModelLineImageAndPageBaseline(t *testing.T) {
	o, img := engOCR(t)
	lineImg := Crop(img, image.Rect(151, 143, 644, 173))
	page, err := o.Read(context.Background(), lineImg, nil)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(page.Text(), "biscuit") {
		t.Errorf("line image read %q", page.Text())
	}

	page, err = o.Read(context.Background(), img, nil)
	if err != nil {
		t.Fatal(err)
	}
	if strings.TrimSpace(page.Text()) != "tompouce" {
		t.Errorf("full page with model read %q, want nonsense baseline until layout", page.Text())
	}

	bare := &OCR{Language: "en"}
	page, err = bare.Read(context.Background(), lineImg, nil)
	if err != nil {
		t.Fatal(err)
	}
	if strings.TrimSpace(page.Text()) != "tompouce" {
		t.Errorf("no-model line read %q, want baseline", page.Text())
	}
}

func TestReadBadModelRegionErrors(t *testing.T) {
	_, img := engOCR(t)
	o := &OCR{Language: "en", TrainingData: []byte("garbage")}
	_, err := o.Read(context.Background(), img, &Options{Region: image.Rect(0, 0, 100, 20)})
	if err == nil {
		t.Error("bad explicit model read without error")
	}
}
