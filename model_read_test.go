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
			t.Errorf("word %q alternatives %v, want nil (none requested)", w.Text, w.Alternatives)
		}
		if !w.Box.In(img.Bounds()) {
			t.Errorf("word %q box %v outside page", w.Text, w.Box)
		}
	}
	if joined := strings.Join(page.Warnings, " "); !strings.Contains(joined, "beam") ||
		!strings.Contains(joined, "auto-dictionary") {
		t.Errorf("warnings %v do not name beam + auto-dictionary decode", page.Warnings)
	}
	if h := page.HOCR(); !strings.Contains(h, "biscuit") {
		t.Errorf("hOCR does not carry the reading:\n%s", h)
	}
}

// A line-shaped whole image with a model also reads; a full
// page with a model reads through layout; no model changes
// nothing (nonsense baseline).
func TestReadModelLineImageAndPage(t *testing.T) {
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
	// Every oracle word, plus the three scene numbers the
	// oracle dropped (right 1, both 2s); dual dialogue as
	// separate segments in oracle line-pair order.
	want := "1\nINT. OFFICE KITCHEN - DAY\n1\n" +
		"A biscuit tin on the counter. ANNA (30s) eyes it.\n" +
		"ANNA\nJust one left.\nSMASH CUT TO:\nMAIN TITLES\n" +
		"2\nINT. OPEN-PLAN OFFICE - CONTINUOUS\n2\n" +
		"BRAM (40s) wheels his chair past, a biscuit in his mouth.\n" +
		"ANNA\nBRAM\nYou didn't.\nI did.\nEND OF ACT ONE\n"
	if got := page.Text(); got != want {
		t.Errorf("full page read:\n%q\nwant:\n%q", got, want)
	}
	if n := len(page.Lines()); n != 17 {
		t.Errorf("page lines %d, want 17 segments", n)
	}
	if n := len(page.Words()); n != 54 {
		t.Errorf("page words %d, want 54 (51 oracle + 3 scene numbers)", n)
	}
	for _, w := range page.Words() {
		if w.Confidence <= 0 || w.Confidence > 1 || !w.Box.In(img.Bounds()) {
			t.Errorf("word %+v", w)
		}
	}
	if !strings.Contains(strings.Join(page.Warnings, " "), "layout is ink-projection") {
		t.Errorf("warnings %v do not name layout heuristic", page.Warnings)
	}
	// Border renders the same reading.
	if h, err := o.HOCR(context.Background(), img); err != nil ||
		!strings.Contains(h, "biscuit") || !strings.Contains(h, "CONTINUOUS") {
		t.Errorf("border HOCR err=%v:\n%s", err, h)
	}
	if txt, err := o.Text(context.Background(), img); err != nil || txt != want {
		t.Errorf("border Text err=%v %q", err, txt)
	}
	// Deterministic.
	again, err := o.Read(context.Background(), img, nil)
	if err != nil || again.Text() != want {
		t.Errorf("second read differs: err=%v %q", err, again.Text())
	}

	bare := &OCR{Language: "en"}
	page, err = bare.Read(context.Background(), img, nil)
	if err != nil {
		t.Fatal(err)
	}
	if strings.TrimSpace(page.Text()) != "tompouce" {
		t.Errorf("no-model page read %q, want baseline", page.Text())
	}
}

// A blank page with a model: no lines, no words, no crash,
// and a warning saying so — never the nonsense word.
func TestReadModelBlankPage(t *testing.T) {
	o, _ := engOCR(t)
	blank := image.NewRGBA(image.Rect(0, 0, 850, 1100))
	for y := 0; y < 1100; y++ {
		for x := 0; x < 850; x++ {
			blank.Set(x, y, image.White)
		}
	}
	page, err := o.Read(context.Background(), blank, nil)
	if err != nil {
		t.Fatal(err)
	}
	if len(page.Lines()) != 0 || len(page.Words()) != 0 || page.Text() != "" {
		t.Errorf("blank page read lines=%d words=%d text=%q",
			len(page.Lines()), len(page.Words()), page.Text())
	}
	if !strings.Contains(strings.Join(page.Warnings, " "), "no ink lines found") {
		t.Errorf("blank warnings %v", page.Warnings)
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

func TestAbbreviationPunctBonus(t *testing.T) {
	if abbreviationPunctBonus("INT.", "INT") <= abbreviationPunctBonus("INT,", "INT") {
		t.Fatal("INT. must outscore INT,")
	}
	if abbreviationPunctBonus("Hello.", "Hello") != 0 || abbreviationPunctBonus("I.", "I") != 0 {
		t.Fatal("non-abbreviation must earn 0")
	}
}
