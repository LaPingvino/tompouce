package tompouce

import (
	"context"
	"image"
	"strings"
	"testing"
)

// Per-line progress: StageRecognise reports (linesDone,
// linesTotal) as each segment completes, strictly increasing
// to the total, Yield fires once per line, and the text is
// identical to a callback-free read (parallel completion
// order never leaks into reading order).
func TestProgressPerLineAndYield(t *testing.T) {
	o, img := engOCR(t)
	plain, err := o.Read(context.Background(), img, nil)
	if err != nil {
		t.Fatal(err)
	}
	var stages []Stage
	var recognise [][2]int
	yields := 0
	page, err := o.Read(context.Background(), img, &Options{
		Progress: func(stage Stage, done, total int) {
			stages = append(stages, stage)
			if stage == StageRecognise {
				recognise = append(recognise, [2]int{done, total})
			}
		},
		Yield: func() { yields++ },
	})
	if err != nil {
		t.Fatal(err)
	}
	if page.Text() != plain.Text() {
		t.Errorf("callback read text differs:\n%q\nvs\n%q", page.Text(), plain.Text())
	}
	n := len(page.Lines())
	if n == 0 {
		t.Fatal("fixture page read no lines")
	}
	if len(recognise) != n {
		t.Fatalf("recognise reports %d, want one per line (%d): %v", len(recognise), n, recognise)
	}
	for i, r := range recognise {
		if r != [2]int{i + 1, n} {
			t.Errorf("recognise report %d = %d/%d, want %d/%d (monotonic to total)", i, r[0], r[1], i+1, n)
		}
	}
	if yields != n {
		t.Errorf("yield called %d times, want once per line (%d)", yields, n)
	}
	if len(stages) < 2 || stages[0] != StagePreprocess || stages[1] != StageLayout {
		t.Errorf("stages start %v, want preprocess, layout, recognise...", stages)
	}
	for _, s := range stages[2:] {
		if s != StageRecognise {
			t.Errorf("stage %v after layout, want only recognise: %v", s, stages)
		}
	}
}

// A single-line read reports recognise (1, 1) and yields
// once; a blank page reports (0, 0) and yields once.
func TestProgressSingleLineAndBlank(t *testing.T) {
	o, img := engOCR(t)
	var recognise [][2]int
	yields := 0
	opts := &Options{
		Region: image.Rect(151, 143, 644, 173),
		Progress: func(stage Stage, done, total int) {
			if stage == StageRecognise {
				recognise = append(recognise, [2]int{done, total})
			}
		},
		Yield: func() { yields++ },
	}
	if _, err := o.Read(context.Background(), img, opts); err != nil {
		t.Fatal(err)
	}
	if len(recognise) != 1 || recognise[0] != [2]int{1, 1} || yields != 1 {
		t.Errorf("single line: recognise %v yields %d, want [(1,1)] and 1", recognise, yields)
	}

	recognise, yields = nil, 0
	opts.Region = image.Rectangle{}
	blank := image.NewRGBA(image.Rect(0, 0, 850, 1100))
	for y := 0; y < 1100; y++ {
		for x := 0; x < 850; x++ {
			blank.Set(x, y, image.White)
		}
	}
	if _, err := o.Read(context.Background(), blank, opts); err != nil {
		t.Fatal(err)
	}
	if len(recognise) != 1 || recognise[0] != [2]int{0, 0} || yields != 1 {
		t.Errorf("blank page: recognise %v yields %d, want [(0,0)] and 1", recognise, yields)
	}
}

// The border variant: HOCRWithOptions honours Progress,
// Yield and Languages, and renders the same hOCR as HOCRAt.
func TestHOCRWithOptions(t *testing.T) {
	o, img := engOCR(t)
	recognise, yields := 0, 0
	hocr, err := o.HOCRWithOptions(context.Background(), img, &Options{
		DPI:       300,
		Languages: []string{"en"},
		Progress: func(stage Stage, done, total int) {
			if stage == StageRecognise {
				recognise++
				if done > total {
					t.Errorf("recognise %d/%d over total", done, total)
				}
			}
		},
		Yield: func() { yields++ },
	})
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(hocr, "ocrx_word") || !strings.Contains(hocr, "KITCHEN") {
		t.Errorf("HOCRWithOptions output missing words:\n%.400s", hocr)
	}
	if recognise == 0 || yields != recognise {
		t.Errorf("recognise reports %d, yields %d, want equal and non-zero", recognise, yields)
	}
	plain, err := o.HOCRAt(context.Background(), img, 300)
	if err != nil {
		t.Fatal(err)
	}
	if hocr != plain {
		t.Errorf("HOCRWithOptions and HOCRAt drifted")
	}
	text, err := o.TextWithOptions(context.Background(), img, &Options{Languages: []string{"en"}})
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(text, "KITCHEN") {
		t.Errorf("TextWithOptions missing KITCHEN: %.200q", text)
	}
	if _, err := o.HOCRWithOptions(context.Background(), img, nil); err != nil {
		t.Errorf("HOCRWithOptions nil opts: %v", err)
	}
}
