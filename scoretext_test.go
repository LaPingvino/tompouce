package tompouce_test

import (
	"context"
	"image"
	_ "image/png"
	"os"
	"strings"
	"testing"

	"github.com/LaPingvino/tompouce"
)

func TestScoreTextCandidates(t *testing.T) {
	f, err := os.Open("testdata/page.png")
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	img, _, err := image.Decode(f)
	if err != nil {
		t.Fatal(err)
	}
	r := &tompouce.OCR{Language: "eng", TrainingData: engModel(t)}
	// Oracle line 1_5 box approx from fixture: use Layout to find
	// the "Just one left." line instead of hardcoding pixels.
	page, err := r.Read(context.Background(), img, &tompouce.Options{NoAutoDictionary: true})
	if err != nil {
		t.Fatal(err)
	}
	var box image.Rectangle
	for _, l := range page.Lines() {
		words := make([]string, len(l.Words))
		for i, w := range l.Words {
			words[i] = w.Text
		}
		if strings.Join(words, " ") == "Just one left." {
			box = l.Box
		}
	}
	if box.Empty() {
		t.Fatal("fixture line not found")
	}
	good, err := r.ScoreText(context.Background(), img, box, "Just one left.")
	if err != nil {
		t.Fatal(err)
	}
	bad, err := r.ScoreText(context.Background(), img, box, "Just one right.")
	if err != nil {
		t.Fatal(err)
	}
	if !(good > bad) {
		t.Fatalf("score good %v <= bad %v", good, bad)
	}
	if _, err := r.ScoreText(context.Background(), img, box, "Just €ne left."); err == nil {
		// € is in eng charset; use a rune that is not.
		if _, err := r.ScoreText(context.Background(), img, box, "Just \u4e2dne left."); err == nil {
			t.Fatal("out-of-charset rune must error")
		}
	}
}

func TestOptionsLinesReread(t *testing.T) {
	f, err := os.Open("testdata/page.png")
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	img, _, err := image.Decode(f)
	if err != nil {
		t.Fatal(err)
	}
	r := &tompouce.OCR{Language: "eng", TrainingData: engModel(t)}
	page, err := r.Read(context.Background(), img, nil)
	if err != nil {
		t.Fatal(err)
	}
	var boxes []image.Rectangle
	for _, l := range page.Lines()[:3] {
		boxes = append(boxes, l.Box)
	}
	again, err := r.Read(context.Background(), img, &tompouce.Options{Lines: boxes, Alternatives: 2})
	if err != nil {
		t.Fatal(err)
	}
	if len(again.Lines()) != 3 {
		t.Fatalf("lines = %d", len(again.Lines()))
	}
	for _, l := range again.Lines() {
		if len(l.Words) == 0 {
			t.Fatal("empty re-read line")
		}
	}
	if _, err := r.Read(context.Background(), img, &tompouce.Options{Lines: []image.Rectangle{image.Rect(-1, 0, 10, 10)}}); err == nil {
		t.Fatal("outside line box must error")
	}
}
