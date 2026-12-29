package tompouce

import (
	"context"
	"image"
	"image/color"
	"reflect"
	"testing"
)

// The fixture page: 11 ink bands, 17 segments. Scene numbers
// split from headings, dual dialogue splits into left/right
// segments per band — reading order bands top to bottom,
// segments left to right (oracle line-pair order). The oracle
// has 12 lines: it merges dual dialogue into one box and
// drops three of the four scene numbers.
func TestFindLinesFixture(t *testing.T) {
	_, img := engOCR(t)
	found := findLines(img, img.Bounds())
	if len(found) != 17 {
		t.Fatalf("segments %d, want 17: %+v", len(found), found)
	}
	wantFirst := image.Rect(113, 119, 119, 129)  // scene number 1, left
	wantSecond := image.Rect(155, 119, 403, 129) // heading
	wantThird := image.Rect(781, 119, 787, 129)  // scene number 1, right (oracle drops it)
	if found[0].Box != wantFirst || found[1].Box != wantSecond || found[2].Box != wantThird {
		t.Errorf("first segments %v %v %v", found[0].Box, found[1].Box, found[2].Box)
	}
	// Dual dialogue: ANNA and BRAM separate segments, same band.
	anna, bram := found[12], found[13]
	if anna.Box != image.Rect(255, 383, 293, 393) || bram.Box != image.Rect(555, 383, 593, 393) {
		t.Errorf("dual dialogue segments %v %v", anna.Box, bram.Box)
	}
	if anna.Band != bram.Band {
		t.Errorf("dual dialogue bands differ: %v %v", anna.Band, bram.Band)
	}
	// Deterministic: same image, same segments.
	if again := findLines(img, img.Bounds()); !reflect.DeepEqual(found, again) {
		t.Error("findLines not deterministic")
	}
	// Public Layout: same segments, no text claimed.
	lines, err := New().Layout(context.Background(), img, nil)
	if err != nil {
		t.Fatal(err)
	}
	if len(lines) != 17 {
		t.Fatalf("Layout lines %d, want 17", len(lines))
	}
	for _, l := range lines {
		if l.Words != nil || l.Box.Empty() || !l.Box.In(img.Bounds()) {
			t.Errorf("layout line %+v", l)
		}
	}
}

func TestFindLinesBlankAndSynthetic(t *testing.T) {
	blank := image.NewGray(image.Rect(0, 0, 200, 100))
	for y := 0; y < 100; y++ {
		for x := 0; x < 200; x++ {
			blank.SetGray(x, y, color.Gray{255})
		}
	}
	if got := findLines(blank, blank.Bounds()); got != nil {
		t.Errorf("blank page lines %v, want nil", got)
	}

	// Synthetic: two word-like blocks with a word gap stay one
	// segment; a column gap splits; a second row is a second
	// band. Rectangles are glyph stand-ins.
	img := image.NewGray(image.Rect(0, 0, 400, 120))
	for y := 0; y < 120; y++ {
		for x := 0; x < 400; x++ {
			img.SetGray(x, y, color.Gray{255})
		}
	}
	block := func(x0, y0, x1, y1 int) {
		for y := y0; y < y1; y++ {
			for x := x0; x < x1; x++ {
				img.SetGray(x, y, color.Gray{0})
			}
		}
	}
	block(10, 10, 60, 20)   // word
	block(72, 10, 122, 20)  // word, 12px gap = 1.2x height: same segment
	block(300, 10, 350, 20) // right column, 178px gap: split
	block(10, 50, 110, 60)  // second line
	found := findLines(img, img.Bounds())
	if len(found) != 3 {
		t.Fatalf("synthetic segments %d, want 3: %+v", len(found), found)
	}
	if found[0].Box != image.Rect(10, 10, 122, 20) ||
		found[1].Box != image.Rect(300, 10, 350, 20) ||
		found[2].Box != image.Rect(10, 50, 110, 60) {
		t.Errorf("synthetic boxes %v %v %v", found[0].Box, found[1].Box, found[2].Box)
	}
}

// Tight leading is not a dot: bands of comparable height a
// few pixels apart are separate lines (single-spaced Courier
// scan: 17-22px bands, 3-5px gaps — merging on gap alone
// fused JONAS (V.O.) into its dialogue and three action
// lines into one). A dot-sized band over its stem still
// merges into the line.
func TestFindLinesTightLeading(t *testing.T) {
	img := image.NewGray(image.Rect(0, 0, 400, 200))
	for y := 0; y < 200; y++ {
		for x := 0; x < 400; x++ {
			img.SetGray(x, y, color.Gray{255})
		}
	}
	block := func(x0, y0, x1, y1 int) {
		for y := y0; y < y1; y++ {
			for x := x0; x < x1; x++ {
				img.SetGray(x, y, color.Gray{0})
			}
		}
	}
	block(10, 10, 200, 30)  // line, 20px band
	block(10, 33, 200, 53)  // line, 3px gap: separate
	block(10, 56, 200, 73)  // line, 3px gap, 17px band: separate
	block(10, 110, 16, 113) // dot of an i, 3px band
	block(10, 116, 200, 131)
	found := findLines(img, img.Bounds())
	if len(found) != 4 {
		t.Fatalf("segments %d, want 4 (3 tight lines + dotted line): %+v", len(found), found)
	}
	for i, want := range []image.Rectangle{
		image.Rect(10, 10, 200, 30),
		image.Rect(10, 33, 200, 53),
		image.Rect(10, 56, 200, 73),
		image.Rect(10, 110, 200, 131),
	} {
		if found[i].Box != want {
			t.Errorf("segment %d box %v, want %v", i, found[i].Box, want)
		}
	}
}

// Merge chaining: a band grown by dot merges must not
// qualify the next text line as its dot band. Sequence:
// text 40, dot 16, dot 16, text 36, gaps 2, under headings
// that set typical height 80. Qualifying on merged height
// chained all four into one band (40+2+16=58, +2+16=76,
// then the 36px line is "small" against 76 and the total
// cap grows with the band: 76+2+36=114 <= 76*3/2);
// qualifying on constituent base height caps the merged
// band at 40*3/2=60, so the chain stops and the second
// text line reads in its own segment.
func TestFindLinesMergeChaining(t *testing.T) {
	img := image.NewGray(image.Rect(0, 0, 400, 800))
	for y := 0; y < 800; y++ {
		for x := 0; x < 400; x++ {
			img.SetGray(x, y, color.Gray{255})
		}
	}
	block := func(x0, y0, x1, y1 int) {
		for y := y0; y < y1; y++ {
			for x := x0; x < x1; x++ {
				img.SetGray(x, y, color.Gray{0})
			}
		}
	}
	// Headings: typical band height 80, pixel-dominant.
	block(10, 10, 390, 90)
	block(10, 130, 390, 210)
	block(10, 250, 390, 330)
	// The chaining sequence.
	block(10, 380, 200, 420) // text, 40
	block(10, 422, 200, 438) // dot band, 16, gap 2
	block(10, 440, 200, 456) // dot band, 16, gap 2
	block(10, 458, 200, 494) // text, 36, gap 2
	found := findLines(img, img.Bounds())
	for _, fl := range found {
		if fl.Box.Min.Y <= 380 && fl.Box.Max.Y >= 494 {
			t.Fatalf("chained into one segment: %+v", found)
		}
	}
	// The second text line is in a segment that starts at
	// or after the second dot band, not fused to the first.
	ok := false
	for _, fl := range found {
		if fl.Box.Min.Y >= 440 && fl.Box.Max.Y == 494 {
			ok = true
		}
	}
	if !ok {
		t.Errorf("second text line not in its own segment: %+v", found)
	}
}
