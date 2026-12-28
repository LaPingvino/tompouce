package tompouce_test

import (
	"bytes"
	"context"
	"image"
	"image/color"
	"strings"
	"testing"

	"github.com/LaPingvino/tompouce"
)

// Synthetic glyphs: distinct connected 5x5 patterns, drawn at
// scale 3. No font files, no external assets.
var glyphPatterns = map[rune][]string{
	'a': {"###", "#.#", "###", "#.#", "#.#"},
	'b': {"##.", "#.#", "##.", "#.#", "##."},
	'c': {".##", "#..", "#..", "#..", ".##"},
	'd': {"##.", "#.#", "#.#", "#.#", "##."},
	'e': {"###", "#..", "##.", "#..", "###"},
	'f': {"###", "#..", "##.", "#..", "#.."},
	// A plus sign: deliberately unlike every learned glyph.
	'?': {".#.", ".#.", "###", ".#.", ".#."},
}

const glyphScale = 3
const glyphW = 3 * glyphScale
const glyphH = 5 * glyphScale

func drawGlyph(img *image.RGBA, x, y int, r rune, flip bool) {
	pat := glyphPatterns[r]
	for row, line := range pat {
		for col, c := range line {
			ink := c == '#'
			if flip && row == 0 && col == 0 {
				ink = !ink
			}
			if !ink {
				continue
			}
			for dy := 0; dy < glyphScale; dy++ {
				for dx := 0; dx < glyphScale; dx++ {
					img.Set(x+col*glyphScale+dx, y+row*glyphScale+dy, color.Black)
				}
			}
		}
	}
}

func whiteImage(w, h int) *image.RGBA {
	img := image.NewRGBA(image.Rect(0, 0, w, h))
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			img.Set(x, y, color.White)
		}
	}
	return img
}

// sheet renders lines of words horizontally.
func sheet(lines []string) *image.RGBA {
	img := whiteImage(400, 60+len(lines)*40)
	for li, line := range lines {
		x := 10
		y := 10 + li*40
		for _, word := range strings.Fields(line) {
			for _, r := range word {
				drawGlyph(img, x, y, r, false)
				x += glyphW + 6
			}
			x += 24 // word gap
		}
	}
	return img
}

func chartProfile(t *testing.T) *tompouce.Profile {
	t.Helper()
	img := whiteImage(200, 60)
	x := 10
	for _, r := range "abcdef" {
		drawGlyph(img, x, 10, r, false)
		x += glyphW + 8
	}
	p, err := tompouce.Learn(context.Background(), []tompouce.Reference{{
		Kind: tompouce.ReferenceChart, Image: img, Charset: "abcdef",
		Language: "mn-Mong", Script: "Mongolian",
	}})
	if err != nil {
		t.Fatal(err)
	}
	return p
}

func TestReferenceChartRead(t *testing.T) {
	p := chartProfile(t)
	if p.Glyphs() != 6 || p.Coverage() != 1 || len(p.Missing()) != 0 {
		t.Fatalf("profile glyphs=%d coverage=%v missing=%v", p.Glyphs(), p.Coverage(), p.Missing())
	}
	page, err := (&tompouce.OCR{Profile: p}).Read(context.Background(),
		sheet([]string{"ab ca", "fed"}), nil)
	if err != nil {
		t.Fatal(err)
	}
	if got := page.Text(); got != "ab ca\nfed\n" {
		t.Errorf("text = %q, want %q", got, "ab ca\nfed\n")
	}
	if page.Language != "mn-Mong" {
		t.Errorf("language = %q", page.Language)
	}
	joined := strings.Join(page.Warnings, " ")
	if !strings.Contains(joined, "reference-sheet") || !strings.Contains(joined, "coverage 7/7") {
		t.Errorf("warnings should name route and coverage: %v", page.Warnings)
	}
	for _, w := range page.Words() {
		if !w.Box.In(page.Bounds) {
			t.Errorf("word box %v outside page %v", w.Box, page.Bounds)
		}
		if len(w.Chars) != len([]rune(w.Text)) {
			t.Errorf("word %q chars %d", w.Text, len(w.Chars))
		}
		if w.Confidence < 0.99 {
			t.Errorf("exact synthetic match confidence %v for %q", w.Confidence, w.Text)
		}
	}
}

func TestReferenceConfidenceOrderingAndUnknown(t *testing.T) {
	p := chartProfile(t)
	img := whiteImage(300, 60)
	drawGlyph(img, 10, 10, 'a', false) // exact
	drawGlyph(img, 25, 10, 'a', true)  // noisy: one cell flipped
	drawGlyph(img, 40, 10, '?', false) // unknown solid block
	page, err := tompouce.New().Read(context.Background(), img,
		&tompouce.Options{Profile: p})
	if err != nil {
		t.Fatal(err)
	}
	words := page.Words()
	if len(words) != 1 || len(words[0].Chars) != 3 {
		t.Fatalf("words = %+v", words)
	}
	chars := words[0].Chars
	if chars[0].Text != "a" || chars[1].Text != "a" {
		t.Errorf("exact/noisy read as %q %q", chars[0].Text, chars[1].Text)
	}
	if !(chars[0].Confidence > chars[1].Confidence && chars[1].Confidence > chars[2].Confidence) {
		t.Errorf("confidence ordering exact>noisy>unknown violated: %v %v %v",
			chars[0].Confidence, chars[1].Confidence, chars[2].Confidence)
	}
	if chars[2].Text != "□" {
		t.Errorf("unknown glyph = %q, want □ (never dropped or silently guessed)", chars[2].Text)
	}
	if len(chars[2].Alternatives) == 0 {
		t.Errorf("unknown glyph should carry nearest alternatives")
	}
	if !strings.Contains(strings.Join(page.Warnings, " "), "1 unknown") {
		t.Errorf("warnings should count unknowns: %v", page.Warnings)
	}
	t.Logf("confidences exact=%.3f noisy=%.3f unknown=%.3f text=%q",
		chars[0].Confidence, chars[1].Confidence, chars[2].Confidence, words[0].Text)
}

func TestReferenceSampleLearnAndMismatch(t *testing.T) {
	p, err := tompouce.Learn(context.Background(), []tompouce.Reference{{
		Kind: tompouce.ReferenceSample, Image: sheet([]string{"ab ca"}),
		Text: "ab ca", Charset: "abcdef", Language: "cop", Script: "Coptic",
	}})
	if err != nil {
		t.Fatal(err)
	}
	if got := string(p.Missing()); got != "def" {
		t.Errorf("missing = %q, want def", got)
	}
	if p.Coverage() != 0.5 {
		t.Errorf("coverage = %v, want 0.5", p.Coverage())
	}
	page, err := (&tompouce.OCR{Profile: p}).Read(context.Background(),
		sheet([]string{"cab"}), nil)
	if err != nil {
		t.Fatal(err)
	}
	if got := page.Text(); got != "cab\n" {
		t.Errorf("sample-learned read = %q", got)
	}
	// Mismatch: chart names 4 runes, sheet has 3 glyphs.
	img := whiteImage(200, 60)
	for i, r := range "abc" {
		drawGlyph(img, 10+i*(glyphW+8), 10, r, false)
	}
	_, err = tompouce.Learn(context.Background(), []tompouce.Reference{{
		Kind: tompouce.ReferenceChart, Image: img, Charset: "abcd",
	}})
	if err == nil || !strings.Contains(err.Error(), "3 glyphs") || !strings.Contains(err.Error(), "4 runes") {
		t.Errorf("mismatch err = %v, want counts named", err)
	}
}

func TestProfileJSONRoundTrip(t *testing.T) {
	p := chartProfile(t)
	var buf bytes.Buffer
	if err := p.Save(&buf); err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(buf.String(), `"version":1`) {
		t.Errorf("saved profile should carry format version: %s", buf.String()[:80])
	}
	loaded, err := tompouce.LoadProfile(&buf)
	if err != nil {
		t.Fatal(err)
	}
	img := sheet([]string{"dead beef"})
	before, err := (&tompouce.OCR{Profile: p}).Read(context.Background(), img, nil)
	if err != nil {
		t.Fatal(err)
	}
	after, err := (&tompouce.OCR{Profile: loaded}).Read(context.Background(), img, nil)
	if err != nil {
		t.Fatal(err)
	}
	if before.Text() != "dead beef\n" || after.Text() != before.Text() {
		t.Errorf("round-trip read %q -> %q", before.Text(), after.Text())
	}
	if loaded.Language != "mn-Mong" || loaded.Glyphs() != p.Glyphs() {
		t.Errorf("loaded profile language=%q glyphs=%d", loaded.Language, loaded.Glyphs())
	}
}

func TestReferenceVerticalColumns(t *testing.T) {
	// Chart and page in traditional Mongolian layout: glyphs
	// top-to-bottom, columns left-to-right.
	chart := whiteImage(120, 200)
	for i, r := range "abcdef" {
		drawGlyph(chart, 10, 10+i*(glyphH+6), r, false)
	}
	p, err := tompouce.Learn(context.Background(), []tompouce.Reference{{
		Kind: tompouce.ReferenceChart, Image: chart, Charset: "abcdef",
		Language: "mn-Mong", Script: "Mongolian",
		Direction: tompouce.DirectionVertical,
	}})
	if err != nil {
		t.Fatal(err)
	}
	img := whiteImage(200, 200)
	// Column 1: a b, word gap, c. Column 2: d e.
	col := func(x int, runes string, gapsAfter map[int]bool) {
		y := 10
		for i, r := range runes {
			drawGlyph(img, x, y, r, false)
			y += glyphH + 6
			if gapsAfter[i] {
				y += 24
			}
		}
	}
	col(10, "abc", map[int]bool{1: true})
	col(60, "de", nil)
	page, err := (&tompouce.OCR{Profile: p}).Read(context.Background(), img, nil)
	if err != nil {
		t.Fatal(err)
	}
	if got := page.Text(); got != "ab c\nde\n" {
		t.Errorf("vertical read = %q, want columns in order %q", got, "ab c\nde\n")
	}
	for _, l := range page.Lines() {
		if l.Direction != tompouce.DirectionVertical {
			t.Errorf("line direction = %v, want vertical", l.Direction)
		}
	}
}
