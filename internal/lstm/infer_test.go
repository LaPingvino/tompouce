package lstm

import (
	"html"
	"image"
	"image/color"
	_ "image/png"
	"math"
	"os"
	"regexp"
	"strconv"
	"strings"
	"testing"
)

func loadEng(t *testing.T) *Model {
	t.Helper()
	data, err := os.ReadFile("../../testdata/eng.traineddata")
	if err != nil {
		t.Fatal(err)
	}
	m, err := LoadModel(data)
	if err != nil {
		t.Fatal(err)
	}
	return m
}

func loadPage(t *testing.T) image.Image {
	t.Helper()
	f, err := os.Open("../../testdata/page.png")
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	img, _, err := image.Decode(f)
	if err != nil {
		t.Fatal(err)
	}
	return img
}

// oracleLines parses the fixture oracle hOCR line boxes and
// their word text: the layout a real layout stage would hand
// the recognizer, and the text ocrwasm read there.
func oracleLines(t *testing.T) []struct {
	id   string
	box  image.Rectangle
	text string
} {
	t.Helper()
	hocr, err := os.ReadFile("../../testdata/oracle.hocr")
	if err != nil {
		t.Fatal(err)
	}
	lineRe := regexp.MustCompile(`ocr_line' id='(line_[^']+)' title="bbox (\d+) (\d+) (\d+) (\d+)`)
	wordRe := regexp.MustCompile(`ocrx_word' id='word_[^']+' title='bbox \d+ \d+ \d+ \d+; x_wconf \d+'>([^<]+)</span>`)
	locs := lineRe.FindAllStringSubmatchIndex(string(hocr), -1)
	var out []struct {
		id   string
		box  image.Rectangle
		text string
	}
	for i, loc := range locs {
		mm := lineRe.FindStringSubmatch(string(hocr)[loc[0]:loc[1]])
		atoi := func(s string) int { n, _ := strconv.Atoi(s); return n }
		end := len(hocr)
		if i+1 < len(locs) {
			end = locs[i+1][0]
		}
		var words []string
		for _, w := range wordRe.FindAllStringSubmatch(string(hocr)[loc[1]:end], -1) {
			words = append(words, html.UnescapeString(w[1]))
		}
		out = append(out, struct {
			id   string
			box  image.Rectangle
			text string
		}{mm[1], image.Rect(atoi(mm[2]), atoi(mm[3]), atoi(mm[4]), atoi(mm[5])), strings.Join(words, " ")})
	}
	if len(out) != 12 {
		t.Fatalf("oracle lines %d, want 12", len(out))
	}
	return out
}

func cropPad(img image.Image, r image.Rectangle, padX, padY int) image.Image {
	r = image.Rect(r.Min.X-padX, r.Min.Y-padY, r.Max.X+padX, r.Max.Y+padY).Intersect(img.Bounds())
	out := image.NewRGBA(image.Rect(0, 0, r.Dx(), r.Dy()))
	for y := 0; y < r.Dy(); y++ {
		for x := 0; x < r.Dx(); x++ {
			out.Set(x, y, img.At(r.Min.X+x, r.Min.Y+y))
		}
	}
	return out
}

func levenshtein(a, b string) int {
	ra, rb := []rune(a), []rune(b)
	prev := make([]int, len(rb)+1)
	for j := range prev {
		prev[j] = j
	}
	for i := 1; i <= len(ra); i++ {
		cur := []int{i}
		for j := 1; j <= len(rb); j++ {
			cost := 1
			if ra[i-1] == rb[j-1] {
				cost = 0
			}
			cur = append(cur, min(prev[j]+1, cur[j-1]+1, prev[j-1]+cost))
		}
		prev = cur
	}
	return prev[len(rb)]
}

// The make-it-work measurement: oracle line boxes, padded the
// way a layout crop pads (4px sides, 8px top/bottom for
// ascender/descender room), read by the real engine. Exact
// strings logged; the two dual-dialogue lines (two columns in
// one oracle box) garble in the middle until layout splits
// them, and are counted honestly.
func TestOracleLinesGreedy(t *testing.T) {
	m := loadEng(t)
	img := loadPage(t)
	exact, dist, chars := 0, 0, 0
	for _, ol := range oracleLines(t) {
		line, _, err := m.RecognizeLine(cropPad(img, ol.box, 4, 8))
		if err != nil {
			t.Fatalf("%s: %v", ol.id, err)
		}
		d := levenshtein(line.Text, ol.text)
		dist += d
		chars += len([]rune(ol.text))
		if line.Text == ol.text {
			exact++
		}
		t.Logf("%s got %q want %q (edit %d)", ol.id, line.Text, ol.text, d)
	}
	cer := float64(dist) / float64(chars)
	t.Logf("exact %d/12 lines, CER %.4f (%d edits / %d chars)", exact, cer, dist, chars)
	if exact < 10 {
		t.Errorf("exact lines %d, want at least 10 of 12", exact)
	}
	// All 23 edits sit in the two dual-dialogue lines; the
	// ten single-column lines are exact (CER 0). Threshold
	// guards regression, not prettiness.
	if cer > 0.10 {
		t.Errorf("CER %.4f, want <= 0.10", cer)
	}
}

func TestForwardSoftmaxAndWhiteBlank(t *testing.T) {
	m := loadEng(t)
	white := image.NewRGBA(image.Rect(0, 0, 200, 36))
	for y := 0; y < 36; y++ {
		for x := 0; x < 200; x++ {
			white.Set(x, y, color.White)
		}
	}
	tensor, err := ExtractLine(white, m.InputHeight, m.XScale)
	if err != nil {
		t.Fatal(err)
	}
	probs, err := m.Forward(tensor)
	if err != nil {
		t.Fatal(err)
	}
	for ti, row := range probs {
		sum := 0.0
		for _, p := range row {
			sum += p
		}
		if math.Abs(sum-1) > 1e-9 {
			t.Fatalf("timestep %d softmax sums to %v", ti, sum)
		}
		best := 0
		for c, p := range row {
			if p > row[best] {
				best = c
			}
		}
		if best != m.Blank {
			t.Fatalf("white timestep %d argmax %d (p=%v), want blank %d", ti, best, row[best], m.Blank)
		}
	}
	line, _, err := m.RecognizeLine(white)
	if err != nil {
		t.Fatal(err)
	}
	if line.Text != "" {
		t.Errorf("white line read %q, want empty", line.Text)
	}
}

func TestDeterministic(t *testing.T) {
	m := loadEng(t)
	img := loadPage(t)
	ol := oracleLines(t)[2]
	a, _, err := m.RecognizeLine(cropPad(img, ol.box, 4, 8))
	if err != nil {
		t.Fatal(err)
	}
	b, _, err := m.RecognizeLine(cropPad(img, ol.box, 4, 8))
	if err != nil {
		t.Fatal(err)
	}
	if a.Text != b.Text || len(a.Chars) != len(b.Chars) {
		t.Fatalf("nondeterministic: %q vs %q", a.Text, b.Text)
	}
	for i := range a.Chars {
		if a.Chars[i] != b.Chars[i] {
			t.Fatalf("char %d differs: %+v vs %+v", i, a.Chars[i], b.Chars[i])
		}
	}
}

func TestLoadModelRejectsGarbage(t *testing.T) {
	if _, err := LoadModel([]byte("not traineddata")); err == nil {
		t.Error("garbage model loaded without error")
	}
}
