// Package score measures OCR output against an expected transcript:
// word precision/recall/F1, character error rate, and hOCR structural
// validity. It is the progress meter for tracing tompouce: the
// nonsense baseline scores near zero on words and passes structure,
// and every tracing slice must move the numbers up, never down.
package score

import (
	"fmt"
	"html"
	"image"
	"regexp"
	"strconv"
	"strings"
)

// Report is one measurement.
type Report struct {
	// Word precision, recall and F1 over word multisets (exact,
	// case-sensitive). Both sides empty scores 1; one side empty
	// scores 0.
	Precision, Recall, F1 float64
	// CER is character error rate: Levenshtein distance over runes,
	// whitespace-collapsed, normalised by the expected length.
	// 0 is perfect; the nonsense baseline sits near 1.
	CER                              float64
	ExpectedWords, GotWords, Matched int
	Structure                        Structure
	// Problems names every structural defect found, in order.
	Problems []string
}

// Structure is the hOCR shape check, independent of whether the
// words are right: a downstream reader must be able to parse it.
type Structure struct {
	// PageOK: an ocr_page bbox is present and, when a page size
	// was given to check against, matches it.
	PageOK bool
	// BoxesInside: every line and word box lies inside the page.
	BoxesInside bool
	// ConfPresent: every word carries an x_wconf.
	ConfPresent  bool
	Lines, Words int
}

// Valid is whether the hOCR shape is sound: page present, boxes
// inside, confidences present, at least one line and one word.
func (s Structure) Valid() bool {
	return s.PageOK && s.BoxesInside && s.ConfPresent && s.Lines > 0 && s.Words > 0
}

func (r Report) String() string {
	return fmt.Sprintf("word P=%.3f R=%.3f F1=%.3f (%d/%d words matched) CER=%.3f structure valid=%v lines=%d words=%d problems=%v",
		r.Precision, r.Recall, r.F1, r.Matched, r.ExpectedWords, r.CER,
		r.Structure.Valid(), r.Structure.Lines, r.Structure.Words, r.Problems)
}

var (
	pageRe = regexp.MustCompile(`class=['"]ocr_page['"][^>]*>`)
	bboxRe = regexp.MustCompile(`bbox (\d+) (\d+) (\d+) (\d+)`)
	lineRe = regexp.MustCompile(`class=['"]ocr_(?:line|caption|header|textfloat)['"][^>]*title=['"]bbox (\d+) (\d+) (\d+) (\d+)([^'"]*)`)
	wordRe = regexp.MustCompile(`(?s)class=['"]ocrx_word['"][^>]*title=['"]bbox (\d+) (\d+) (\d+) (\d+)([^'"]*)['"][^>]*>(.*?)</span>`)
	tagsRe = regexp.MustCompile(`<[^>]*>`)
	confRe = regexp.MustCompile(`x_wconf (\d+)`)
)

// Words extracts the word texts from hOCR, in document order.
func Words(hocr string) []string {
	var ws []string
	for _, m := range wordRe.FindAllStringSubmatch(hocr, -1) {
		text := strings.TrimSpace(html.UnescapeString(tagsRe.ReplaceAllString(m[6], "")))
		if text != "" {
			ws = append(ws, text)
		}
	}
	return ws
}

// HOCR scores hOCR output against the expected transcript. If page
// is non-empty, the ocr_page bbox must match it; if page is empty,
// boxes are checked against the declared ocr_page bbox itself.
func HOCR(expected, hocr string, page image.Rectangle) Report {
	r := Text(expected, strings.Join(Words(hocr), " "))
	r.Structure, r.Problems = checkStructure(hocr, page)
	return r
}

// Text scores plain text output against the expected transcript.
// Structure is left zero: plain text has none to check.
func Text(expected, got string) Report {
	exp := strings.Fields(expected)
	gotWords := strings.Fields(got)
	matched := multisetMatch(exp, gotWords)
	r := Report{
		ExpectedWords: len(exp),
		GotWords:      len(gotWords),
		Matched:       matched,
		CER:           cer(normalise(expected), normalise(got)),
	}
	switch {
	case len(exp) == 0 && len(gotWords) == 0:
		r.Precision, r.Recall, r.F1 = 1, 1, 1
	case len(exp) == 0 || len(gotWords) == 0:
		// One side empty: all zero.
	default:
		r.Precision = float64(matched) / float64(len(gotWords))
		r.Recall = float64(matched) / float64(len(exp))
		if r.Precision+r.Recall > 0 {
			r.F1 = 2 * r.Precision * r.Recall / (r.Precision + r.Recall)
		}
	}
	return r
}

func multisetMatch(expected, got []string) int {
	counts := make(map[string]int, len(expected))
	for _, w := range expected {
		counts[w]++
	}
	matched := 0
	for _, w := range got {
		if counts[w] > 0 {
			counts[w]--
			matched++
		}
	}
	return matched
}

func normalise(s string) string {
	return strings.Join(strings.Fields(s), " ")
}

func cer(expected, got string) float64 {
	e, g := []rune(expected), []rune(got)
	if len(e) == 0 {
		if len(g) == 0 {
			return 0
		}
		return 1
	}
	return float64(levenshtein(e, g)) / float64(len(e))
}

func levenshtein(a, b []rune) int {
	prev := make([]int, len(b)+1)
	for j := range prev {
		prev[j] = j
	}
	for i := 1; i <= len(a); i++ {
		cur := make([]int, len(b)+1)
		cur[0] = i
		for j := 1; j <= len(b); j++ {
			cost := 1
			if a[i-1] == b[j-1] {
				cost = 0
			}
			cur[j] = min(prev[j]+1, cur[j-1]+1, prev[j-1]+cost)
		}
		prev = cur
	}
	return prev[len(b)]
}

func checkStructure(hocr string, page image.Rectangle) (Structure, []string) {
	var s Structure
	var problems []string
	declared := image.Rectangle{}
	if m := bboxRe.FindStringSubmatch(pageRe.FindString(hocr)); m == nil {
		problems = append(problems, "no ocr_page bbox")
	} else {
		declared = rect(m[1], m[2], m[3], m[4])
		s.PageOK = true
		if !page.Empty() && declared != page {
			s.PageOK = false
			problems = append(problems, fmt.Sprintf("ocr_page bbox %v does not match page %v", declared, page))
		}
	}
	bounds := declared
	if !page.Empty() {
		bounds = page
	}
	s.BoxesInside = true
	s.ConfPresent = true
	for _, m := range lineRe.FindAllStringSubmatch(hocr, -1) {
		s.Lines++
		if box := rect(m[1], m[2], m[3], m[4]); !box.In(bounds) {
			s.BoxesInside = false
			problems = append(problems, fmt.Sprintf("line box %v outside page %v", box, bounds))
		}
	}
	for _, m := range wordRe.FindAllStringSubmatch(hocr, -1) {
		s.Words++
		if box := rect(m[1], m[2], m[3], m[4]); !box.In(bounds) {
			s.BoxesInside = false
			problems = append(problems, fmt.Sprintf("word box %v outside page %v", box, bounds))
		}
		if !confRe.MatchString(m[5]) {
			s.ConfPresent = false
			problems = append(problems, "word without x_wconf")
		}
	}
	if s.Lines == 0 {
		problems = append(problems, "no ocr_line spans")
	}
	if s.Words == 0 {
		problems = append(problems, "no ocrx_word spans")
	}
	return s, problems
}

func rect(x0, y0, x1, y1 string) image.Rectangle {
	atoi := func(s string) int { n, _ := strconv.Atoi(s); return n }
	return image.Rect(atoi(x0), atoi(y0), atoi(x1), atoi(y1))
}
