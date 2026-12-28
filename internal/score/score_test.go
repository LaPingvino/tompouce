package score_test

import (
	"image"
	"testing"

	"github.com/LaPingvino/tompouce/internal/score"
)

const goodHOCR = `<div class='ocr_page' title='bbox 0 0 850 1100'>
<span class='ocr_line' title="bbox 100 100 400 130; baseline 0 -2; x_size 30">
<span class='ocrx_word' title='bbox 100 100 200 130; x_wconf 96'>INT.</span>
<span class='ocrx_word' title='bbox 210 100 400 130; x_wconf 91'>OFFICE</span>
</span></div>`

var page = image.Rect(0, 0, 850, 1100)

func TestPerfectMatch(t *testing.T) {
	r := score.HOCR("INT. OFFICE", goodHOCR, page)
	if r.Precision != 1 || r.Recall != 1 || r.F1 != 1 || r.CER != 0 {
		t.Errorf("perfect match scored %s", r)
	}
	if !r.Structure.Valid() || len(r.Problems) != 0 {
		t.Errorf("perfect structure flagged: %s", r)
	}
}

// Tesseract's own ocr_page title carries a quoted image name before
// the bbox; the scorer must still find the page box.
func TestOracleStylePageTitle(t *testing.T) {
	hocr := `<div class='ocr_page' id='page_1' title='image "unknown"; bbox 0 0 850 1100; ppageno 0; scan_res 70 70'>` +
		`<span class='ocr_line' title="bbox 100 100 400 130; x_size 30">` +
		`<span class='ocrx_word' title='bbox 100 100 400 130; x_wconf 95'>INT.</span></span></div>`
	if r := score.HOCR("INT.", hocr, page); !r.Structure.Valid() {
		t.Errorf("oracle-style page title scored %s", r)
	}
}

func TestEmptyOutput(t *testing.T) {
	r := score.Text("INT. OFFICE", "")
	if r.F1 != 0 || r.Precision != 0 || r.Recall != 0 || r.CER != 1 {
		t.Errorf("empty output scored %s", r)
	}
	r = score.HOCR("INT. OFFICE", "", page)
	if r.F1 != 0 || r.Structure.Valid() {
		t.Errorf("empty hOCR scored %s", r)
	}
	if r := score.Text("", ""); r.F1 != 1 || r.CER != 0 {
		t.Errorf("both empty scored %s", r)
	}
}

func TestNonsenseScoresNearZeroButValidShape(t *testing.T) {
	hocr := `<div class='ocr_page' title='bbox 0 0 850 1100'>
<span class='ocr_line' title="bbox 100 100 700 900; x_size 800">
<span class='ocrx_word' title='bbox 100 100 700 900; x_wconf 0'>tompouce</span>
</span></div>`
	r := score.HOCR("INT. OFFICE KITCHEN - DAY", hocr, page)
	if r.F1 != 0 || r.CER < 0.9 {
		t.Errorf("nonsense scored %s", r)
	}
	if !r.Structure.Valid() {
		t.Errorf("nonsense shape should pass structure: %s", r)
	}
}

func TestMultisetAndCER(t *testing.T) {
	// Duplicates count: one of two ANNA matched, BRAM extra.
	r := score.Text("ANNA ANNA BRAM", "ANNA BRAM BRAM")
	if r.Matched != 2 || r.Precision != 2.0/3 || r.Recall != 2.0/3 {
		t.Errorf("multiset scored %s", r)
	}
	if r := score.Text("kitten", "sitting"); r.CER != 3.0/6 {
		t.Errorf("kitten/sitting CER = %v, want 0.5", r.CER)
	}
	// Whitespace is collapsed before CER.
	if r := score.Text("INT.  OFFICE\n", "INT. OFFICE"); r.CER != 0 {
		t.Errorf("whitespace CER = %v", r.CER)
	}
}

func TestStructureDefects(t *testing.T) {
	cases := map[string]string{
		"no words": `<div class='ocr_page' title='bbox 0 0 850 1100'>
			<span class='ocr_line' title="bbox 100 100 400 130; x_size 30"></span></div>`,
		"word outside page": `<div class='ocr_page' title='bbox 0 0 850 1100'>
			<span class='ocr_line' title="bbox 100 100 900 130; x_size 30">
			<span class='ocrx_word' title='bbox 100 100 900 130; x_wconf 50'>WIDE</span></span></div>`,
		"no confidence": `<div class='ocr_page' title='bbox 0 0 850 1100'>
			<span class='ocr_line' title="bbox 100 100 400 130; x_size 30">
			<span class='ocrx_word' title='bbox 100 100 400 130'>INT.</span></span></div>`,
		"wrong page size": `<div class='ocr_page' title='bbox 0 0 100 100'>
			<span class='ocr_line' title="bbox 10 10 90 30; x_size 20">
			<span class='ocrx_word' title='bbox 10 10 90 30; x_wconf 50'>INT.</span></span></div>`,
	}
	for name, hocr := range cases {
		if r := score.HOCR("INT.", hocr, page); r.Structure.Valid() || len(r.Problems) == 0 {
			t.Errorf("%s: structure passed but should not: %s", name, r)
		}
	}
}
