package tompouce

import (
	"context"
	"image"
	_ "image/png"
	"os"
	"strings"
	"testing"
)

func readFixture(t *testing.T, lang, modelPath, imgPath string) *Page {
	t.Helper()
	data, err := os.ReadFile(modelPath)
	if err != nil {
		t.Fatal(err)
	}
	f, err := os.Open(imgPath)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	img, _, err := image.Decode(f)
	if err != nil {
		t.Fatal(err)
	}
	o := &OCR{Language: lang, TrainingData: data}
	page, err := o.Read(context.Background(), img, nil)
	if err != nil {
		t.Fatal(err)
	}
	return page
}

func expectedText(t *testing.T, path string) string {
	t.Helper()
	b, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	return strings.TrimRight(string(b), "\n")
}

// fas is committed (431,500 B, identity recoder): it pins the
// blank-from-nullChar fix and RTL visual-to-logical decode.
// Lines read exact in logical order, DirectionRTL set, no
// Joined/Broken specials leak. fas-line2's expected text is
// the measured read-back: initial ا read as آ (model error,
// pinned so a change is noticed, not hidden); ZWNJ preserved.
func TestReadFasLinesRTL(t *testing.T) {
	for _, name := range []string{"fas-line1", "fas-line2"} {
		page := readFixture(t, "fa", "testdata/fas.traineddata",
			"testdata/"+name+".png")
		want := expectedText(t, "testdata/"+name+".txt")
		if got := strings.TrimSpace(page.Text()); got != want {
			t.Errorf("%s read %q, want %q", name, got, want)
		}
		if strings.Contains(page.Text(), "Broken") ||
			strings.Contains(page.Text(), "Joined") {
			t.Errorf("%s specials leaked: %q", name, page.Text())
		}
		lines := page.Lines()
		if len(lines) != 1 || lines[0].Direction != DirectionRTL {
			t.Errorf("%s lines %+v, want one DirectionRTL line", name, lines)
		}
		// Words in logical order: first word is the rightmost
		// on the image.
		words := page.Words()
		if len(words) >= 2 && words[0].Box.Min.X < words[len(words)-1].Box.Min.X {
			t.Errorf("%s word boxes not RTL-ordered: %v ... %v",
				name, words[0].Box, words[len(words)-1].Box)
		}
	}
}

// ara is recipe-only too (1.43 MB, 70% dictionary; same
// identity-recoder/blank-2 anatomy as fas, but input height
// 48 and Lfys64/Lfx192): its committed PNGs pin height-48
// reading and bidi digit runs — "2001" must stay 2001, naive
// reversal would give 1002. Expected texts are measured
// read-backs (ن read as ئ in المدينة, pinned). Charset gaps
// (no ، tatweel ZWNJ, Arabic-Indic digits mostly absent) are
// documented in testdata/README.md.
func TestReadAraRecipeModel(t *testing.T) {
	if _, err := os.Stat("testdata/ara.traineddata"); os.IsNotExist(err) {
		t.Skip("testdata/ara.traineddata absent (recipe in testdata/README.md)")
	}
	for _, name := range []string{"ara-line", "ara-digits", "ara-page"} {
		page := readFixture(t, "ar", "testdata/ara.traineddata",
			"testdata/"+name+".png")
		want := expectedText(t, "testdata/"+name+".txt")
		if got := strings.TrimSpace(page.Text()); got != want {
			t.Errorf("%s read %q, want %q", name, got, want)
		}
		for _, ln := range page.Lines() {
			if ln.Direction != DirectionRTL {
				t.Errorf("%s direction %v, want RTL", name, ln.Direction)
			}
		}
	}
}

// por/epo models are recipe-only (size; shape duplicates eng):
// pinned URL + sha256 in testdata/README.md, fetched to
// testdata/por.traineddata resp. epo.traineddata to run these.
// Absent model = skip, never a silent pass on the fixture PNGs
// (which are committed with expected texts regardless).
// epo-diacritics expected text is the measured read-back:
// ĥ read as h in both fonts tried (model confusion; ĥ is in
// the charset), every other diacritic exact.
func TestReadPorEpoRecipeModels(t *testing.T) {
	cases := []struct{ lang, model, img, txt string }{
		{"pt", "testdata/por.traineddata", "testdata/por-page.png", "testdata/por-page.txt"},
		{"eo", "testdata/epo.traineddata", "testdata/epo-line.png", "testdata/epo-line.txt"},
		{"eo", "testdata/epo.traineddata", "testdata/epo-diacritics.png", "testdata/epo-diacritics.txt"},
	}
	for _, c := range cases {
		t.Run(c.img, func(t *testing.T) {
			if _, err := os.Stat(c.model); os.IsNotExist(err) {
				t.Skipf("%s absent (recipe in testdata/README.md)", c.model)
			}
			page := readFixture(t, c.lang, c.model, c.img)
			want := expectedText(t, c.txt)
			if got := strings.TrimSpace(page.Text()); got != want {
				t.Errorf("%s read %q, want %q", c.img, got, want)
			}
			for _, ln := range page.Lines() {
				if ln.Direction != DirectionLTR {
					t.Errorf("%s direction %v, want LTR", c.img, ln.Direction)
				}
			}
		})
	}
}
