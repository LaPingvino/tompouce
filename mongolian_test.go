package tompouce_test

import (
	"context"
	"image"
	"image/png"
	"os"
	"strings"
	"testing"

	"github.com/LaPingvino/tompouce"
)

func mongolianPage(t *testing.T) image.Image {
	t.Helper()
	f, err := os.Open("testdata/mongolian-page.png")
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	img, err := png.Decode(f)
	if err != nil {
		t.Fatal(err)
	}
	return img
}

// The bundled profile reads the rendered page back: columns
// left-to-right, words top-to-bottom, exact Mongolian
// transcription (uu reads as ᠣᠣ: o/u share a glyph, canonical
// o, alternative on the char), unknown X as □.
func TestMongolianPageReadBack(t *testing.T) {
	page, err := tompouce.New().Read(context.Background(), mongolianPage(t),
		&tompouce.Options{Languages: []string{"mn-Mong"}})
	if err != nil {
		t.Fatal(err)
	}
	if page.Language != "mn-Mong" {
		t.Errorf("page language = %q, want mn-Mong", page.Language)
	}
	var cols []string
	for _, l := range page.Lines() {
		if l.Direction != tompouce.DirectionVertical {
			t.Errorf("line direction = %v, want vertical", l.Direction)
		}
		var words []string
		for _, w := range l.Words {
			words = append(words, w.Text)
		}
		cols = append(cols, strings.Join(words, " "))
	}
	want := []string{
		"ᠮᠣᠩᠭᠣᠯ ᠪᠢᠴᠢᠭ",
		"ᠰᠠᠶᠢᠨ ᠪᠠᠶᠢᠨᠠ ᠣᠣ",
		"ᠨᠠᠷᠠ ᠰᠠᠷᠠ □",
	}
	if len(cols) != len(want) {
		t.Fatalf("columns = %q, want %q (warnings %v)", cols, want, page.Warnings)
	}
	for i := range want {
		if cols[i] != want[i] {
			t.Errorf("column %d = %q, want %q", i, cols[i], want[i])
		}
	}
	joined := strings.Join(page.Warnings, "\n")
	for _, frag := range []string{"column-slice", "coverage", "1 unknown", "ambiguous"} {
		if !strings.Contains(joined, frag) {
			t.Errorf("warnings missing %q:\n%s", frag, joined)
		}
	}
	// The uu word: canonical o, u in alternatives.
	for _, w := range page.Words() {
		if w.Text == "ᠣᠣ" {
			found := false
			for _, c := range w.Chars {
				for _, a := range c.Alternatives {
					if a.Text == "ᠤ" {
						found = true
					}
				}
			}
			if !found {
				t.Errorf("uu word chars lack ᠤ alternative: %+v", w.Chars)
			}
		}
	}
}

func TestMongolianPackAndProfile(t *testing.T) {
	pack, ok := tompouce.PackFor("mn-Mong")
	if !ok || pack.Profile == nil {
		t.Fatalf("PackFor(mn-Mong) = %+v, %v", pack, ok)
	}
	if pack.Language != "mn-Mong" || pack.Script != "Mongolian" {
		t.Errorf("pack = %q %q", pack.Language, pack.Script)
	}
	p := pack.Profile
	if !p.ColumnSlice || p.Direction != tompouce.DirectionVertical {
		t.Errorf("profile columnSlice=%v direction=%v", p.ColumnSlice, p.Direction)
	}
	if p.Glyphs() != 174 {
		t.Errorf("templates = %d, want 174", p.Glyphs())
	}
	if cov := p.Coverage(); cov != 1 {
		t.Errorf("charset coverage = %v, missing %q", cov, string(p.Missing()))
	}
	// Round-trip through JSON keeps column-slice reading.
	var sb strings.Builder
	if err := p.Save(&sb); err != nil {
		t.Fatal(err)
	}
	loaded, err := tompouce.LoadProfile(strings.NewReader(sb.String()))
	if err != nil {
		t.Fatal(err)
	}
	if !loaded.ColumnSlice || loaded.Glyphs() != p.Glyphs() {
		t.Errorf("round-trip lost column slice: %v %d", loaded.ColumnSlice, loaded.Glyphs())
	}
	page, err := tompouce.New().Read(context.Background(), mongolianPage(t),
		&tompouce.Options{Profile: loaded})
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(page.Text(), "ᠮᠣᠩᠭᠣᠯ") {
		t.Errorf("round-tripped profile read %q", page.Text())
	}
	// Fallback note names the bundled route; no traineddata
	// model is invented.
	f, ok := tompouce.LanguageFallback("mn-Mong")
	if !ok || len(f.Models) != 0 || !strings.Contains(f.Note, "MongolianPack") {
		t.Errorf("fallback = %+v", f)
	}
}
