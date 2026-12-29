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

func TestSitelenPonaTags(t *testing.T) {
	for _, tag := range []string{
		"tok-Qabp", "tok-Qaap", "tok-Qpon", "tok-Spon",
		"tok-x-sitelen-pona", "tok-x-qpon",
		"tok-notLatn", "tok-notlatn", "tok-not-Latn",
	} {
		f, ok := tompouce.LanguageFallback(tag)
		if !ok || f.Tag != "tok-qabp" || f.Script != "Sitelen_Pona" {
			t.Errorf("LanguageFallback(%q) = %+v, %v; want tok-qabp Sitelen_Pona plan", tag, f, ok)
		}
		if hf, ok := tompouce.HeuristicFallback(tag); !ok || hf.Script != "Sitelen_Pona" {
			t.Errorf("HeuristicFallback(%q) = %+v, %v", tag, hf, ok)
		}
		pack, ok := tompouce.PackFor(tag)
		if !ok || pack.Profile == nil || pack.Dictionary == nil {
			t.Errorf("PackFor(%q) should return the bundled sitelen pona pack", tag)
		}
	}
	// Sitelen Sitelen: explicit Qabs, table-level support.
	f, ok := tompouce.LanguageFallback("tok-Qabs")
	if !ok || f.Script != "Sitelen_Sitelen" || len(f.Models) != 0 {
		t.Errorf("tok-Qabs = %+v, %v; want Sitelen_Sitelen, no models", f, ok)
	}
	if hf, ok := tompouce.HeuristicFallback("tok-Qabs"); !ok || hf.Script != "Sitelen_Sitelen" {
		t.Errorf("HeuristicFallback(tok-Qabs) = %+v, %v", hf, ok)
	}
	f, ok = tompouce.LanguageFallback("tok-Qabn")
	if !ok || f.Script != "Sitelen_Nimi" || len(f.Models) != 0 {
		t.Errorf("tok-Qabn = %+v, %v; want Sitelen_Nimi, no models", f, ok)
	}
	if hf, ok := tompouce.HeuristicFallback("tok-Qabn"); !ok || hf.Script != "Sitelen_Nimi" {
		t.Errorf("HeuristicFallback(tok-Qabn) = %+v, %v", hf, ok)
	}
	// Latin Toki Pona stays Latin.
	if f, _ := tompouce.LanguageFallback("tok"); f.Script != "Latin" {
		t.Errorf("tok script = %q, want Latin", f.Script)
	}
}

func TestSitelenPonaPackRead(t *testing.T) {
	pack, err := tompouce.SitelenPonaPack()
	if err != nil {
		t.Fatal(err)
	}
	if pack.Profile.Glyphs() != 148 || pack.Profile.Coverage() != 1 {
		t.Errorf("profile glyphs %d coverage %v, want 148 / 1",
			pack.Profile.Glyphs(), pack.Profile.Coverage())
	}
	if pack.Dictionary.Len() != 148 || !pack.Dictionary.ContainsIn("pona", "tok") {
		t.Errorf("dictionary %d words, pona present %v",
			pack.Dictionary.Len(), pack.Dictionary.ContainsIn("pona", "tok"))
	}

	f, err := os.Open("testdata/sitelen-pona-page.png")
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	img, _, err := image.Decode(f)
	if err != nil {
		t.Fatal(err)
	}
	page, err := tompouce.New().Read(context.Background(), img, pack.Options())
	if err != nil {
		t.Fatal(err)
	}
	// Default: Latin transcription; the drawn X is □.
	if got, want := page.Text(), "toki pona li pona\njan li sitelen e lipu □\n"; got != want {
		t.Errorf("read = %q, want %q (warnings %v)", got, want, page.Warnings)
	}
	joined := strings.Join(page.Warnings, " ")
	if !strings.Contains(joined, "coverage 9/10") || !strings.Contains(joined, "1 unknown") {
		t.Errorf("coverage warning missing: %v", page.Warnings)
	}
	for _, w := range page.Words() {
		if strings.ContainsRune(w.Text, '\U000F1954') {
			t.Errorf("PUA rune leaked into word text: %q", w.Text)
		}
	}
	if page.Language != "tok-Qabp" {
		t.Errorf("page language = %q, want tok-Qabp", page.Language)
	}
}

// fakeSitelenProfile is a synthetic second sitelen system:
// two pattern glyphs glossed as words, proving the union
// mechanism before a real sitelen sitelen/nimi chart exists.
func fakeSitelenProfile(t *testing.T, lang string, glyphs string, words []string) *tompouce.Profile {
	t.Helper()
	img := whiteImage(300, 80)
	gloss := map[rune]string{}
	charset := ""
	for i, r := range glyphs {
		drawGlyph(img, 10+i*60, 10, r, false)
		pua := rune(0xF1A00 + i)
		charset += string(pua)
		gloss[pua] = words[i]
	}
	p, err := tompouce.Learn(context.Background(), []tompouce.Reference{{
		Kind: tompouce.ReferenceChart, Image: img, Charset: charset,
		Language: lang, Script: "Sitelen_Sitelen", Gloss: gloss,
	}})
	if err != nil {
		t.Fatal(err)
	}
	return p
}

func TestSitelenUnionAttribution(t *testing.T) {
	fake := fakeSitelenProfile(t, "tok-Qabs", "cd", []string{"jan", "li"})
	pack, err := tompouce.SitelenUnionPack(fake)
	if err != nil {
		t.Fatal(err)
	}
	if pack.Language != "tok-notLatn" || !pack.Profile.Union {
		t.Fatalf("union pack language %q union %v", pack.Language, pack.Profile.Union)
	}
	f, err := os.Open("testdata/sitelen-pona-page.png")
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	img, _, err := image.Decode(f)
	if err != nil {
		t.Fatal(err)
	}
	page, err := tompouce.New().Read(context.Background(), img, pack.Options())
	if err != nil {
		t.Fatal(err)
	}
	if page.Language != "tok-Qabp" {
		t.Errorf("detected language = %q, want tok-Qabp (warnings %v)", page.Language, page.Warnings)
	}
	joined := strings.Join(page.Warnings, " ")
	if !strings.Contains(joined, "union recogniser") || !strings.Contains(joined, "tok-Qabs") {
		t.Errorf("union attribution warning missing: %v", page.Warnings)
	}
	for _, w := range page.Words() {
		if w.Text != "□" && w.Lang != "tok-Qabp" {
			t.Errorf("word %q lang %q, want tok-Qabp", w.Text, w.Lang)
		}
	}
}

func TestSitelenUnionMixedPage(t *testing.T) {
	a := fakeSitelenProfile(t, "tok-Qabp", "ab", []string{"toki", "pona"})
	b := fakeSitelenProfile(t, "tok-Qabs", "cd", []string{"jan", "li"})
	union, err := tompouce.UnionProfiles(a, b)
	if err != nil {
		t.Fatal(err)
	}
	img := whiteImage(400, 80)
	for i, r := range "acbd" { // pona, sitelen, pona, sitelen
		drawGlyph(img, 10+i*60, 10, r, false)
	}
	page, err := (&tompouce.OCR{Profile: union}).Read(context.Background(), img, nil)
	if err != nil {
		t.Fatal(err)
	}
	if got, want := page.Text(), "toki jan pona li\n"; got != want {
		t.Errorf("mixed read = %q, want %q (warnings %v)", got, want, page.Warnings)
	}
	wantLangs := []string{"tok-Qabp", "tok-Qabs", "tok-Qabp", "tok-Qabs"}
	for i, w := range page.Words() {
		if w.Lang != wantLangs[i] {
			t.Errorf("word %d %q lang %q, want %q", i, w.Text, w.Lang, wantLangs[i])
		}
	}
	joined := strings.Join(page.Warnings, " ")
	if !strings.Contains(joined, "tok-Qabp") || !strings.Contains(joined, "tok-Qabs") {
		t.Errorf("mixed vote warning missing: %v", page.Warnings)
	}
	// Explicit single-system profile restricts: sitelen glyphs
	// are not read as jan/li by the pona-only profile.
	page, err = (&tompouce.OCR{Profile: a}).Read(context.Background(), img, nil)
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(page.Text(), "jan") || strings.Contains(page.Text(), " li") {
		t.Errorf("restricted read leaked other system: %q", page.Text())
	}
}

func TestSitelenReadRouting(t *testing.T) {
	f, err := os.Open("testdata/sitelen-pona-page.png")
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	img, _, err := image.Decode(f)
	if err != nil {
		t.Fatal(err)
	}
	for _, lang := range []string{"tok-notLatn", "tok", "tok-Qabp"} {
		page, err := tompouce.New().Read(context.Background(), img,
			&tompouce.Options{Languages: []string{lang}})
		if err != nil {
			t.Fatal(err)
		}
		if !strings.Contains(page.Text(), "toki pona li pona") || page.Language != "tok-Qabp" {
			t.Errorf("lang %s: read %q language %q (warnings %v)",
				lang, page.Text(), page.Language, page.Warnings)
		}
	}
	// Bare tok on a Latin page falls through, not sitelen.
	lf, err := os.Open("testdata/page.png")
	if err != nil {
		t.Fatal(err)
	}
	defer lf.Close()
	limg, _, err := image.Decode(lf)
	if err != nil {
		t.Fatal(err)
	}
	page, err := tompouce.New().Read(context.Background(), limg,
		&tompouce.Options{Languages: []string{"tok"}})
	if err != nil {
		t.Fatal(err)
	}
	if page.Language == "tok-Qabp" {
		t.Errorf("Latin page attributed sitelen pona: %q %v", page.Text(), page.Warnings)
	}
	// PackFor routes notLatn to the union, Qabp to pona only.
	pack, ok := tompouce.PackFor("tok-notLatn")
	if !ok || pack.Language != "tok-notLatn" || !pack.Profile.Union {
		t.Errorf("PackFor(tok-notLatn) = %q union %v, %v", pack.Language, pack.Profile != nil && pack.Profile.Union, ok)
	}
	pack, ok = tompouce.PackFor("tok-Qabp")
	if !ok || pack.Language != "tok-Qabp" || pack.Profile.Union {
		t.Errorf("PackFor(tok-Qabp) = %q union %v, %v", pack.Language, pack.Profile != nil && pack.Profile.Union, ok)
	}
}

func TestSitelenDualOutput(t *testing.T) {
	pack, err := tompouce.SitelenPonaPack()
	if err != nil {
		t.Fatal(err)
	}
	f, err := os.Open("testdata/sitelen-pona-page.png")
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	img, _, err := image.Decode(f)
	if err != nil {
		t.Fatal(err)
	}
	cp := tompouce.SitelenPonaCodepoints()
	if len(cp) != 148 || len(tompouce.SitelenPonaWords()) != 148 {
		t.Fatalf("mapping table %d/%d, want 148/148", len(cp), len(tompouce.SitelenPonaWords()))
	}
	pua := func(words ...string) string {
		var rs []rune
		for _, w := range words {
			if w == "□" {
				rs = append(rs, '□')
			} else {
				rs = append(rs, cp[w])
			}
		}
		parts := make([]string, len(rs))
		for i, r := range rs {
			parts[i] = string(r)
		}
		return strings.Join(parts, " ")
	}
	wantLatin := "toki pona li pona\njan li sitelen e lipu □\n"
	wantPUA := pua("toki", "pona", "li", "pona") + "\n" +
		pua("jan", "li", "sitelen", "e", "lipu", "□") + "\n"

	for _, tc := range []struct {
		form     tompouce.OutputForm
		wantText string
	}{
		{tompouce.OutputTranscription, wantLatin},
		{tompouce.OutputScript, wantPUA},
		{tompouce.OutputBoth, wantLatin},
	} {
		opts := pack.Options()
		opts.OutputForm = tc.form
		page, err := tompouce.New().Read(context.Background(), img, opts)
		if err != nil {
			t.Fatal(err)
		}
		if page.Text() != tc.wantText {
			t.Errorf("form %s Text = %q, want %q", tc.form, page.Text(), tc.wantText)
		}
		if page.ScriptText() != wantPUA {
			t.Errorf("form %s ScriptText = %q, want %q", tc.form, page.ScriptText(), wantPUA)
		}
		if page.OutputForm != tc.form || page.Language != "tok-Qabp" {
			t.Errorf("form %s page form/lang = %s/%q", tc.form, page.OutputForm, page.Language)
		}
		w := page.Words()[0]
		if w.Transcription != "toki" || w.ScriptText != string(cp["toki"]) {
			t.Errorf("form %s word0 both = %q/%q", tc.form, w.Transcription, w.ScriptText)
		}
		if !strings.Contains(page.HOCR(), "lang=\"tok-Qabp\"") {
			t.Errorf("form %s hOCR lang missing tok-Qabp", tc.form)
		}
	}
	// Invalid form errors.
	opts := pack.Options()
	opts.OutputForm = tompouce.OutputForm(99)
	if _, err := tompouce.New().Read(context.Background(), img, opts); err == nil {
		t.Error("invalid OutputForm accepted")
	}
}

func TestSitelenConversionRoundTrip(t *testing.T) {
	latin := "toki pona li pona\njan li sitelen e lipu"
	pua := tompouce.LatinToSitelenPona(latin)
	if strings.Contains(pua, "toki") {
		t.Errorf("PUA still contains Latin word: %q", pua)
	}
	if got := tompouce.SitelenPonaToLatin(pua); got != latin {
		t.Errorf("round trip = %q, want %q", got, latin)
	}
	// Controls round-trip as ASCII equivalents.
	ctrl := "ma [kanata] pi (toki pona):"
	if got := tompouce.SitelenPonaToLatin(tompouce.LatinToSitelenPona(ctrl)); got != ctrl {
		t.Errorf("control round trip = %q, want %q", got, ctrl)
	}
	// Unknown PUA and unknown Latin words preserved, not dropped.
	unknown := string(rune(0xF19FF))
	if got := tompouce.SitelenPonaToLatin(unknown); got != unknown {
		t.Errorf("unknown PUA = %q, want preserved %q", got, unknown)
	}
	if got := tompouce.LatinToSitelenPona("Kanata"); got != "Kanata" {
		t.Errorf("unknown word = %q, want preserved", got)
	}
}
