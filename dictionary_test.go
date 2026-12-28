package tompouce_test

import (
	"bytes"
	"context"
	"os"
	"strings"
	"testing"

	"github.com/LaPingvino/tompouce"
)

func TestDictionaryBasics(t *testing.T) {
	d := tompouce.BuildWeightedDictionary([]tompouce.DictEntry{
		{Word: "the", Weight: 1000},
		{Word: "cat", Weight: 10},
		{Word: "cats", Weight: 5},
		{Word: "dog", Weight: 10},
		{Word: "cat", Weight: 10}, // duplicate merges: cat = 20
		{Word: "", Weight: 5},
	})
	if d.Len() != 4 {
		t.Fatalf("Len %d, want 4", d.Len())
	}
	for _, w := range []string{"the", "cat", "cats", "dog"} {
		if !d.Contains(w) {
			t.Errorf("Contains(%q) false", w)
		}
	}
	for _, w := range []string{"The", "ca", "zebra", ""} {
		if d.Contains(w) {
			t.Errorf("Contains(%q) true, want false", w)
		}
	}
	if !d.HasPrefix("ca") || !d.HasPrefix("") || d.HasPrefix("z") {
		t.Errorf("HasPrefix wrong: ca=%v empty=%v z=%v",
			d.HasPrefix("ca"), d.HasPrefix(""), d.HasPrefix("z"))
	}
	if got := d.Completions("ca", 0); len(got) != 2 || got[0] != "cat" || got[1] != "cats" {
		t.Errorf("Completions(ca) = %v", got)
	}
	if got := d.Completions("ca", 1); len(got) != 1 {
		t.Errorf("Completions(ca,1) = %v", got)
	}
	// Score/Bonus ordering: frequent > merged > rare > absent.
	if !(d.Bonus("the") > d.Bonus("cat") && d.Bonus("cat") > d.Bonus("cats") &&
		d.Bonus("cats") > d.Bonus("zebra")) {
		t.Errorf("Bonus ordering: the=%v cat=%v cats=%v zebra=%v",
			d.Bonus("the"), d.Bonus("cat"), d.Bonus("cats"), d.Bonus("zebra"))
	}
	if _, ok := d.Score("zebra"); ok {
		t.Errorf("Score(zebra) present, want absent")
	}
	// Add/Merge do not mutate the receiver.
	d2 := d.Add("zebra").Merge(tompouce.BuildDictionary([]string{"yak"}))
	if d.Contains("zebra") || !d2.Contains("zebra") || !d2.Contains("yak") {
		t.Errorf("Add/Merge mutation or loss: d zebra=%v d2 zebra=%v yak=%v",
			d.Contains("zebra"), d2.Contains("zebra"), d2.Contains("yak"))
	}
	var nilDict *tompouce.Dictionary
	if nilDict.Len() != 0 || nilDict.Contains("the") || nilDict.Bonus("the") != 0 {
		t.Errorf("nil Dictionary should be safe and empty")
	}
}

func TestDictionaryPrune(t *testing.T) {
	d := tompouce.BuildWeightedDictionary([]tompouce.DictEntry{
		{Word: "the", Weight: 100},
		{Word: "cat", Weight: 10},
		{Word: "cats", Weight: 5},
		{Word: "éclair", Weight: 50},
		{Word: "a", Weight: 1},
	})
	if got := d.Prune(tompouce.PruneOptions{MaxWords: 2}); got.Len() != 2 ||
		!got.Contains("the") || !got.Contains("éclair") {
		t.Errorf("MaxWords prune = %v", got.Words())
	}
	if got := d.Prune(tompouce.PruneOptions{MinWeight: 10}); got.Len() != 3 {
		t.Errorf("MinWeight prune = %v", got.Words())
	}
	ascii := "abcdefghijklmnopqrstuvwxyz"
	if got := d.Prune(tompouce.PruneOptions{Charset: ascii}); got.Contains("éclair") || got.Len() != 4 {
		t.Errorf("Charset prune = %v", got.Words())
	}
	if got := d.Prune(tompouce.PruneOptions{MaxLength: 3, MinLength: 2}); got.Len() != 2 {
		t.Errorf("Length prune = %v", got.Words())
	}
	if d.Len() != 5 {
		t.Errorf("Prune mutated receiver: %d", d.Len())
	}
}

func TestDictionarySaveLoad(t *testing.T) {
	for _, d := range []*tompouce.Dictionary{
		tompouce.BuildDictionary([]string{"the", "cat", "cats", "dog", "éclair"}),
		tompouce.BuildWeightedDictionary([]tompouce.DictEntry{
			{Word: "the", Weight: 1000}, {Word: "cat", Weight: 2.5},
		}),
		tompouce.BuildDictionary(nil),
	} {
		var buf bytes.Buffer
		if err := d.Save(&buf); err != nil {
			t.Fatal(err)
		}
		back, err := tompouce.LoadDictionary(&buf)
		if err != nil {
			t.Fatal(err)
		}
		if back.Len() != d.Len() {
			t.Fatalf("round trip Len %d, want %d", back.Len(), d.Len())
		}
		for _, e := range d.Entries() {
			if !back.Contains(e.Word) {
				t.Errorf("round trip lost %q", e.Word)
			}
			if s, _ := back.Score(e.Word); s != mustScore(t, d, e.Word) {
				// Weights quantize to thousandths; these are exact.
				t.Errorf("round trip Score(%q) %v, want %v", e.Word, s, mustScore(t, d, e.Word))
			}
		}
	}
	if _, err := tompouce.LoadDictionary(strings.NewReader("nope")); err == nil {
		t.Errorf("LoadDictionary accepted bad magic")
	}
	if _, err := tompouce.LoadDictionary(strings.NewReader("TPD1garbage")); err == nil {
		t.Errorf("LoadDictionary accepted corrupt stream")
	}
}

func mustScore(t *testing.T, d *tompouce.Dictionary, w string) float64 {
	t.Helper()
	s, ok := d.Score(w)
	if !ok {
		t.Fatalf("Score(%q) absent", w)
	}
	return s
}

func TestParseWordListAndHunspell(t *testing.T) {
	// Example Tetum word list (a dozen real words, labelled
	// example — not a bundled dictionary).
	tetum := "# example\n" +
		"ha'u\nó\nnia\nami\nimi\nsira\numa\nbee\nloron\nkalan\ndi'ak\t50\nobrigadu\n"
	d, err := tompouce.ParseWordList(strings.NewReader(tetum))
	if err != nil {
		t.Fatal(err)
	}
	if d.Len() != 12 || !d.Contains("uma") || !d.Contains("bee") {
		t.Errorf("Tetum example: %d words %v", d.Len(), d.Words())
	}
	if !(d.Bonus("di'ak") > d.Bonus("uma")) {
		t.Errorf("frequency should raise Bonus")
	}
	// Example Toki Pona words with the fallback charset prune.
	tok, err := tompouce.ParseWordList(strings.NewReader(
		"mi\nsina\nona\npona\nike\ntelo\nkili\nsuno\nmun\ntomo\njan\ntoki\nwawa\nsuli\n"))
	if err != nil {
		t.Fatal(err)
	}
	pack, ok := tompouce.PackFor("tok")
	if !ok || pack.Charset == "" {
		t.Fatalf("PackFor(tok) = %+v, %v", pack, ok)
	}
	pack.Dictionary = tok.Prune(tompouce.PruneOptions{Charset: pack.Charset})
	if pack.Dictionary.Len() != 14 {
		t.Errorf("tok pack dictionary %d words after charset prune, want 14", pack.Dictionary.Len())
	}
	opts := pack.Options()
	if opts.Dictionary != pack.Dictionary || opts.Charset != pack.Charset ||
		len(opts.Languages) != 1 || opts.Languages[0] != "tok" {
		t.Errorf("pack Options = %+v", opts)
	}
	// Hunspell .dic basics: count header, /flags stripped.
	hun, err := tompouce.ParseWordList(strings.NewReader("3\ncat/S\ndog/GS\nzebra\n"))
	if err != nil {
		t.Fatal(err)
	}
	if hun.Len() != 3 || !hun.Contains("cat") || hun.Contains("cats") {
		t.Errorf("hunspell import = %v (affix expansion must not happen)", hun.Words())
	}
}

func TestDictionaryWarningAndLexicon(t *testing.T) {
	img := fixture(t)
	d := tompouce.BuildDictionary([]string{"kitchen", "biscuit"})
	page, err := (&tompouce.OCR{Dictionary: d}).Read(context.Background(), img,
		&tompouce.Options{Lexicon: []string{"tompouce"}})
	if err != nil {
		t.Fatal(err)
	}
	joined := strings.Join(page.Warnings, " | ")
	if !strings.Contains(joined, "dictionary of 3 words") ||
		!strings.Contains(joined, "no effect claimed") {
		t.Errorf("warnings should name dictionary + lexicon honestly: %v", page.Warnings)
	}
}

// The extract-and-rebuild measurement behind the dawg-bulk
// question: eng system dawg bytes vs the same words rebuilt as
// a tompouce Dictionary, and pruned variants. The dawg carries
// no frequencies, so prunes here are by charset/length, never
// a claimed frequency cut.
func TestModelDictionarySizes(t *testing.T) {
	data, err := os.ReadFile("testdata/eng.traineddata")
	if err != nil {
		t.Fatal(err)
	}
	d, err := tompouce.ModelDictionary(data)
	if err != nil {
		t.Fatal(err)
	}
	if d.Len() != 338080 {
		t.Fatalf("extracted %d words, want 338080", d.Len())
	}
	for _, w := range []string{"the", "hello", "screenplay", "dictionary"} {
		if !d.Contains(w) {
			t.Errorf("extracted dictionary missing %q", w)
		}
	}
	if d.Contains("tompouce") {
		t.Errorf("extracted dictionary should not contain tompouce")
	}
	const dawgBytes = 3694794
	save := func(dict *tompouce.Dictionary) int {
		var buf bytes.Buffer
		if err := dict.Save(&buf); err != nil {
			t.Fatal(err)
		}
		// Round-trip at scale too.
		back, err := tompouce.LoadDictionary(bytes.NewReader(buf.Bytes()))
		if err != nil {
			t.Fatal(err)
		}
		if back.Len() != dict.Len() {
			t.Fatalf("round trip %d words, want %d", back.Len(), dict.Len())
		}
		return buf.Len()
	}
	asciiLetters := "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ'-"
	variants := []struct {
		name string
		dict *tompouce.Dictionary
	}{
		{"all extracted", d},
		{"ascii letters/apos/hyphen", d.Prune(tompouce.PruneOptions{Charset: asciiLetters})},
		{"length<=8", d.Prune(tompouce.PruneOptions{MaxLength: 8})},
		{"length<=6", d.Prune(tompouce.PruneOptions{MaxLength: 6})},
	}
	t.Logf("eng system dawg: %d bytes, %d words, %.2f bytes/word",
		dawgBytes, d.Len(), float64(dawgBytes)/float64(d.Len()))
	for _, v := range variants {
		size := save(v.dict)
		t.Logf("rebuilt %-26s %6d words  %7d bytes  %.2f bytes/word  %.1f%% of dawg",
			v.name, v.dict.Len(), size, float64(size)/float64(v.dict.Len()),
			100*float64(size)/dawgBytes)
		if v.name == "all extracted" && size >= dawgBytes {
			t.Errorf("rebuilt dictionary %d bytes not smaller than dawg %d", size, dawgBytes)
		}
	}
}

func TestMergedMultiLanguage(t *testing.T) {
	// Shared spellings stored once, per-language weights.
	d := tompouce.BuildDictionary([]string{"hotel", "radio", "cat"}).AsLanguage("en").
		AddLanguage("eo", []string{"hotelo", "radio", "kato"}).
		AddWeightedLanguage("tet", []tompouce.DictEntry{
			{Word: "hotel", Weight: 50}, {Word: "uma", Weight: 10},
		})
	if d.Len() != 6 { // hotel, radio, cat, hotelo, kato, uma
		t.Fatalf("merged Len %d, want 6 distinct spellings: %v", d.Len(), d.Words())
	}
	if got := d.Languages(); len(got) != 3 || got[0] != "en" || got[1] != "eo" || got[2] != "tet" {
		t.Errorf("Languages %v", got)
	}
	if d.LenIn("en") != 3 || d.LenIn("eo") != 3 || d.LenIn("tet") != 2 {
		t.Errorf("LenIn en=%d eo=%d tet=%d", d.LenIn("en"), d.LenIn("eo"), d.LenIn("tet"))
	}
	if !d.ContainsIn("hotel", "tet") || d.ContainsIn("uma", "en") || !d.Contains("uma") {
		t.Errorf("ContainsIn wrong")
	}
	tagged := d.CompletionsTagged("hot", 0)
	if len(tagged) != 3 { // hotel/en, hotel/tet, hotelo/eo
		t.Errorf("CompletionsTagged(hot) = %v", tagged)
	}
	// Language prior reweights: hotel is likelier Tetum here
	// (weight 5 of a small list) than English.
	if !(d.BonusIn("hotel", "tet") > d.BonusIn("hotel", "en")) {
		t.Errorf("BonusIn hotel tet=%v en=%v", d.BonusIn("hotel", "tet"), d.BonusIn("hotel", "en"))
	}
	priorTet := d.WeightedBonus("hotel", map[string]float64{"tet": 0.9, "en": 0.1})
	priorEn := d.WeightedBonus("hotel", map[string]float64{"tet": 0.1, "en": 0.9})
	if !(priorTet > priorEn) {
		t.Errorf("WeightedBonus prior tet=%v en=%v", priorTet, priorEn)
	}
	// Round trip preserves per-language weights and scores.
	var buf bytes.Buffer
	if err := d.Save(&buf); err != nil {
		t.Fatal(err)
	}
	back, err := tompouce.LoadDictionary(bytes.NewReader(buf.Bytes()))
	if err != nil {
		t.Fatal(err)
	}
	if back.Len() != d.Len() || len(back.Languages()) != 3 {
		t.Fatalf("merged round trip Len %d langs %v", back.Len(), back.Languages())
	}
	for _, lang := range []string{"en", "eo", "tet"} {
		for _, w := range d.Words() {
			if back.ContainsIn(w, lang) != d.ContainsIn(w, lang) {
				t.Errorf("round trip ContainsIn(%q,%q) changed", w, lang)
			}
			if back.BonusIn(w, lang) != d.BonusIn(w, lang) {
				t.Errorf("round trip BonusIn(%q,%q) %v, want %v",
					w, lang, back.BonusIn(w, lang), d.BonusIn(w, lang))
			}
		}
	}
	// Prune to one language.
	onlyTet := d.Prune(tompouce.PruneOptions{Languages: []string{"tet"}})
	if onlyTet.Len() != 2 || len(onlyTet.Languages()) != 1 {
		t.Errorf("prune to tet = %v %v", onlyTet.Words(), onlyTet.Languages())
	}
}

// Merged-vs-separate size measurement. No second real word
// list is installed on this system (no hunspell/myspell/dict
// directories), so: (a) eng extracted + tiny example tet/tok/eo
// lists — honest, shows almost nothing at that scale; (b) a
// labelled simulation: a second 48k-word list made of every
// 7th eng word, standing in for a cognate/loanword-heavy
// language whose spellings largely already exist in the base.
// The saving there is the shared-spelling effect, measured.
func TestMergedVsSeparateSizes(t *testing.T) {
	data, err := os.ReadFile("testdata/eng.traineddata")
	if err != nil {
		t.Fatal(err)
	}
	eng, err := tompouce.ModelDictionary(data)
	if err != nil {
		t.Fatal(err)
	}
	eng = eng.AsLanguage("en")
	save := func(d *tompouce.Dictionary) int {
		var buf bytes.Buffer
		if err := d.Save(&buf); err != nil {
			t.Fatal(err)
		}
		return buf.Len()
	}
	// (a) Example lists (labelled examples, a dozen-ish words).
	tet := tompouce.BuildDictionary([]string{
		"ha'u", "ó", "nia", "ami", "imi", "sira", "uma", "bee",
		"loron", "kalan", "di'ak", "obrigadu", "hotel", "radio",
	}).AsLanguage("tet")
	tok := tompouce.BuildDictionary([]string{
		"mi", "sina", "ona", "pona", "ike", "telo", "kili",
		"suno", "mun", "tomo", "jan", "toki", "wawa", "suli",
	}).AsLanguage("tok")
	eo := tompouce.BuildDictionary([]string{
		"hotelo", "radio", "kato", "hundo", "domo", "akvo",
		"suno", "luno", "libro", "lingvo", "mondo", "paco",
	}).AsLanguage("eo")
	separate := save(eng) + save(tet) + save(tok) + save(eo)
	merged := eng.Merge(tet).Merge(tok).Merge(eo)
	mergedSize := save(merged)
	t.Logf("eng + example tet/tok/eo: separate %d bytes, merged %d bytes (%d spellings, langs %v)",
		separate, mergedSize, merged.Len(), merged.Languages())
	// Honest at this scale: merging three dozen-word example
	// lists into a 338k base costs slightly more than three
	// tiny separate files (language table + base bitmap). The
	// merged win needs a substantial second list — see the
	// simulation below. Assert only that the overhead is tiny.
	if mergedSize > separate+separate/1000 {
		t.Errorf("merged overhead too large: %d vs separate %d", mergedSize, separate)
	}
	// (b) Simulation: second language sharing most spellings.
	words := eng.Words()
	var shared []string
	for i := 0; i < len(words); i += 7 {
		shared = append(shared, words[i])
	}
	second := tompouce.BuildDictionary(shared).AsLanguage("xx")
	sepSim := save(eng) + save(second)
	mergedSim := eng.Merge(second)
	mergedSimSize := save(mergedSim)
	t.Logf("simulation: eng %d + shared-spelling second list %d words: separate %d bytes, merged %d bytes (%.1f%% of separate), %d spellings",
		eng.Len(), second.Len(), sepSim, mergedSimSize,
		100*float64(mergedSimSize)/float64(sepSim), mergedSim.Len())
	if mergedSim.Len() != eng.Len() {
		t.Errorf("simulation merged spellings %d, want %d (all shared)", mergedSim.Len(), eng.Len())
	}
	if mergedSimSize >= sepSim {
		t.Errorf("simulation merged %d not smaller than separate %d", mergedSimSize, sepSim)
	}
}
