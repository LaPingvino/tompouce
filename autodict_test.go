package tompouce

// Auto-dictionary default (0.10.0): a model read with no
// supplied dictionary decodes beam + the model's own
// system-DAWG dictionary; opt-outs and overrides are exact,
// a model with no DAWG reads greedy gracefully, and
// extraction is cached per reader.

import (
	"context"
	"encoding/binary"
	"image"
	"os"
	"strings"
	"testing"
)

var autoRegion = image.Rect(151, 143, 644, 173) // oracle line_1_3

const autoWant = "A biscuit tin on the counter. ANNA (30s) eyes it."

func readRegion(t *testing.T, o *OCR, opts *Options) *Page {
	t.Helper()
	if opts == nil {
		opts = &Options{}
	}
	opts.Region = autoRegion
	_, img := engOCR(t)
	page, err := o.Read(context.Background(), img, opts)
	if err != nil {
		t.Fatal(err)
	}
	if got := strings.TrimSpace(page.Text()); got != autoWant {
		t.Errorf("region read %q, want %q", got, autoWant)
	}
	return page
}

func warningsContain(page *Page, subs ...string) bool {
	joined := strings.Join(page.Warnings, " | ")
	for _, s := range subs {
		if !strings.Contains(joined, s) {
			return false
		}
	}
	return true
}

func TestAutoDictionaryDefault(t *testing.T) {
	o, _ := engOCR(t)
	page := readRegion(t, o, nil)
	if !warningsContain(page, "beam", "auto-dictionary (338080 words from model dawg)") {
		t.Errorf("default warnings %v, want beam + auto-dictionary named", page.Warnings)
	}
	// Extraction cached: a second read reuses the same
	// dictionary value, no second DAWG walk.
	first := o.cachedDict
	if first == nil || first.Len() != 338080 {
		t.Fatalf("cached auto-dictionary %v, want 338080 words", first)
	}
	readRegion(t, o, nil)
	if o.cachedDict != first {
		t.Error("second read re-extracted the auto-dictionary")
	}
}

func TestAutoDictionaryOptOut(t *testing.T) {
	// Per-read opt-out: greedy, no auto-dictionary named, and
	// no extraction paid.
	o, _ := engOCR(t)
	page := readRegion(t, o, &Options{NoAutoDictionary: true})
	if !warningsContain(page, "greedy") || warningsContain(page, "auto-dictionary") {
		t.Errorf("opt-out warnings %v, want greedy, no auto-dictionary", page.Warnings)
	}
	if o.cachedDictTried {
		t.Error("opt-out read paid dictionary extraction")
	}
	// Reader-level opt-out, same.
	o2, _ := engOCR(t)
	o2.NoAutoDictionary = true
	page = readRegion(t, o2, nil)
	if !warningsContain(page, "greedy") || warningsContain(page, "auto-dictionary") {
		t.Errorf("reader opt-out warnings %v, want greedy", page.Warnings)
	}
	if o2.cachedDictTried {
		t.Error("reader opt-out read paid dictionary extraction")
	}
}

func TestAutoDictionaryOverrideWins(t *testing.T) {
	// A supplied dictionary replaces auto entirely (and no
	// extraction is paid); an explicitly empty one disables
	// dictionary decoding.
	o, _ := engOCR(t)
	small := BuildDictionary([]string{"biscuit", "counter", "eyes"})
	page := readRegion(t, o, &Options{Dictionary: small})
	if !warningsContain(page, "dictionary (3 words)") || warningsContain(page, "auto-dictionary") {
		t.Errorf("override warnings %v, want supplied dictionary only", page.Warnings)
	}
	if o.cachedDictTried {
		t.Error("override read paid dictionary extraction")
	}
	page = readRegion(t, o, &Options{Dictionary: BuildDictionary(nil)})
	if !warningsContain(page, "greedy") || warningsContain(page, "dictionary") {
		t.Errorf("empty-dictionary warnings %v, want greedy, no dictionary", page.Warnings)
	}
	// Reader-supplied dictionary likewise.
	o2, _ := engOCR(t)
	o2.Dictionary = small
	page = readRegion(t, o2, nil)
	if warningsContain(page, "auto-dictionary") {
		t.Errorf("reader dictionary warnings %v, want no auto", page.Warnings)
	}
}

func TestAutoDictionaryLexiconBiasCompose(t *testing.T) {
	o, _ := engOCR(t)
	page := readRegion(t, o, &Options{Lexicon: []string{"ANNA", "biscuit"}})
	if !warningsContain(page, "auto-dictionary", "lexicon (2 words)") {
		t.Errorf("lexicon warnings %v, want auto-dictionary + lexicon", page.Warnings)
	}
	// Lexicon over the 338k auto-dictionary must not mutate
	// the cached dictionary.
	if o.cachedDict.Len() != 338080 {
		t.Errorf("cached dictionary mutated by lexicon merge: %d words", o.cachedDict.Len())
	}
	bias := func(prefix string, next rune) float64 { return 0 }
	page = readRegion(t, o, &Options{Bias: bias})
	if !warningsContain(page, "auto-dictionary", "bias") {
		t.Errorf("bias warnings %v, want auto-dictionary + bias", page.Warnings)
	}
}

// A model whose system DAWG components are stripped reads
// greedy, no error, no auto-dictionary claimed.
func TestAutoDictionaryNoDawgModel(t *testing.T) {
	data, err := os.ReadFile("testdata/eng.traineddata")
	if err != nil {
		t.Fatal(err)
	}
	stripped := append([]byte(nil), data...)
	// Offset table: int32 count, then int64 offsets in
	// TessdataType order; SystemDawg=7, LSTMSystemDawg=19.
	for _, typ := range []int{7, 19} {
		binary.LittleEndian.PutUint64(stripped[4+8*typ:], uint64(0xffffffffffffffff))
	}
	o := &OCR{Language: "en", TrainingData: stripped}
	page := readRegion(t, o, nil)
	if !warningsContain(page, "greedy") || warningsContain(page, "auto-dictionary") {
		t.Errorf("no-dawg warnings %v, want greedy, no auto-dictionary", page.Warnings)
	}
	if o.cachedDict != nil {
		t.Error("no-dawg model cached a dictionary")
	}
}

// Merge with a small other (the lexicon-over-auto shape):
// weights sum, new words insert sorted, inputs unchanged,
// aggregates exact — including over a BuildDictionary base
// whose entries share one weights map.
func TestMergeSmallOverSharedMap(t *testing.T) {
	base := BuildDictionary([]string{"cat", "dog", "cat", " bird "})
	if base.Len() != 3 {
		t.Fatalf("base %d words, want 3 (dedupe/trim)", base.Len())
	}
	lex := BuildWeightedDictionary([]DictEntry{
		{Word: "cat", Weight: 10},
		{Word: "zebra", Weight: 10},
	})
	merged := base.Merge(lex)
	if merged.Len() != 4 || !merged.Contains("zebra") {
		t.Errorf("merged %v, want bird/cat/dog/zebra", merged.Words())
	}
	if score, ok := merged.Score("cat"); !ok || score <= 0 {
		// log(11/23) is negative; check via Bonus instead.
		if merged.Bonus("cat") <= merged.Bonus("dog") {
			t.Errorf("cat bonus %v should beat dog %v after lexicon boost",
				merged.Bonus("cat"), merged.Bonus("dog"))
		}
	}
	if base.Len() != 3 || base.Contains("zebra") || base.Bonus("cat") != base.Bonus("dog") {
		t.Error("merge mutated the base dictionary")
	}
	if merged.Languages() != nil && len(merged.Languages()) != 0 {
		t.Errorf("merged languages %v, want none (unlabelled)", merged.Languages())
	}
}
