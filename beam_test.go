package tompouce

// Beam decoding through the public API on the eng fixture:
// alternatives evidence, charset restriction, dictionary flip,
// and the page ratchet under beam (must not regress greedy's
// F1 0.971 / CER 0.023).

import (
	"context"
	"fmt"
	"image"
	"os"
	"strings"
	"testing"

	"github.com/LaPingvino/tompouce/internal/score"
)

var beamRegion = image.Rect(151, 143, 644, 173) // oracle line_1_3, padded

func TestBeamAlternativesEvidence(t *testing.T) {
	o, img := engOCR(t)
	page, err := o.Read(context.Background(), img, &Options{Region: beamRegion, Alternatives: 3})
	if err != nil {
		t.Fatal(err)
	}
	want := "A biscuit tin on the counter. ANNA (30s) eyes it."
	if got := strings.TrimSpace(page.Text()); got != want {
		t.Errorf("beam region read %q, want %q", got, want)
	}
	withAlts := 0
	for _, w := range page.Words() {
		if w.Alternatives == nil {
			t.Errorf("word %q alternatives nil under beam+Alternatives", w.Text)
			continue
		}
		if len(w.Alternatives) > 3 {
			t.Errorf("word %q has %d alternatives, want <= 3", w.Text, len(w.Alternatives))
		}
		if len(w.Alternatives) > 0 {
			withAlts++
		}
		for i, alt := range w.Alternatives {
			if alt.Text == w.Text {
				t.Errorf("word %q alternative duplicates the reading", w.Text)
			}
			if alt.Confidence <= 0 || alt.Confidence > 1 {
				t.Errorf("word %q alt %q confidence %v", w.Text, alt.Text, alt.Confidence)
			}
			if i > 0 && w.Alternatives[i-1].Score < alt.Score {
				t.Errorf("word %q alternatives not score-ordered", w.Text)
			}
		}
	}
	if withAlts == 0 {
		t.Error("no word carries alternatives; beam computed none")
	}
	joined := strings.Join(page.Warnings, " | ")
	if !strings.Contains(joined, "beam") {
		t.Errorf("warnings do not name beam decode: %v", page.Warnings)
	}
}

func TestBeamCharsetExcludesPublic(t *testing.T) {
	o, img := engOCR(t)
	// No 'N'/'n' allowed: ANNA and tin/on must come back
	// without the letter, whatever else the decoder chooses.
	charset := "ABCDEFGHIJKLMOPQRSTUVWXYZabcdefghijklmopqrstuvwxyz0123456789()."
	page, err := o.Read(context.Background(), img, &Options{Region: beamRegion, Charset: charset})
	if err != nil {
		t.Fatal(err)
	}
	for _, w := range page.Words() {
		if strings.ContainsAny(w.Text, "Nn") {
			t.Errorf("word %q emits blacklisted-by-charset n", w.Text)
		}
	}
	// Blacklist is the same restriction from the other side.
	page, err = o.Read(context.Background(), img, &Options{Region: beamRegion, Blacklist: "Nn"})
	if err != nil {
		t.Fatal(err)
	}
	for _, w := range page.Words() {
		if strings.ContainsAny(w.Text, "Nn") {
			t.Errorf("blacklist word %q emits n", w.Text)
		}
	}
}

// A dictionary that knows "3@s" heavily and "30s" not at all
// flips the near-tie reading "(30s)" to "(3@s)": the beam
// alternatives put (3@s) at ~5% mass, a few nats behind, and
// the Bonus spread over a large filler dictionary is several
// nats. (Clean words like "biscuit" sit at confidence 0.999
// with no alternatives in beam mass; no sane dictionary bonus
// flips those, nor should it.) This is the dictionary hook
// doing real work through the public API.
func TestBeamDictionaryFlipsPublic(t *testing.T) {
	o, img := engOCR(t)
	entries := []DictEntry{{Word: "3@s", Weight: 10000}}
	for i := 0; i < 1000; i++ {
		entries = append(entries, DictEntry{Word: fmt.Sprintf("filler%04d", i), Weight: 1})
	}
	dict := BuildWeightedDictionary(entries)
	page, err := o.Read(context.Background(), img, &Options{Region: beamRegion, Dictionary: dict})
	if err != nil {
		t.Fatal(err)
	}
	got := strings.TrimSpace(page.Text())
	if !strings.Contains(got, "(3@s)") {
		t.Errorf("dictionary read %q, want (3@s) flip", got)
	}
	joined := strings.Join(page.Warnings, " | ")
	if strings.Contains(joined, "no effect claimed") {
		t.Errorf("dictionary warning still claims no effect: %v", page.Warnings)
	}
}

// Bias through the public API: a grammar hook favouring '@'
// after "(3" flips the same near-tie.
func TestBeamBiasFlipsPublic(t *testing.T) {
	o, img := engOCR(t)
	bias := func(prefix string, next rune) float64 {
		if strings.HasSuffix(prefix, "(3") && next == '@' {
			return 5
		}
		return 0
	}
	page, err := o.Read(context.Background(), img, &Options{Region: beamRegion, Bias: bias})
	if err != nil {
		t.Fatal(err)
	}
	if got := strings.TrimSpace(page.Text()); !strings.Contains(got, "(3@s)") {
		t.Errorf("bias read %q, want (3@s) flip", got)
	}
}

// The fixture page under beam (Alternatives requested, no
// other hooks): ratchet must not regress.
func TestBeamRatchet(t *testing.T) {
	o, img := engOCR(t)
	expected, err := os.ReadFile("testdata/oracle.txt")
	if err != nil {
		t.Fatal(err)
	}
	page, err := o.Read(context.Background(), img, &Options{Alternatives: 3})
	if err != nil {
		t.Fatal(err)
	}
	r := score.HOCR(string(expected), page.HOCR(), img.Bounds())
	t.Logf("tompouce layout+eng+beam(width from Alternatives=3) vs oracle transcript: %s", r)
	if !r.Structure.Valid() {
		t.Errorf("hOCR structure broken: %s", r)
	}
	if r.F1 < 0.97 {
		t.Errorf("beam word F1 %.3f below greedy ratchet floor 0.97", r.F1)
	}
	if r.CER > 0.03 {
		t.Errorf("beam CER %.3f above greedy ratchet ceiling 0.03", r.CER)
	}
}
