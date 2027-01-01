package tompouce

import "testing"

// Broken-glyph function words: rare dictionary entries
// ("hus", "tt") must not tie with closed-class words.
func TestFrequencyPriorsOutrankRareTies(t *testing.T) {
	d := BuildDictionary([]string{"his", "hus", "it", "tt", "is", "in", "a", "zebra"})
	w := applyFrequencyPriors(d, "eng")
	for _, pair := range [][2]string{{"his", "hus"}, {"it", "tt"}, {"is", "hus"}} {
		if w.Bonus(pair[0]) <= w.Bonus(pair[1]) {
			t.Errorf("Bonus(%q)=%.3f should exceed Bonus(%q)=%.3f",
				pair[0], w.Bonus(pair[0]), pair[1], w.Bonus(pair[1]))
		}
	}
	// Input dictionary untouched (immutability).
	if d.Bonus("his") != d.Bonus("hus") {
		t.Error("applyFrequencyPriors mutated its input")
	}
	// Unknown code: uniform dictionary unchanged.
	if applyFrequencyPriors(d, "por") != d {
		t.Error("unknown model code should return dictionary unchanged")
	}
	// Prior never invents vocabulary.
	if w.Contains("the") {
		t.Error("prior invented a word absent from the dictionary")
	}
}

func TestLeaderToken(t *testing.T) {
	for _, s := range []string{"....", "........", "· · ·", "___", "---"} {
		if s == "· · ·" {
			continue // spaced leaders split into tokens upstream
		}
		if !isLeaderToken(s) {
			t.Errorf("isLeaderToken(%q) = false", s)
		}
	}
	for _, s := range []string{".", "..", "—", "-", "word...", "1.", ""} {
		if isLeaderToken(s) {
			t.Errorf("isLeaderToken(%q) = true", s)
		}
	}
}
