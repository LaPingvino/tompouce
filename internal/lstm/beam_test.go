package lstm

import (
	"math"
	"reflect"
	"testing"

	"github.com/LaPingvino/tompouce/internal/traineddata"
)

// toyModel: codes 0=NULL(space), 1=a, 2=b, 3=c, 4=blank.
func toyModel() *Model {
	texts := []string{"NULL", "a", "b", "c"}
	m := &Model{CodeRange: 5, Blank: 4, InputHeight: 36, XScale: 3}
	for i, text := range texts {
		m.Unichars = append(m.Unichars, traineddata.Unichar{Text: text})
		m.Recoder = append(m.Recoder, traineddata.Recoded{Codes: []int32{int32(i)}})
	}
	return m
}

// row builds a probability row over [NULL a b c blank].
func row(null, a, b, c, blank float64) []float64 {
	return []float64{null, a, b, c, blank}
}

func TestBeamWidth1EqualsGreedy(t *testing.T) {
	m := toyModel()
	// Deterministic pseudo-random rows (LCG), normalised.
	seed := uint32(12345)
	next := func() float64 {
		seed = seed*1664525 + 1013904223
		return float64(seed>>8)/float64(1<<24) + 0.01
	}
	var probs [][]float64
	for i := 0; i < 60; i++ {
		r := make([]float64, 5)
		sum := 0.0
		for j := range r {
			r[j] = next()
			sum += r[j]
		}
		for j := range r {
			r[j] /= sum
		}
		probs = append(probs, r)
	}
	greedy, err := m.Greedy(probs)
	if err != nil {
		t.Fatal(err)
	}
	hyps, err := m.Beam(probs, BeamOptions{Width: 1})
	if err != nil {
		t.Fatal(err)
	}
	if len(hyps) != 1 || hyps[0].Text != greedy.Text {
		t.Errorf("beam width1 %q, greedy %q", hyps[0].Text, greedy.Text)
	}
	if len(hyps[0].Chars) != len(greedy.Chars) {
		t.Errorf("chars %d vs greedy %d", len(hyps[0].Chars), len(greedy.Chars))
	}
}

// The classic beam-beats-greedy shape: greedy takes 'a' then
// blank; 'b' has more total alignment mass (b-blank + b-b).
func TestBeamBeatsGreedy(t *testing.T) {
	m := toyModel()
	probs := [][]float64{
		row(0, 0.55, 0.45, 0, 0),
		row(0, 0, 0.45, 0, 0.55),
	}
	greedy, err := m.Greedy(probs)
	if err != nil {
		t.Fatal(err)
	}
	if greedy.Text != "a" {
		t.Fatalf("greedy %q, want a (test shape broken)", greedy.Text)
	}
	hyps, err := m.Beam(probs, BeamOptions{Width: 8})
	if err != nil {
		t.Fatal(err)
	}
	if hyps[0].Text != "b" {
		t.Errorf("beam top %q, want b; hyps %v", hyps[0].Text, hypTexts(hyps))
	}
	// Alternatives ordered by score, scores finite and distinct
	// here, posterior masses sum to ~1 over the full beam.
	sum := 0.0
	for i, h := range hyps {
		if math.IsNaN(h.Score) || math.IsInf(h.Score, 0) {
			t.Errorf("hyp %d score %v", i, h.Score)
		}
		if i > 0 && hyps[i-1].Score < h.Score {
			t.Errorf("hyps not score-ordered at %d", i)
		}
		sum += math.Exp(h.Score)
	}
	if math.Abs(sum-1) > 1e-9 {
		t.Errorf("posterior mass sum %v, want 1", sum)
	}
}

func hypTexts(hyps []*Hypothesis) []string {
	out := make([]string, len(hyps))
	for i, h := range hyps {
		out[i] = h.Text
	}
	return out
}

func TestBeamBiasFlips(t *testing.T) {
	m := toyModel()
	probs := [][]float64{
		row(0, 0.6, 0.4, 0, 0),
		row(0, 0, 0, 0, 1),
	}
	plain, err := m.Beam(probs, BeamOptions{Width: 8})
	if err != nil {
		t.Fatal(err)
	}
	if plain[0].Text != "a" {
		t.Fatalf("plain beam %q, want a", plain[0].Text)
	}
	biased, err := m.Beam(probs, BeamOptions{Width: 8, Bias: func(prefix string, next rune) float64 {
		if prefix == "" && next == 'b' {
			return 2
		}
		return 0
	}})
	if err != nil {
		t.Fatal(err)
	}
	if biased[0].Text != "b" {
		t.Errorf("biased beam %q, want b", biased[0].Text)
	}
	// Width 1 with the same bias flips too (per-step argmax).
	g1, err := m.Beam(probs, BeamOptions{Width: 1, Bias: func(prefix string, next rune) float64 {
		if next == 'b' {
			return 2
		}
		return 0
	}})
	if err != nil {
		t.Fatal(err)
	}
	if g1[0].Text != "b" {
		t.Errorf("width1 biased %q, want b", g1[0].Text)
	}
}

func TestBeamCharsetExcludes(t *testing.T) {
	m := toyModel()
	probs := [][]float64{
		row(0, 0.9, 0.1, 0, 0),
		row(0, 0, 0, 0, 1),
		row(0, 0.9, 0.1, 0, 0),
		row(0, 0, 0, 0, 1),
	}
	hyps, err := m.Beam(probs, BeamOptions{Width: 8, Allowed: func(text string) bool {
		return text != "a"
	}})
	if err != nil {
		t.Fatal(err)
	}
	for _, h := range hyps {
		for _, c := range h.Chars {
			if c.Text == "a" {
				t.Errorf("hyp %q emits forbidden a", h.Text)
			}
		}
	}
	if hyps[0].Text != "bb" {
		t.Errorf("charset beam %q, want bb", hyps[0].Text)
	}
}

func TestBeamWordBonusFlips(t *testing.T) {
	m := toyModel()
	// "ab" slightly ahead on image evidence; dictionary knows
	// only "ac" (word bonus at end of line).
	probs := [][]float64{
		row(0, 1, 0, 0, 0),
		row(0, 0, 0.55, 0.45, 0),
		row(0, 0, 0, 0, 1),
	}
	plain, err := m.Beam(probs, BeamOptions{Width: 8})
	if err != nil {
		t.Fatal(err)
	}
	if plain[0].Text != "ab" {
		t.Fatalf("plain %q, want ab", plain[0].Text)
	}
	withDict, err := m.Beam(probs, BeamOptions{Width: 8, WordBonus: func(word string) float64 {
		if word == "ac" {
			return 3
		}
		return -3
	}})
	if err != nil {
		t.Fatal(err)
	}
	if withDict[0].Text != "ac" {
		t.Errorf("dictionary beam %q, want ac", withDict[0].Text)
	}
	// Word bonus also fires at the space symbol, mid-line.
	probs2 := [][]float64{
		row(0, 0.55, 0.45, 0, 0), // a vs b
		row(0.9, 0, 0, 0, 0.1),   // space
		row(0, 0, 0, 1, 0),       // c
		row(0, 0, 0, 0, 1),
	}
	mid, err := m.Beam(probs2, BeamOptions{Width: 8, WordBonus: func(word string) float64 {
		if word == "b" {
			return 3
		}
		return 0
	}})
	if err != nil {
		t.Fatal(err)
	}
	if mid[0].Text != "b c" {
		t.Errorf("mid-line word bonus %q, want %q", mid[0].Text, "b c")
	}
	if len(mid[0].Chars) != 2 || !mid[0].Chars[1].SpaceBefore {
		t.Errorf("chars %+v, want c SpaceBefore", mid[0].Chars)
	}
}

func TestBeamDeterministic(t *testing.T) {
	m := toyModel()
	// Exact ties: a and b symmetric; tie-break is text order.
	probs := [][]float64{
		row(0, 0.5, 0.5, 0, 0),
		row(0, 0, 0, 0, 1),
	}
	var first []string
	var firstScores []float64
	for run := 0; run < 5; run++ {
		hyps, err := m.Beam(probs, BeamOptions{Width: 8})
		if err != nil {
			t.Fatal(err)
		}
		if run == 0 {
			first = hypTexts(hyps)
			for _, h := range hyps {
				firstScores = append(firstScores, h.Score)
			}
			continue
		}
		if !reflect.DeepEqual(hypTexts(hyps), first) {
			t.Fatalf("run %d texts %v, want %v", run, hypTexts(hyps), first)
		}
		for i, h := range hyps {
			if h.Score != firstScores[i] {
				t.Fatalf("run %d score[%d] %v, want %v", run, i, h.Score, firstScores[i])
			}
		}
	}
	if first[0] != "a" {
		t.Errorf("tie-break top %q, want a (lexicographic)", first[0])
	}
}

// Double letters need a blank between repeats; beam must keep
// "aa" reachable and distinct from "a".
func TestBeamDoubleLetter(t *testing.T) {
	m := toyModel()
	probs := [][]float64{
		row(0, 0.9, 0, 0, 0.1),
		row(0, 0.1, 0, 0, 0.9),
		row(0, 0.9, 0, 0, 0.1),
		row(0, 0, 0, 0, 1),
	}
	hyps, err := m.Beam(probs, BeamOptions{Width: 8})
	if err != nil {
		t.Fatal(err)
	}
	if hyps[0].Text != "aa" {
		t.Errorf("beam %q, want aa (%v)", hyps[0].Text, hypTexts(hyps))
	}
	if len(hyps[0].Chars) != 2 {
		t.Errorf("chars %d, want 2", len(hyps[0].Chars))
	}
}

// RTL models emit visual order; beam prefixes are visual, the
// returned hypothesis is logical, digits intact — same
// conversion as Greedy. WordBonus sees the visual word.
func TestBeamRTLLogical(t *testing.T) {
	m := &Model{CodeRange: 5, Blank: 4, InputHeight: 36, XScale: 3, RTL: true}
	for i, text := range []string{"NULL", "ب", "ا", "1"} {
		m.Unichars = append(m.Unichars, traineddata.Unichar{Text: text})
		m.Recoder = append(m.Recoder, traineddata.Recoded{Codes: []int32{int32(i)}})
	}
	// Visual: ب ا SPACE 1  (logical: "1 اب")
	probs := [][]float64{
		row(0, 1, 0, 0, 0),
		row(0, 0, 1, 0, 0),
		row(1, 0, 0, 0, 0),
		row(0, 0, 0, 1, 0),
		row(0, 0, 0, 0, 1),
	}
	var bonusWords []string
	hyps, err := m.Beam(probs, BeamOptions{Width: 8, WordBonus: func(word string) float64 {
		bonusWords = append(bonusWords, word)
		return 0
	}})
	if err != nil {
		t.Fatal(err)
	}
	if hyps[0].Text != "1 اب" {
		t.Errorf("beam RTL %q, want %q", hyps[0].Text, "1 اب")
	}
	found := false
	for _, w := range bonusWords {
		if w == "با" {
			found = true
		}
	}
	if !found {
		t.Errorf("WordBonus words %v, want visual با among them", bonusWords)
	}
}

// Joined/Broken specials fold into blank mass: never emitted,
// alignment mass still sums to 1.
func TestBeamSpecialsFoldIntoBlank(t *testing.T) {
	m := &Model{CodeRange: 5, Blank: 4, InputHeight: 36, XScale: 3}
	for i, text := range []string{"NULL", "a", "Joined", "b"} {
		m.Unichars = append(m.Unichars, traineddata.Unichar{Text: text})
		m.Recoder = append(m.Recoder, traineddata.Recoded{Codes: []int32{int32(i)}})
	}
	probs := [][]float64{
		row(0, 0.4, 0.6, 0, 0),
		row(0, 0, 0, 0, 1),
	}
	hyps, err := m.Beam(probs, BeamOptions{Width: 8})
	if err != nil {
		t.Fatal(err)
	}
	sum := 0.0
	for _, h := range hyps {
		if h.Text == "Joined" {
			t.Errorf("special emitted: %q", h.Text)
		}
		sum += math.Exp(h.Score)
	}
	if math.Abs(sum-1) > 1e-9 {
		t.Errorf("mass sum %v, want 1", sum)
	}
	if hyps[0].Text != "" {
		t.Errorf("top %q, want empty (Joined mass is blank mass)", hyps[0].Text)
	}
}

// WordPrefix shaping prunes during the word, then leaves the
// final score: a prefix-favoured reading can win the beam,
// but its final Score carries no shaping (only image mass
// plus WordBonus), so scores compare with no-prefix runs.
func TestBeamWordPrefixPruning(t *testing.T) {
	m := toyModel()
	probs := [][]float64{
		row(0, 0.55, 0.45, 0, 0),
		row(0, 0, 0, 0, 1),
	}
	prefix := func(word string) float64 {
		if word == "b" {
			return 0.5
		}
		if word == "" {
			return 0
		}
		return -0.5
	}
	plain, err := m.Beam(probs, BeamOptions{Width: 8})
	if err != nil {
		t.Fatal(err)
	}
	if plain[0].Text != "a" {
		t.Fatalf("plain top %q, want a", plain[0].Text)
	}
	shaped, err := m.Beam(probs, BeamOptions{Width: 8, WordPrefix: prefix})
	if err != nil {
		t.Fatal(err)
	}
	// Width 8 keeps both; shaping is interim, so final order
	// is image mass again: a still first, scores identical to
	// the plain run per text.
	plainScore := map[string]float64{}
	for _, h := range plain {
		plainScore[h.Text] = h.Score
	}
	for _, h := range shaped {
		if math.Abs(h.Score-plainScore[h.Text]) > 1e-9 {
			t.Errorf("shaped %q score %v, plain %v: shaping leaked into final", h.Text, h.Score, plainScore[h.Text])
		}
	}
	// Width 1 beam (prune to one prefix per step is greedy
	// argmax with shaping): b wins the step.
	one, err := m.Beam(probs, BeamOptions{Width: 1, WordPrefix: prefix})
	if err != nil {
		t.Fatal(err)
	}
	if one[0].Text != "b" {
		t.Errorf("width1 shaped %q, want b", one[0].Text)
	}
}
