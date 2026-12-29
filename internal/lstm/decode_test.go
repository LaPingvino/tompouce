package lstm

import "testing"

// Regression: a line whose argmax starts with repeated NULL
// (space) codes panicked in the shipped v0.3.0 greedy decode —
// the repeat check ran before the NULL check and indexed
// Chars[-1] when no character had been emitted yet. A real
// multi-page scan reproduced it on most pages (lines starting
// with repeated space/NULL); synthetic pages never emitted
// leading NULLs, so no fixture caught it. These synthetic
// probability rows pin the shape directly: leading NULL/blank
// variants must decode to the text with no leading space, no
// panic, and word spacing intact.
func TestGreedyLeadingNullAndBlank(t *testing.T) {
	m := toyModel() // codes 0=NULL(space), 1=a, 2=b, 3=c, 4=blank
	null := row(0.9, 0, 0, 0, 0.1)
	blank := row(0, 0, 0, 0, 1)
	a := row(0, 0.9, 0, 0, 0.1)
	b := row(0, 0, 0.9, 0, 0.1)
	cases := []struct {
		name  string
		probs [][]float64
		want  string
	}{
		{"null null a", [][]float64{null, null, a}, "a"},
		{"null null null a", [][]float64{null, null, null, a}, "a"},
		{"blank blank a", [][]float64{blank, blank, a}, "a"},
		{"blank null blank a", [][]float64{blank, null, blank, a}, "a"},
		{"null blank null a", [][]float64{null, blank, null, a}, "a"},
		{"null only", [][]float64{null}, ""},
		{"null null only", [][]float64{null, null}, ""},
		{"blank only", [][]float64{blank, blank}, ""},
		{"null null a null null b", [][]float64{null, null, a, null, null, b}, "a b"},
		{"a null null a", [][]float64{a, null, null, a}, "a a"},
		{"a repeat extends", [][]float64{a, a, a}, "a"},
		{"a blank a", [][]float64{a, blank, a}, "aa"},
		{"trailing nulls", [][]float64{a, null, null}, "a"},
	}
	for _, tc := range cases {
		line, err := m.Greedy(tc.probs)
		if err != nil {
			t.Errorf("%s: %v", tc.name, err)
			continue
		}
		if line.Text != tc.want {
			t.Errorf("%s: text %q, want %q", tc.name, line.Text, tc.want)
		}
		if len(line.Chars) > 0 && line.Chars[0].SpaceBefore {
			t.Errorf("%s: first char SpaceBefore set, want no leading space", tc.name)
		}
	}
}
