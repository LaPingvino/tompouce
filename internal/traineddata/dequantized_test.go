package traineddata_test

import (
	"testing"

	"github.com/LaPingvino/tompouce/internal/traineddata"
)

// Dequantized must equal Weight(row, col) entry for entry on
// every matrix in the eng tree, and be cached (same backing
// array on the second call).
func TestDequantizedMatchesWeight(t *testing.T) {
	f, err := traineddata.Parse(eng(t))
	if err != nil {
		t.Fatal(err)
	}
	root, err := f.Weights()
	if err != nil {
		t.Fatal(err)
	}
	matrices := 0
	for _, n := range root.Flatten() {
		var ms []*traineddata.Matrix
		if n.Matrix != nil {
			ms = append(ms, n.Matrix)
		}
		for _, g := range n.Gates {
			ms = append(ms, g.Matrix)
		}
		for _, m := range ms {
			matrices++
			w := m.Dequantized()
			if len(w) != m.Rows*m.Cols {
				t.Fatalf("%s matrix dequantized %d values, want %d", n.Name, len(w), m.Rows*m.Cols)
			}
			for r := 0; r < m.Rows; r++ {
				for c := 0; c < m.Cols; c++ {
					if got, want := w[r*m.Cols+c], m.Weight(r, c); got != want {
						t.Fatalf("%s Weight(%d,%d)=%v, dequantized %v", n.Name, r, c, want, got)
					}
				}
			}
			if again := m.Dequantized(); &again[0] != &w[0] {
				t.Fatalf("%s Dequantized not cached", n.Name)
			}
		}
	}
	if matrices == 0 {
		t.Fatal("no matrices walked")
	}
}
