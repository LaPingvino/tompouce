package lstm

// Posterior lattice: the per-timestep label posteriors the
// network computed, top-k arcs per timestep, for consumers
// that rescore (grammar, dictionary, a second model) instead
// of taking the decoder's word for it. Opt-in only: the
// lattice is timesteps x top-k probabilities, real memory on
// a page, and nothing in the default read needs it.
//
// The arc probability is the softmax posterior of that label
// at that timestep given the line image. Blank arcs carry the
// folded Joined/Broken special mass, exactly as beam treats
// them, so arc probabilities over a full row sum to 1 before
// top-k truncation. This is the CTC lattice's node-arc form:
// a path picking one arc per timestep, repeats collapsed and
// blanks dropped, is a reading, and its arc-probability
// product is that alignment's probability.

import (
	"fmt"
	"sort"
)

// LatticeArc is one label candidate at one timestep.
type LatticeArc struct {
	Text        string // unichar text; "" for blank, " " for the space symbol
	Code        int    // recoder code
	Probability float64
	Blank       bool
	Space       bool
}

// LatticeStep is one timestep's arcs, best first (ties by
// lower code).
type LatticeStep struct {
	Timestep int
	Arcs     []LatticeArc
}

// PosteriorLattice returns the top-k arcs per timestep.
// topK <= 0 means 5; topK above the class count is the whole
// row.
func (m *Model) PosteriorLattice(probs [][]float64, topK int) ([]LatticeStep, error) {
	codeToID, nullCode, err := m.codeMap()
	if err != nil {
		return nil, err
	}
	if topK <= 0 {
		topK = 5
	}
	steps := make([]LatticeStep, len(probs))
	for t, row := range probs {
		if len(row) != m.CodeRange {
			return nil, fmt.Errorf("lstm: timestep %d has %d classes, want %d", t, len(row), m.CodeRange)
		}
		blankP := row[m.Blank]
		arcs := make([]LatticeArc, 0, m.CodeRange)
		for c, p := range row {
			if c == m.Blank {
				continue // emitted once below, specials folded in
			}
			id := codeToID[c]
			if id >= 0 && id < len(m.Unichars) && isSpecialText(m.Unichars[id].Text) {
				blankP += p
				continue
			}
			arc := LatticeArc{Code: c, Probability: p}
			switch {
			case c == nullCode:
				arc.Text, arc.Space = " ", true
			case id >= 0 && id < len(m.Unichars):
				arc.Text = m.Unichars[id].Text
			default:
				continue // code with no unichar: not a reading
			}
			arcs = append(arcs, arc)
		}
		arcs = append(arcs, LatticeArc{Code: m.Blank, Probability: blankP, Blank: true})
		sort.Slice(arcs, func(i, j int) bool {
			if arcs[i].Probability != arcs[j].Probability {
				return arcs[i].Probability > arcs[j].Probability
			}
			return arcs[i].Code < arcs[j].Code
		})
		if len(arcs) > topK {
			arcs = arcs[:topK]
		}
		steps[t] = LatticeStep{Timestep: t, Arcs: arcs}
	}
	return steps, nil
}
