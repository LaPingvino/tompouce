package lstm

// CTC greedy decoding: argmax per timestep, collapse repeats,
// drop blanks. Word spacing is explicit: the network emits
// code 0, the NULL unichar, between words (measured on the
// eng fixture lines). The blank code is also the recoder code
// of the Joined/Broken unichars (eng: 110 = codeRange-1).
// A long blank run with no NULL still splits words as a
// fallback (column gaps), at SpaceGap timesteps.

import (
	"fmt"
	"image"
	"strings"
)

// Char is one greedily decoded character: its unichar text,
// the timestep span [Start, End) it was argmax over, and the
// softmax probability at its best timestep.
type Char struct {
	Text       string
	UnicharID  int
	Start, End int // timesteps, End exclusive
	Confidence float64
	// GapBefore is blank timesteps since the previous char
	// (0 for the first): the word-spacing evidence.
	GapBefore int
	// SpaceBefore is true when a NULL (space) code was
	// emitted before this char.
	SpaceBefore bool
}

// Line is a decoded line: characters in order, plus the raw
// argmax label per timestep for inspection.
type Line struct {
	Chars  []Char
	Labels []int
	// Text is chars joined, with a space where SpaceBefore
	// is set or GapBefore reaches SpaceGap timesteps.
	Text string
}

// SpaceGap is the blank-run length (timesteps) at or above
// which greedy decoding inserts a word space even without a
// NULL code. One timestep is XScale scaled pixels (3 for
// eng). Within-word blank runs on the fixture lines measure
// 2-4, so 8 only fires on real gaps; NULL codes do the
// ordinary word splitting.
const SpaceGap = 8

// Greedy decodes class probabilities to characters. Codes map
// back through the recoder: single-code entries only this
// slice (eng); a multi-code model errors rather than guessing
// at code-sequence assembly.
func (m *Model) Greedy(probs [][]float64) (*Line, error) {
	codeToID := make([]int, m.CodeRange)
	for i := range codeToID {
		codeToID[i] = -1
	}
	for id, r := range m.Recoder {
		if len(r.Codes) != 1 {
			return nil, fmt.Errorf("lstm: unichar %d has %d recoder codes; multi-code decode not supported yet", id, len(r.Codes))
		}
		codeToID[r.Codes[0]] = id
	}
	line := &Line{Labels: make([]int, len(probs))}
	prevLabel := -1
	lastCharEnd := -1
	pendingSpace := false
	for t, row := range probs {
		if len(row) != m.CodeRange {
			return nil, fmt.Errorf("lstm: timestep %d has %d classes, want %d", t, len(row), m.CodeRange)
		}
		best, bestP := 0, row[0]
		for c, p := range row {
			if p > bestP {
				best, bestP = c, p
			}
		}
		line.Labels[t] = best
		if best == prevLabel && best != m.Blank {
			// Repeat of the current char: extend its span.
			c := &line.Chars[len(line.Chars)-1]
			c.End = t + 1
			if bestP > c.Confidence {
				c.Confidence = bestP
			}
			lastCharEnd = t + 1
			continue
		}
		prevLabel = best
		if best == m.Blank {
			continue
		}
		id := codeToID[best]
		if id < 0 || id >= len(m.Unichars) {
			return nil, fmt.Errorf("lstm: code %d has no unichar", best)
		}
		if m.Unichars[id].Text == "NULL" {
			// The emitted space symbol: not a character.
			if len(line.Chars) > 0 {
				pendingSpace = true
			}
			lastCharEnd = t + 1
			continue
		}
		gap := 0
		if lastCharEnd >= 0 {
			gap = t - lastCharEnd
		}
		line.Chars = append(line.Chars, Char{
			Text: m.Unichars[id].Text, UnicharID: id,
			Start: t, End: t + 1, Confidence: bestP, GapBefore: gap,
			SpaceBefore: pendingSpace,
		})
		pendingSpace = false
		lastCharEnd = t + 1
	}
	var b strings.Builder
	for i, c := range line.Chars {
		if i > 0 && (c.SpaceBefore || c.GapBefore >= SpaceGap) {
			b.WriteByte(' ')
		}
		b.WriteString(c.Text)
	}
	line.Text = b.String()
	return line, nil
}

// RecognizeLine is the whole make-it-work path: extract
// features, forward, greedy decode. img is one text line.
func (m *Model) RecognizeLine(img image.Image) (*Line, *Tensor, error) {
	t, err := ExtractLine(img, m.InputHeight, m.XScale)
	if err != nil {
		return nil, nil, err
	}
	probs, err := m.Forward(t)
	if err != nil {
		return nil, nil, err
	}
	line, err := m.Greedy(probs)
	return line, t, err
}
