package lstm

// CTC greedy decoding: argmax per timestep, collapse repeats,
// drop blanks. Word spacing is explicit: the network emits
// code 0, the NULL unichar, between words (measured on the
// eng fixture lines). The blank code is the network header's
// nullChar (Model.Blank): eng/por/epo recode Joined/Broken
// onto it (eng 110 = codeRange-1); fas has an identity recoder
// with blank 2 (Broken's code) and Joined at 1. Joined/Broken
// specials are dropped at decode wherever they land — they are
// training scaffolding, never text. A long blank run with no
// NULL still splits words as a fallback (column gaps), at
// SpaceGap timesteps.
//
// RTL models (Model.RTL, majority RTL-script charset) emit in
// visual order — the left-to-right scan order of the rendered
// line. Greedy reverses the decoded chars to logical (reading)
// order, re-reversing embedded left-to-right runs (Latin words,
// European and Arabic-Indic digit runs) so "123" stays "123".
// Char Start/End stay visual timesteps: boxes remain true to
// the image while slice order is reading order. Neutral
// punctuation at an LTR run's edge follows the RTL reversal
// (a Latin word's trailing period can land on its other side);
// that bidi edge case is a stated limitation, not silent.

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
	// Chars in reading (logical) order. For RTL models that is
	// reverse scan order; Start/End remain visual timesteps.
	Chars  []Char
	Labels []int
	// RTL mirrors Model.RTL: the line reads right-to-left.
	RTL bool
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

// codeMap inverts the recoder: code -> unichar id, plus the
// NULL (space symbol) code, -1 when the model has none.
// Single-code entries only; a multi-code model errors rather
// than guessing at code-sequence assembly. Greedy and Beam
// share it.
func (m *Model) codeMap() (codeToID []int, nullCode int, err error) {
	codeToID = make([]int, m.CodeRange)
	for i := range codeToID {
		codeToID[i] = -1
	}
	nullCode = -1
	for id, r := range m.Recoder {
		if len(r.Codes) != 1 {
			return nil, -1, fmt.Errorf("lstm: unichar %d has %d recoder codes; multi-code decode not supported yet", id, len(r.Codes))
		}
		codeToID[r.Codes[0]] = id
		if m.Unichars[id].Text == "NULL" {
			nullCode = int(r.Codes[0])
		}
	}
	return codeToID, nullCode, nil
}

// isSpecialText: Joined/Broken training specials, never text.
func isSpecialText(text string) bool {
	return text == "Joined" || strings.HasPrefix(text, "|Broken|")
}

// lineText joins chars with a space where SpaceBefore is set
// or GapBefore reaches SpaceGap timesteps.
func lineText(chars []Char) string {
	var b strings.Builder
	for i, c := range chars {
		if i > 0 && (c.SpaceBefore || c.GapBefore >= SpaceGap) {
			b.WriteByte(' ')
		}
		b.WriteString(c.Text)
	}
	return b.String()
}

// Greedy decodes class probabilities to characters.
func (m *Model) Greedy(probs [][]float64) (*Line, error) {
	codeToID, _, err := m.codeMap()
	if err != nil {
		return nil, err
	}
	line := &Line{Labels: make([]int, len(probs)), RTL: m.RTL}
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
		repeat := best == prevLabel
		prevLabel = best
		if best == m.Blank {
			continue
		}
		id := codeToID[best]
		if id < 0 || id >= len(m.Unichars) {
			return nil, fmt.Errorf("lstm: code %d has no unichar", best)
		}
		text := m.Unichars[id].Text
		if text == "NULL" {
			// The emitted space symbol: not a character.
			if len(line.Chars) > 0 {
				pendingSpace = true
			}
			lastCharEnd = t + 1
			continue
		}
		if isSpecialText(text) {
			// Training specials: never text. (When one shares
			// the blank code it never reaches here; fas Joined
			// at code 1 does.)
			continue
		}
		if repeat && len(line.Chars) > 0 {
			// Repeat of the current char: extend its span.
			c := &line.Chars[len(line.Chars)-1]
			c.End = t + 1
			if bestP > c.Confidence {
				c.Confidence = bestP
			}
			lastCharEnd = t + 1
			continue
		}
		gap := 0
		if lastCharEnd >= 0 {
			gap = t - lastCharEnd
		}
		line.Chars = append(line.Chars, Char{
			Text: text, UnicharID: id,
			Start: t, End: t + 1, Confidence: bestP, GapBefore: gap,
			SpaceBefore: pendingSpace,
		})
		pendingSpace = false
		lastCharEnd = t + 1
	}
	if m.RTL {
		line.Chars = visualToLogical(line.Chars)
	}
	line.Text = lineText(line.Chars)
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

// visualToLogical reverses scan-order chars to reading order.
// The line is cut into segments: strong-LTR letter runs, digit
// runs (European/Arabic-Indic; a digit run directly adjacent
// to letters joins their segment, so "abc123" stays one token,
// but space-separated "123 abc" is two segments whose order
// flips, as bidi requires), and everything else (RTL letters,
// neutrals). Logical order is segment order reversed, RTL
// segments internally reversed, LTR/digit segments intact.
// Neutrals flanked by one class join it ("1.5", "a.b"); edge
// neutrals follow the RTL reversal (stated limitation: a Latin
// word's trailing period can land on its other side).
// Separators (SpaceBefore/GapBefore) live between positions,
// not on chars, so they remap by visual boundary: the
// separator before visual char i+1 sits at boundary i, and
// each logical adjacency inherits the boundary it crosses.
func visualToLogical(chars []Char) []Char {
	n := len(chars)
	if n == 0 {
		return chars
	}
	const (
		segOther = iota
		segStrong
		segDigit
	)
	class := func(c Char) int {
		for _, r := range c.Text {
			switch {
			case r >= '0' && r <= '9',
				r >= 0x0660 && r <= 0x0669, r >= 0x06F0 && r <= 0x06F9:
				return segDigit
			case isLTRChar(string(r)):
				return segStrong
			case isRTLRune(r):
				return segOther
			}
		}
		return -1 // neutral
	}
	type segment struct{ start, end, kind int } // end exclusive
	var segs []segment
	for i := 0; i < n; {
		kind := class(chars[i])
		if kind < 0 {
			kind = segOther
		}
		j := i + 1
		for j < n {
			c := class(chars[j])
			switch {
			case c == kind:
				j++
			case c < 0 && j+1 < n && class(chars[j+1]) == kind && kind != segOther:
				j++ // flanked neutral joins; next char same kind
			case kind != segOther && c != segOther && c >= 0 && !chars[j].SpaceBefore:
				j++ // adjacent letter/digit token, e.g. abc123
			default:
				goto done
			}
		}
	done:
		segs = append(segs, segment{i, j, kind})
		i = j
	}
	segEnd := make([]int, n)
	for _, sg := range segs {
		for k := sg.start; k < sg.end; k++ {
			segEnd[k] = sg.end - 1
		}
	}
	perm := make([]int, 0, n)
	for s := len(segs) - 1; s >= 0; s-- {
		sg := segs[s]
		if sg.kind == segOther {
			for k := sg.end - 1; k >= sg.start; k-- {
				perm = append(perm, k)
			}
		} else {
			for k := sg.start; k < sg.end; k++ {
				perm = append(perm, k)
			}
		}
	}
	out := make([]Char, n)
	for k, vi := range perm {
		c := chars[vi]
		c.SpaceBefore, c.GapBefore = false, 0
		if k > 0 {
			prev := perm[k-1]
			var boundary int
			switch {
			case vi == prev-1: // RTL-internal adjacency
				boundary = vi
			case vi == prev+1: // LTR-internal adjacency
				boundary = prev
			default: // segment jump: boundary facing prev segment
				boundary = segEnd[vi]
			}
			if boundary+1 < n {
				c.SpaceBefore = chars[boundary+1].SpaceBefore
				c.GapBefore = chars[boundary+1].GapBefore
			}
		}
		out[k] = c
	}
	return out
}

// isLTRChar: strong LTR letters and all digit forms (European,
// Arabic-Indic U+0660.., Extended U+06F0..) — number runs read
// left-to-right inside RTL text.
func isLTRChar(text string) bool {
	for _, r := range text {
		switch {
		case r >= '0' && r <= '9',
			r >= 0x0660 && r <= 0x0669, r >= 0x06F0 && r <= 0x06F9,
			r >= 'A' && r <= 'Z', r >= 'a' && r <= 'z',
			r >= 0x00C0 && r <= 0x024F,
			r >= 0x0370 && r <= 0x03FF,
			r >= 0x0400 && r <= 0x04FF:
			return true
		}
	}
	return false
}

func isNeutralChar(text string) bool {
	for _, r := range text {
		if isRTLRune(r) || isLTRChar(string(r)) {
			return false
		}
	}
	return len(text) > 0
}
