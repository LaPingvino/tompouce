package lstm

// CTC prefix beam search: hypotheses are decoded prefixes
// (characters plus the NULL space symbol), each carrying the
// log probability mass of alignments ending in blank (pB) and
// not ending in blank (pNB), the standard prefix-beam split
// that makes repeat collapsing exact. Scoring hooks compose
// additively in log space:
//
//	score = log P(alignments)            (image evidence)
//	      + sum of Bias(prefix, next)    per emitted rune
//	      + sum of WordBonus(word)       per completed word
//
// Bias and WordBonus depend only on the prefix text, so merged
// hypotheses (same text, different alignments) always agree on
// hook score; only image mass merges, by log-add. Width 1 is
// greedy by definition (hooks applied as per-step argmax
// adjustments), so beam width 1 with no hooks is exactly
// Greedy. Tie-breaking is deterministic everywhere: higher
// score, then lexicographically smaller text, then lower code.
//
// Prefixes are in scan order. For RTL models that is visual
// order: hooks see visual-order prefixes and words (the
// public dictionary hook converts words to logical order),
// while returned hypotheses are converted to logical order
// exactly as Greedy converts. Joined/Broken specials fold
// into the blank mass: they emit nothing, and folding keeps
// the alignment mass honest instead of renormalising it away.

import (
	"fmt"
	"image"
	"math"
	"sort"
	"strings"
)

// BeamOptions tunes Beam. The zero value is width-1 greedy.
type BeamOptions struct {
	// Width is the beam width: prefixes kept per timestep.
	// <= 1 means greedy.
	Width int
	// Allowed, if set, restricts emitted unichars by text:
	// a unichar for which Allowed returns false is never
	// emitted. Blank, specials and the NULL space symbol are
	// always allowed (they emit nothing / separate words).
	Allowed func(text string) bool
	// Bias, if set, adds a log-space bonus per emitted rune:
	// Bias(prefix, next) where prefix is the line text decoded
	// so far in scan order (spaces included) and next the
	// candidate rune. A multi-rune unichar earns the sum over
	// its runes, the prefix growing rune by rune. The space
	// symbol earns no Bias (it is not a rune of text); word
	// completion is WordBonus's moment.
	Bias func(prefix string, next rune) float64
	// WordBonus, if set, adds a log-space bonus when a word
	// completes: at the space symbol that ends it, and for
	// the final word at end of line. The word is the scan-order
	// text since the previous space, punctuation included;
	// callers strip, fold case, or reverse RTL words as their
	// dictionary needs.
	WordBonus func(word string) float64
	// WordPrefix, if set, scores a partial word (the scan-order
	// text since the previous space) while it is still being
	// built: dictionary prefix pruning. The delta between the
	// partial word before and after an appended char is added
	// to the hypothesis score, so a prefix no dictionary word
	// starts with is pruned against early instead of only
	// losing WordBonus at completion. The shaping is interim
	// guidance only: it is removed when the word completes
	// (space or end of line), where WordBonus alone counts,
	// so final scores stay comparable with no-prefix runs.
	WordPrefix func(word string) float64
}

// Hypothesis is one beam reading of a line, best first from
// Beam. Chars carries the representative (highest-mass single
// alignment route) character spans and confidences, in
// reading order; Score is the full log-space score, image
// evidence plus hooks.
type Hypothesis struct {
	Text  string
	Chars []Char
	Score float64
}

// Words splits the hypothesis text on its spaces.
func (h *Hypothesis) Words() []string {
	if h.Text == "" {
		return nil
	}
	return strings.Split(h.Text, " ")
}

const negInf = -1e100

func logAdd(a, b float64) float64 {
	if a == negInf {
		return b
	}
	if b == negInf {
		return a
	}
	if a < b {
		a, b = b, a
	}
	return a + math.Log1p(math.Exp(b-a))
}

func logP(p float64) float64 {
	if p <= 0 {
		return negInf
	}
	return math.Log(p)
}

// beamNode is one step of a hypothesis's representative
// alignment: an appended char, a span extension (repeat
// collapse), or neither (blank / space). The parent chain
// keeps extension O(1); chars materialise once, at the end.
type beamNode struct {
	parent     *beamNode
	char       *Char // appended char, nil for blank/space/extend
	extendEnd  int   // >0: extend last char's span to this
	extendConf float64
}

type beamHyp struct {
	text        string // scan-order prefix, space symbols as ' '
	lastCode    int    // last emitted code, -1 none (space = nullCode)
	lastCharEnd int    // timestep end of last char, -1 none
	pB, pNB     float64
	bonus       float64 // accumulated Bias + WordBonus
	node        *beamNode
}

func (h *beamHyp) score() float64 { return logAdd(h.pB, h.pNB) + h.bonus }

// Beam decodes class probabilities by CTC prefix beam search
// and returns up to Width hypotheses, best first. Width <= 1
// returns the single greedy hypothesis (hooks still apply, as
// per-step argmax adjustments; with no hooks it is Greedy).
func (m *Model) Beam(probs [][]float64, opts BeamOptions) ([]*Hypothesis, error) {
	codeToID, nullCode, err := m.codeMap()
	if err != nil {
		return nil, err
	}
	for t, row := range probs {
		if len(row) != m.CodeRange {
			return nil, fmt.Errorf("lstm: timestep %d has %d classes, want %d", t, len(row), m.CodeRange)
		}
	}
	if opts.Width <= 1 {
		return m.beamGreedy(probs, opts, codeToID, nullCode)
	}
	// Special codes (Joined/Broken) fold into blank mass.
	special := make([]bool, m.CodeRange)
	for c, id := range codeToID {
		if id >= 0 && c != m.Blank && c != nullCode && isSpecialText(m.Unichars[id].Text) {
			special[c] = true
		}
	}
	// Candidate classes per timestep: the top-K by probability
	// (ties by lower code), K generous against the width, plus
	// blank, the space symbol and every live hypothesis's last
	// code (repeat collapse must stay reachable). Allowed
	// filters before ranking, so a forbidden char never spends
	// a candidate slot.
	k := 2 * opts.Width
	if k < 32 {
		k = 32
	}
	allowedCode := func(c int) bool {
		if c == m.Blank || c == nullCode {
			return true
		}
		if special[c] {
			return false // folded into blank, never a candidate
		}
		if opts.Allowed == nil {
			return true
		}
		id := codeToID[c]
		return id >= 0 && opts.Allowed(m.Unichars[id].Text)
	}
	hyps := []*beamHyp{{lastCode: -1, lastCharEnd: -1, pNB: negInf}}
	for t, row := range probs {
		blankP := row[m.Blank]
		for c, isSpec := range special {
			if isSpec {
				blankP += row[c]
			}
		}
		cands := topCodes(row, k, allowedCode)
		seen := make(map[int]bool, len(cands))
		for _, c := range cands {
			seen[c] = true
		}
		for _, extra := range append([]int{m.Blank, nullCode}, lastCodes(hyps)...) {
			if extra >= 0 && !seen[extra] && allowedCode(extra) {
				cands = append(cands, extra)
				seen[extra] = true
			}
		}
		next := make(map[string]*beamHyp, len(hyps)*4)
		// merge folds a candidate route into next[text]: image
		// mass log-adds per blank/non-blank bucket; the
		// representative alignment follows the route carrying
		// the larger total mass.
		merge := func(cand *beamHyp) {
			old := next[cand.text]
			if old == nil {
				next[cand.text] = cand
				return
			}
			if cand.score() > old.score() {
				cand.pB = logAdd(cand.pB, old.pB)
				cand.pNB = logAdd(cand.pNB, old.pNB)
				next[cand.text] = cand
			} else {
				old.pB = logAdd(old.pB, cand.pB)
				old.pNB = logAdd(old.pNB, cand.pNB)
			}
		}
		for _, h := range hyps {
			total := logAdd(h.pB, h.pNB)
			for _, c := range cands {
				p := row[c]
				if c == m.Blank {
					p = blankP
				}
				lp := logP(p)
				if lp == negInf {
					continue
				}
				switch {
				case c == m.Blank:
					merge(&beamHyp{text: h.text, lastCode: h.lastCode,
						lastCharEnd: h.lastCharEnd, pB: total + lp, pNB: negInf,
						bonus: h.bonus, node: h.node})
				case c == h.lastCode && c != nullCode:
					// Repeat: from non-blank it collapses into
					// the same prefix (span extends); from blank
					// it is a genuine double letter.
					merge(&beamHyp{text: h.text, lastCode: c,
						lastCharEnd: t + 1, pB: negInf, pNB: h.pNB + lp,
						bonus: h.bonus,
						node:  &beamNode{parent: h.node, extendEnd: t + 1, extendConf: p}})
					m.appendChar(merge, h, c, t, p, h.pB+lp, opts, codeToID)
				case c == nullCode:
					// Space symbol: only between words. Completing
					// a word earns WordBonus now.
					if h.text == "" || strings.HasSuffix(h.text, " ") {
						// Leading/repeat space collapses like blank
						// mass into the same prefix, non-blank side.
						merge(&beamHyp{text: h.text, lastCode: h.lastCode,
							lastCharEnd: h.lastCharEnd, pB: negInf, pNB: total + lp,
							bonus: h.bonus, node: h.node})
						continue
					}
					bonus := h.bonus
					if opts.WordPrefix != nil {
						bonus -= opts.WordPrefix(lastWord(h.text))
					}
					if opts.WordBonus != nil {
						bonus += opts.WordBonus(lastWord(h.text))
					}
					merge(&beamHyp{text: h.text + " ", lastCode: nullCode,
						lastCharEnd: h.lastCharEnd, pB: negInf, pNB: total + lp,
						bonus: bonus, node: h.node})
				default:
					m.appendChar(merge, h, c, t, p, total+lp, opts, codeToID)
				}
			}
		}
		hyps = pruneBeam(next, opts.Width)
	}
	// Final: a trailing space is not text; the last word
	// completes now and earns its WordBonus. Hypotheses
	// differing only by that trailing space merge, mass
	// log-added. Text rebuilds from chars (gap spaces and RTL
	// logical order included), as Greedy builds it.
	final := make(map[string]*Hypothesis, len(hyps))
	for _, h := range hyps {
		score := h.score()
		trimmed := strings.TrimSuffix(h.text, " ")
		if !strings.HasSuffix(h.text, " ") && trimmed != "" {
			if opts.WordPrefix != nil {
				score -= opts.WordPrefix(lastWord(trimmed))
			}
			if opts.WordBonus != nil {
				score += opts.WordBonus(lastWord(trimmed))
			}
		}
		chars := materialise(h.node)
		if m.RTL {
			chars = visualToLogical(chars)
		}
		text := lineText(chars)
		if old := final[text]; old != nil {
			if score > old.Score {
				final[text] = &Hypothesis{Text: text, Chars: chars, Score: logAdd(score, old.Score)}
			} else {
				old.Score = logAdd(old.Score, score)
			}
			continue
		}
		final[text] = &Hypothesis{Text: text, Chars: chars, Score: score}
	}
	out := make([]*Hypothesis, 0, len(final))
	for _, h := range final {
		out = append(out, h)
	}
	sort.Slice(out, func(i, j int) bool {
		if out[i].Score != out[j].Score {
			return out[i].Score > out[j].Score
		}
		return out[i].Text < out[j].Text
	})
	return out, nil
}

// BeamLine is RecognizeLine with beam decoding: extract
// features, forward, beam. img is one text line.
func (m *Model) BeamLine(img image.Image, opts BeamOptions) ([]*Hypothesis, *Tensor, error) {
	t, err := ExtractLine(img, m.InputHeight, m.XScale)
	if err != nil {
		return nil, nil, err
	}
	probs, err := m.Forward(t)
	if err != nil {
		return nil, nil, err
	}
	hyps, err := m.Beam(probs, opts)
	return hyps, t, err
}

// appendChar emits the candidate hypothesis for appending code
// c's unichar to h, with image mass mass (log) on the
// non-blank side and Bias earned rune by rune.
func (m *Model) appendChar(merge func(*beamHyp), h *beamHyp, c, t int, p, mass float64, opts BeamOptions, codeToID []int) {
	if mass == negInf {
		return
	}
	id := codeToID[c]
	if id < 0 || id >= len(m.Unichars) {
		return
	}
	text := m.Unichars[id].Text
	bonus := h.bonus
	if opts.WordPrefix != nil {
		bonus += opts.WordPrefix(lastWord(h.text+text)) - opts.WordPrefix(lastWord(h.text))
	}
	if opts.Bias != nil {
		prefix := h.text
		for _, r := range text {
			bonus += opts.Bias(prefix, r)
			prefix += string(r)
		}
	}
	gap := 0
	if h.lastCharEnd >= 0 {
		gap = t - h.lastCharEnd
	}
	ch := &Char{Text: text, UnicharID: id, Start: t, End: t + 1,
		Confidence: p, GapBefore: gap,
		SpaceBefore: strings.HasSuffix(h.text, " ")}
	merge(&beamHyp{text: h.text + text, lastCode: c, lastCharEnd: t + 1,
		pB: negInf, pNB: mass, bonus: bonus,
		node: &beamNode{parent: h.node, char: ch}})
}

func lastWord(text string) string {
	if i := strings.LastIndexByte(text, ' '); i >= 0 {
		return text[i+1:]
	}
	return text
}

func lastCodes(hyps []*beamHyp) []int {
	out := make([]int, 0, len(hyps))
	for _, h := range hyps {
		if h.lastCode >= 0 {
			out = append(out, h.lastCode)
		}
	}
	return out
}

// topCodes is the k highest-probability allowed codes, ties by
// lower code, returned in code order so the extension loop's
// merge order never depends on map iteration.
func topCodes(row []float64, k int, allowed func(int) bool) []int {
	idx := make([]int, 0, len(row))
	for c := range row {
		if allowed(c) && row[c] > 0 {
			idx = append(idx, c)
		}
	}
	sort.Slice(idx, func(i, j int) bool {
		if row[idx[i]] != row[idx[j]] {
			return row[idx[i]] > row[idx[j]]
		}
		return idx[i] < idx[j]
	})
	if len(idx) > k {
		idx = idx[:k]
	}
	sort.Ints(idx)
	return idx
}

func pruneBeam(next map[string]*beamHyp, width int) []*beamHyp {
	hyps := make([]*beamHyp, 0, len(next))
	for _, h := range next {
		hyps = append(hyps, h)
	}
	sort.Slice(hyps, func(i, j int) bool {
		si, sj := hyps[i].score(), hyps[j].score()
		if si != sj {
			return si > sj
		}
		return hyps[i].text < hyps[j].text
	})
	if len(hyps) > width {
		hyps = hyps[:width]
	}
	return hyps
}

func materialise(node *beamNode) []Char {
	var rev []*beamNode
	for n := node; n != nil; n = n.parent {
		rev = append(rev, n)
	}
	var chars []Char
	for i := len(rev) - 1; i >= 0; i-- {
		n := rev[i]
		if n.char != nil {
			chars = append(chars, *n.char)
		}
		if n.extendEnd > 0 && len(chars) > 0 {
			c := &chars[len(chars)-1]
			c.End = n.extendEnd
			if n.extendConf > c.Confidence {
				c.Confidence = n.extendConf
			}
		}
	}
	return chars
}

// beamGreedy is width-1 beam: per-timestep argmax over allowed
// codes of log p + hook adjustment (Bias for a char, WordBonus
// for the space that completes the current word, specials
// folded into blank), repeats collapsed, blanks dropped —
// Greedy exactly when no hooks are set. Score accumulates the
// same composition as Beam.
func (m *Model) beamGreedy(probs [][]float64, opts BeamOptions, codeToID []int, nullCode int) ([]*Hypothesis, error) {
	if opts.Allowed == nil && opts.Bias == nil && opts.WordBonus == nil && opts.WordPrefix == nil {
		line, err := m.Greedy(probs)
		if err != nil {
			return nil, err
		}
		score := 0.0
		for t, row := range probs {
			score += logP(row[line.Labels[t]])
		}
		return []*Hypothesis{{Text: line.Text, Chars: line.Chars, Score: score}}, nil
	}
	var chars []Char
	text := "" // scan-order prefix, for hooks
	score := 0.0
	prevLabel := -1
	lastCharEnd := -1
	pendingSpace := false
	for t, row := range probs {
		best, bestAdj := -1, negInf
		for c, p := range row {
			if p <= 0 {
				continue
			}
			adj := logP(p)
			switch {
			case c == m.Blank:
				// Specials fold into blank: one candidate with
				// their combined mass, handled by summing here
				// when c is the blank code itself.
				blankP := p
				for sc, id := range codeToID {
					if sc != m.Blank && sc != nullCode && id >= 0 && isSpecialText(m.Unichars[id].Text) {
						blankP += row[sc]
					}
				}
				adj = logP(blankP)
			case c == nullCode:
				if text != "" && !strings.HasSuffix(text, " ") {
					if opts.WordPrefix != nil {
						adj -= opts.WordPrefix(lastWord(text))
					}
					if opts.WordBonus != nil {
						adj += opts.WordBonus(lastWord(text))
					}
				}
			default:
				id := codeToID[c]
				if id < 0 || id >= len(m.Unichars) {
					continue
				}
				utext := m.Unichars[id].Text
				if isSpecialText(utext) {
					continue // folded into blank above
				}
				if opts.Allowed != nil && !opts.Allowed(utext) {
					continue
				}
				if opts.WordPrefix != nil && c != prevLabel {
					adj += opts.WordPrefix(lastWord(text+utext)) - opts.WordPrefix(lastWord(text))
				}
				if opts.Bias != nil && c != prevLabel {
					prefix := text
					for _, r := range utext {
						adj += opts.Bias(prefix, r)
						prefix += string(r)
					}
				}
			}
			if adj > bestAdj {
				best, bestAdj = c, adj
			}
		}
		if best < 0 {
			continue
		}
		score += bestAdj
		repeat := best == prevLabel
		prevLabel = best
		if best == m.Blank {
			continue
		}
		if best == nullCode {
			if len(chars) > 0 && !pendingSpace {
				pendingSpace = true
				text += " "
			}
			lastCharEnd = t + 1
			continue
		}
		id := codeToID[best]
		utext := m.Unichars[id].Text
		if repeat && len(chars) > 0 {
			c := &chars[len(chars)-1]
			c.End = t + 1
			if row[best] > c.Confidence {
				c.Confidence = row[best]
			}
			lastCharEnd = t + 1
			continue
		}
		gap := 0
		if lastCharEnd >= 0 {
			gap = t - lastCharEnd
		}
		chars = append(chars, Char{Text: utext, UnicharID: id, Start: t, End: t + 1,
			Confidence: row[best], GapBefore: gap, SpaceBefore: pendingSpace})
		pendingSpace = false
		text += utext
		lastCharEnd = t + 1
	}
	if text != "" && !strings.HasSuffix(text, " ") {
		if opts.WordPrefix != nil {
			score -= opts.WordPrefix(lastWord(text))
		}
		if opts.WordBonus != nil {
			score += opts.WordBonus(lastWord(text))
		}
	}
	if m.RTL {
		chars = visualToLogical(chars)
	}
	return []*Hypothesis{{Text: lineText(chars), Chars: chars, Score: score}}, nil
}

// LogicalWord converts one scan-order (visual) word from an
// RTL model to logical order: RTL runs reversed, LTR/digit
// runs intact, segment order flipped — the word-level mirror
// of visualToLogical, for dictionary lookup during beam
// decode (hooks see visual words; dictionaries list logical
// ones). Neutrals follow the RTL reversal, as in
// visualToLogical.
func LogicalWord(visual string) string {
	runes := []rune(visual)
	type segment struct {
		start, end int
		strong     bool
	}
	var segs []segment
	for i := 0; i < len(runes); {
		strong := isLTRChar(string(runes[i]))
		j := i + 1
		for j < len(runes) && isLTRChar(string(runes[j])) == strong {
			j++
		}
		segs = append(segs, segment{i, j, strong})
		i = j
	}
	var b strings.Builder
	for s := len(segs) - 1; s >= 0; s-- {
		sg := segs[s]
		if sg.strong {
			b.WriteString(string(runes[sg.start:sg.end]))
		} else {
			for k := sg.end - 1; k >= sg.start; k-- {
				b.WriteRune(runes[k])
			}
		}
	}
	return b.String()
}
