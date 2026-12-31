package lstm

import (
	"fmt"
	"math"
)

// ScoreText is CTC forced alignment: log probability that the
// line image's emission sequence collapses to exactly text,
// summed over all alignments (standard CTC forward algorithm).
// Closed-set candidate scoring: compare candidate readings of
// the same line image; higher (less negative) wins. Space maps
// to the NULL code; a rune outside the model charset errors.
// RTL models: text is logical order, reversed to visual here.
func (m *Model) ScoreText(probs [][]float64, text string) (float64, error) {
	codeToID, nullCode, err := m.codeMap()
	if err != nil {
		return 0, err
	}
	_ = codeToID
	textToCode := map[string]int{}
	for id, u := range m.Unichars {
		if isSpecialText(u.Text) || u.Text == "NULL" {
			continue
		}
		textToCode[u.Text] = int(m.Recoder[id].Codes[0])
	}
	runes := []rune(text)
	if m.RTL {
		for i, j := 0, len(runes)-1; i < j; i, j = i+1, j-1 {
			runes[i], runes[j] = runes[j], runes[i]
		}
	}
	var labels []int
	for _, r := range runes {
		if r == ' ' {
			if nullCode < 0 {
				return 0, fmt.Errorf("lstm: model has no NULL space code")
			}
			labels = append(labels, nullCode)
			continue
		}
		code, ok := textToCode[string(r)]
		if !ok {
			return 0, fmt.Errorf("lstm: %q not in model charset", r)
		}
		labels = append(labels, code)
	}
	// Extended sequence: blank, l1, blank, l2, ..., blank.
	ext := make([]int, 0, 2*len(labels)+1)
	ext = append(ext, m.Blank)
	for _, l := range labels {
		ext = append(ext, l, m.Blank)
	}
	negInf := math.Inf(-1)
	prev := make([]float64, len(ext))
	for i := range prev {
		prev[i] = negInf
	}
	if len(probs) == 0 {
		return negInf, nil
	}
	prev[0] = logPInf(probs[0][ext[0]])
	if len(ext) > 1 {
		prev[1] = logPInf(probs[0][ext[1]])
	}
	for t := 1; t < len(probs); t++ {
		cur := make([]float64, len(ext))
		for s := range ext {
			v := prev[s]
			if s >= 1 {
				v = logAddInf(v, prev[s-1])
			}
			if s >= 2 && ext[s] != m.Blank && ext[s] != ext[s-2] {
				v = logAddInf(v, prev[s-2])
			}
			cur[s] = v + logPInf(probs[t][ext[s]])
		}
		prev = cur
	}
	if len(ext) == 1 {
		return prev[0], nil
	}
	return logAddInf(prev[len(ext)-1], prev[len(ext)-2]), nil
}

// True -Inf arithmetic for the forward algorithm: beam's
// negInf sentinel (-1e100) overflows exp() differences here.
func logPInf(p float64) float64 {
	if p <= 0 {
		return math.Inf(-1)
	}
	return math.Log(p)
}

func logAddInf(a, b float64) float64 {
	if math.IsInf(a, -1) {
		return b
	}
	if math.IsInf(b, -1) {
		return a
	}
	if a < b {
		a, b = b, a
	}
	return a + math.Log1p(math.Exp(b-a))
}
