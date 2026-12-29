package lstm

// Forward inference, traced 2026-12-28 from Tesseract sources
// (no code copied): src/lstm/lstm.cpp (LSTM::Forward),
// functions.h (FFunc=logistic, GFunc=HFunc=tanh), convolve.cpp
// (patch stacking order, randomized out-of-image fill),
// maxpool.cpp/reconfig.cpp (grouping, OutputShape floor
// division), reversed.cpp (Reversed/RTLReversed/XYTranspose:
// transform, run child, transform back), fullyconnected.cpp
// (matrix dot + bias column, per-type activation, softmax).
//
// LSTM step (lstm.cpp): source = input ++ previous output;
// CI = tanh(W·source), GI/GF1/GO = logistic(W·source);
// state = GF1*state + GI*CI, clipped to ±100 (kStateClip);
// output = GO * tanh(state). State and previous output start
// at zero and reset at the end of each row. SummLSTM
// (NT_LSTM_SUMMARY) is the same step but emits only the last
// time step of each row, collapsing width to 1 — combined with
// XYTranspose around it, that summarizes each column top to
// bottom into one vector per x position.
//
// Deviations, stated plainly:
//   - Float path from dequantized weights (Matrix.Weight)
//     instead of upstream int8 accumulation; inputs are
//     tensor int8/127. Results should track upstream closely,
//     not bit-exactly.
//   - Convolve out-of-image patch entries are +1 (paper white
//     in the [-1,1] mapping) where upstream randomizes them.
//     Deterministic beats faithful noise.
//   - Exact tanh/logistic instead of upstream lookup tables.

import (
	"fmt"
	"math"

	"github.com/LaPingvino/tompouce/internal/traineddata"
)

// grid is one layer's activations: Width x Height positions,
// Depth features each, data[(y*Width+x)*Depth+d].
type grid struct {
	w, h, depth int
	data        []float64
}

func newGrid(w, h, depth int) *grid {
	return &grid{w: w, h: h, depth: depth, data: make([]float64, w*h*depth)}
}

func (g *grid) at(x, y, d int) float64 { return g.data[(y*g.w+x)*g.depth+d] }
func (g *grid) set(x, y, d int, v float64) {
	g.data[(y*g.w+x)*g.depth+d] = v
}

// Model is a parsed LSTM traineddata ready to run: weight tree,
// unicharset and recoder. Load once, RecognizeLine many times.
type Model struct {
	root      *traineddata.Node
	Unichars  []traineddata.Unichar
	Recoder   []traineddata.Recoded
	CodeRange int // network output classes
	Blank     int // CTC blank code: the network header's nullChar
	// RTL is true when the model's charset is majority
	// right-to-left script (Arabic, Hebrew, ...). Such models
	// emit characters in visual (left-to-right scan) order;
	// decode reverses them to logical order. Detection is from
	// the model charset, not the caller's language tag: the
	// model decides emission order, and a fa tag on a Latin
	// model must not reverse Latin text.
	RTL         bool
	InputHeight int
	XScale      int
	Version     string // traineddata version component
}

// LoadModel parses traineddata bytes into a runnable Model.
// It errors when the file has no LSTM component, unicharset or
// recoder, or the tree shape is not one this engine runs.
func LoadModel(data []byte) (*Model, error) {
	f, err := traineddata.Parse(data)
	if err != nil {
		return nil, err
	}
	root, err := f.Weights()
	if err != nil {
		return nil, err
	}
	ucs, err := f.Unicharset()
	if err != nil {
		return nil, err
	}
	rec, codeRange, err := f.Recoder()
	if err != nil {
		return nil, err
	}
	net, err := f.Network()
	if err != nil {
		return nil, err
	}
	// The CTC blank is the network header's nullChar, NOT
	// codeRange-1 in general. eng/por/epo recode Joined/Broken
	// onto codeRange-1 and nullChar agrees; fas has an identity
	// recoder (codeRange == unichar count) with nullChar 2,
	// Broken's own code, while codeRange-1 is a real character.
	// Trust nullChar; it is what training used as blank.
	blank := int(net.NullChar)
	if blank < 0 || blank >= codeRange {
		return nil, fmt.Errorf("lstm: network nullChar %d outside code range %d", blank, codeRange)
	}
	m := &Model{
		root: root, Unichars: ucs, Recoder: rec,
		CodeRange: codeRange, Blank: blank,
		RTL:    charsetRTL(ucs),
		XScale: root.XScaleFactor(), Version: f.VersionString(),
	}
	for _, n := range root.Flatten() {
		if n.Type == "Input" && n.Shape != nil && m.InputHeight == 0 {
			m.InputHeight = n.Shape.Height
		}
		// Dequantize once at load: the forward pass then dots
		// plain float64 rows instead of re-deriving every
		// weight (bounds check + int8*scale) per multiply,
		// and concurrent line recognition only reads them.
		if n.Matrix != nil {
			n.Matrix.Dequantized()
		}
		for _, g := range n.Gates {
			g.Matrix.Dequantized()
		}
	}
	if m.InputHeight <= 0 {
		return nil, fmt.Errorf("lstm: model has no Input height")
	}
	if root.Outputs != codeRange {
		return nil, fmt.Errorf("lstm: network outputs %d, recoder code range %d", root.Outputs, codeRange)
	}
	return m, nil
}

// Forward runs the network over a prepared line tensor and
// returns per-timestep class probabilities: probs[t][class],
// t covering XScale scaled pixels each. Rows sum to 1 when the
// network ends in Softmax (eng does).
func (m *Model) Forward(t *Tensor) ([][]float64, error) {
	if t.Height != m.InputHeight {
		return nil, fmt.Errorf("lstm: tensor height %d, model wants %d", t.Height, m.InputHeight)
	}
	in := newGrid(t.Width, t.Height, 1)
	for y := 0; y < t.Height; y++ {
		for x := 0; x < t.Width; x++ {
			in.set(x, y, 0, t.FloatAt(x, y))
		}
	}
	out, err := forwardNode(m.root, in)
	if err != nil {
		return nil, err
	}
	if out.h != 1 {
		return nil, fmt.Errorf("lstm: network output height %d, want 1 (not a line model?)", out.h)
	}
	probs := make([][]float64, out.w)
	for x := 0; x < out.w; x++ {
		row := make([]float64, out.depth)
		for d := 0; d < out.depth; d++ {
			row[d] = out.at(x, 0, d)
		}
		probs[x] = row
	}
	return probs, nil
}

func forwardNode(n *traineddata.Node, in *grid) (*grid, error) {
	switch n.Type {
	case "Input":
		return in, nil
	case "Series":
		cur := in
		var err error
		for _, c := range n.Children {
			if cur, err = forwardNode(c, cur); err != nil {
				return nil, err
			}
		}
		return cur, nil
	case "Convolve":
		return convolve(n, in), nil
	case "Maxpool":
		return maxpool(n, in), nil
	case "Reconfig":
		return reconfig(n, in), nil
	case "Tanh", "Logistic", "Relu", "Softmax", "FullyConnected":
		return fullyConnected(n, in)
	case "LSTM", "SummLSTM":
		return lstmForward(n, in, n.Type == "SummLSTM")
	case "XYTranspose":
		if len(n.Children) != 1 {
			return nil, fmt.Errorf("lstm: XYTranspose %q has %d children", n.Name, len(n.Children))
		}
		out, err := forwardNode(n.Children[0], transpose(in))
		if err != nil {
			return nil, err
		}
		return transpose(out), nil
	case "Reversed", "RTLReversed":
		if len(n.Children) != 1 {
			return nil, fmt.Errorf("lstm: %s %q has %d children", n.Type, n.Name, len(n.Children))
		}
		out, err := forwardNode(n.Children[0], reverseX(in))
		if err != nil {
			return nil, err
		}
		return reverseX(out), nil
	}
	return nil, fmt.Errorf("lstm: unsupported node type %q (%q)", n.Type, n.Name)
}

// convolve stacks the (2*halfX+1)x(2*halfY+1) neighbourhood of
// each position into its feature vector, x offset outer, y
// offset inner, feature innermost (convolve.cpp). Out-of-image
// entries are +1 paper white; upstream randomizes them.
func convolve(n *traineddata.Node, in *grid) *grid {
	kx, ky := 2*n.HalfX+1, 2*n.HalfY+1
	out := newGrid(in.w, in.h, in.depth*kx*ky)
	for y := 0; y < in.h; y++ {
		for x := 0; x < in.w; x++ {
			d := 0
			for dx := -n.HalfX; dx <= n.HalfX; dx++ {
				for dy := -n.HalfY; dy <= n.HalfY; dy++ {
					sx, sy := x+dx, y+dy
					for f := 0; f < in.depth; f++ {
						v := 1.0
						if sx >= 0 && sx < in.w && sy >= 0 && sy < in.h {
							v = in.at(sx, sy, f)
						}
						out.set(x, y, d, v)
						d++
					}
				}
			}
		}
	}
	return out
}

// maxpool reduces each xScale x yScale group to its per-feature
// maximum. Output size is floor division (reconfig.cpp
// OutputShape); a partial group at the right/bottom edge is
// dropped, not pooled.
func maxpool(n *traineddata.Node, in *grid) *grid {
	ow, oh := in.w/n.XScale, in.h/n.YScale
	out := newGrid(ow, oh, in.depth)
	for y := 0; y < oh; y++ {
		for x := 0; x < ow; x++ {
			for f := 0; f < in.depth; f++ {
				best := math.Inf(-1)
				for dy := 0; dy < n.YScale; dy++ {
					for dx := 0; dx < n.XScale; dx++ {
						if v := in.at(x*n.XScale+dx, y*n.YScale+dy, f); v > best {
							best = v
						}
					}
				}
				out.set(x, y, f, best)
			}
		}
	}
	return out
}

// reconfig stacks each xScale x yScale group into the feature
// vector at offset (dx*yScale+dy)*depth (reconfig.cpp).
func reconfig(n *traineddata.Node, in *grid) *grid {
	ow, oh := in.w/n.XScale, in.h/n.YScale
	out := newGrid(ow, oh, in.depth*n.XScale*n.YScale)
	for y := 0; y < oh; y++ {
		for x := 0; x < ow; x++ {
			for dx := 0; dx < n.XScale; dx++ {
				for dy := 0; dy < n.YScale; dy++ {
					base := (dx*n.YScale + dy) * in.depth
					for f := 0; f < in.depth; f++ {
						out.set(x, y, base+f, in.at(x*n.XScale+dx, y*n.YScale+dy, f))
					}
				}
			}
		}
	}
	return out
}

func fullyConnected(n *traineddata.Node, in *grid) (*grid, error) {
	if in.depth != n.Inputs {
		return nil, fmt.Errorf("lstm: %s %q wants %d inputs, got depth %d", n.Type, n.Name, n.Inputs, in.depth)
	}
	out := newGrid(in.w, in.h, n.Outputs)
	row := make([]float64, n.Outputs)
	for y := 0; y < in.h; y++ {
		for x := 0; x < in.w; x++ {
			src := in.data[(y*in.w+x)*in.depth : (y*in.w+x+1)*in.depth]
			matVecInto(row, n.Matrix, src)
			switch n.Type {
			case "Tanh":
				for i := range row {
					row[i] = math.Tanh(row[i])
				}
			case "Logistic":
				for i := range row {
					row[i] = logistic(row[i])
				}
			case "Relu":
				for i := range row {
					if row[i] < 0 {
						row[i] = 0
					}
				}
			case "Softmax":
				softmax(row)
			}
			copy(out.data[(y*out.w+x)*out.depth:(y*out.w+x+1)*out.depth], row)
		}
	}
	return out, nil
}

// matVecInto is WeightMatrix::MatrixDotVector in float: row
// dot source, plus the bias in the last column, written into
// out (len == m.Rows) so the per-timestep path allocates
// nothing. LoadModel dequantizes the weights up front so the
// inner loop is a plain float64 dot over a row slice, four
// accumulators wide for instruction-level parallelism. That
// reassociates the sum, so probabilities can differ from the
// naive ascending loop in the last ulps; measured output
// (text, boxes, rounded confidences, ratchet) is unchanged,
// and Version is bumped for the ulps.
func matVecInto(out []float64, m *traineddata.Matrix, src []float64) {
	w := m.Floats
	if w == nil { // matrix not dequantized (direct construction)
		for r := 0; r < m.Rows; r++ {
			sum := m.Weight(r, m.Cols-1)
			for c, v := range src {
				sum += m.Weight(r, c) * v
			}
			out[r] = sum
		}
		return
	}
	cols := m.Cols
	for r := 0; r < m.Rows; r++ {
		row := w[r*cols : r*cols+cols]
		s0, s1, s2, s3 := row[cols-1], 0.0, 0.0, 0.0
		c := 0
		for ; c+4 <= len(src); c += 4 {
			s0 += row[c] * src[c]
			s1 += row[c+1] * src[c+1]
			s2 += row[c+2] * src[c+2]
			s3 += row[c+3] * src[c+3]
		}
		for ; c < len(src); c++ {
			s0 += row[c] * src[c]
		}
		out[r] = (s0 + s1) + (s2 + s3)
	}
}

func logistic(x float64) float64 { return 1 / (1 + math.Exp(-x)) }

func softmax(row []float64) {
	max := math.Inf(-1)
	for _, v := range row {
		if v > max {
			max = v
		}
	}
	sum := 0.0
	for i, v := range row {
		row[i] = math.Exp(v - max)
		sum += row[i]
	}
	for i := range row {
		row[i] /= sum
	}
}

func transpose(in *grid) *grid {
	out := newGrid(in.h, in.w, in.depth)
	for y := 0; y < in.h; y++ {
		for x := 0; x < in.w; x++ {
			for d := 0; d < in.depth; d++ {
				out.set(y, x, d, in.at(x, y, d))
			}
		}
	}
	return out
}

func reverseX(in *grid) *grid {
	out := newGrid(in.w, in.h, in.depth)
	for y := 0; y < in.h; y++ {
		for x := 0; x < in.w; x++ {
			for d := 0; d < in.depth; d++ {
				out.set(in.w-1-x, y, d, in.at(x, y, d))
			}
		}
	}
	return out
}

// lstmForward runs one LSTM (or SummLSTM) layer: per row, a
// sequence over x with zero initial state/output, reset per
// row. SummLSTM emits only each row's last step (width 1).
// 2-D LSTMs (GFS gate) are refused, not approximated.
func lstmForward(n *traineddata.Node, in *grid, summary bool) (*grid, error) {
	if in.depth != n.Inputs {
		return nil, fmt.Errorf("lstm: %s %q wants %d inputs, got depth %d", n.Type, n.Name, n.Inputs, in.depth)
	}
	gates := map[string]*traineddata.Matrix{}
	for _, g := range n.Gates {
		gates[g.Name] = g.Matrix
	}
	if gates["GFS"] != nil {
		return nil, fmt.Errorf("lstm: %s %q is 2-D (GFS gate), not supported yet", n.Type, n.Name)
	}
	for _, name := range []string{"CI", "GI", "GF1", "GO"} {
		if gates[name] == nil {
			return nil, fmt.Errorf("lstm: %s %q missing gate %s", n.Type, n.Name, name)
		}
	}
	ns := n.Outputs
	ow := in.w
	if summary {
		ow = 1
	}
	out := newGrid(ow, in.h, ns)
	src := make([]float64, n.Inputs+ns)
	ci := make([]float64, ns)
	gi := make([]float64, ns)
	gf := make([]float64, ns)
	go_ := make([]float64, ns)
	for y := 0; y < in.h; y++ {
		state := make([]float64, ns)
		prev := make([]float64, ns)
		for x := 0; x < in.w; x++ {
			copy(src, in.data[(y*in.w+x)*in.depth:(y*in.w+x+1)*in.depth])
			copy(src[in.depth:], prev)
			matVecInto(ci, gates["CI"], src)
			matVecInto(gi, gates["GI"], src)
			matVecInto(gf, gates["GF1"], src)
			matVecInto(go_, gates["GO"], src)
			for i := 0; i < ns; i++ {
				state[i] = logistic(gf[i])*state[i] + logistic(gi[i])*math.Tanh(ci[i])
				if state[i] > 100 {
					state[i] = 100
				} else if state[i] < -100 {
					state[i] = -100
				}
				prev[i] = logistic(go_[i]) * math.Tanh(state[i])
			}
			if summary {
				if x == in.w-1 {
					for d, v := range prev {
						out.set(0, y, d, v)
					}
				}
			} else {
				for d, v := range prev {
					out.set(x, y, d, v)
				}
			}
		}
	}
	return out, nil
}

// charsetRTL reports whether the unicharset's letters are
// majority right-to-left script. Ranges: Hebrew, Arabic (incl.
// supplements and presentation forms), Syriac, Thaana, NKo,
// Samaritan, Mandaic. Digits and punctuation do not vote.
func charsetRTL(ucs []traineddata.Unichar) bool {
	rtl, ltr := 0, 0
	for _, u := range ucs {
		for _, r := range u.Text {
			switch {
			case isRTLRune(r):
				rtl++
			case r >= 'A' && r <= 'Z' || r >= 'a' && r <= 'z' ||
				r >= 0x00C0 && r <= 0x024F || // Latin extended
				r >= 0x0370 && r <= 0x03FF || // Greek
				r >= 0x0400 && r <= 0x04FF: // Cyrillic
				ltr++
			}
		}
	}
	return rtl > 0 && rtl >= ltr
}

// isRTLRune is the strong-RTL letter test charsetRTL and the
// decoder's visual-to-logical reversal share.
func isRTLRune(r rune) bool {
	switch {
	case r >= 0x0590 && r <= 0x05FF, // Hebrew
		r >= 0x0600 && r <= 0x06FF, // Arabic
		r >= 0x0700 && r <= 0x074F, // Syriac
		r >= 0x0750 && r <= 0x077F, // Arabic Supplement
		r >= 0x0780 && r <= 0x07BF, // Thaana
		r >= 0x07C0 && r <= 0x07FF, // NKo
		r >= 0x0800 && r <= 0x085F, // Samaritan, Mandaic
		r >= 0x08A0 && r <= 0x08FF, // Arabic Extended-A
		r >= 0xFB1D && r <= 0xFDFF, // presentation forms
		r >= 0xFE70 && r <= 0xFEFF:
		// Arabic digits (U+0660.., U+06F0..) are weak-directional
		// number runs, not strong RTL: they read left-to-right
		// inside RTL text, so they must not vote or reverse.
		return !(r >= 0x0660 && r <= 0x0669 || r >= 0x06F0 && r <= 0x06F9)
	}
	return false
}
