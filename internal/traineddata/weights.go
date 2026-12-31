package traineddata

// Serialized network weights: the layer tree at the start of the
// LSTM component, before the spec string and recognizer tail
// (see Network). Layout established 2026-12-28 from the eng
// fixture byte-for-byte and the Tesseract sources named below;
// no code copied.
//
// Every node starts with the common Network header
// (src/lstm/network.cpp, Network::Serialize): int8 0 marker
// (NT_NONE; the type is then named by string so enum reordering
// cannot break old files), type name string (uint32 length +
// bytes), int8 training state, int8 needs-backprop, int32 flags,
// int32 ni (inputs), int32 no (outputs), int32 num_weights,
// name string. What follows is per type:
//
//   - Plumbing (Series, Parallel, Reversed, RTLReversed,
//     XYTranspose; src/lstm/plumbing.cpp): uint32 child count,
//     each child serialized recursively, then — when flag
//     NF_LAYER_SPECIFIC_LR (64) is set — a GenericVector<float>
//     of per-child learning rates (int32 count + float32s;
//     src/ccutil/genericvector.h). Eng flags are 192 = 64|128
//     (layer-specific LR | Adam) on every node.
//   - Input (src/lstm/input.cpp, src/lstm/static_shape.h):
//     StaticShape as five int32: batch, height, width, depth,
//     loss type. Zero width means variable.
//   - Convolve (src/lstm/convolve.cpp): int32 half_x, int32
//     half_y. No learned weights: it stacks the
//     (2*half_x+1)x(2*half_y+1) neighbourhood into the feature
//     vector; the following fully-connected layer holds the
//     actual convolution filters.
//   - Maxpool / Reconfig (src/lstm/reconfig.cpp,
//     src/lstm/maxpool.cpp): int32 x_scale, int32 y_scale.
//   - FullyConnected family (Tanh, Logistic, Relu, Softmax,
//     FullyConnected; src/lstm/fullyconnected.cpp): one
//     WeightMatrix of shape [no, ni+1]; the last column is the
//     bias, there is no separate bias vector.
//   - LSTM / SummLSTM (src/lstm/lstm.cpp): int32 na (gate input
//     width = ni + ns, or ni + 2*ns when 2-D), then one
//     WeightMatrix [ns, na+1] per gate in WeightType order
//     CI, GI, GF1, (GFS when 2-D), GO. ns == no for the plain
//     and summarizing forms parsed here.
//
// WeightMatrix (src/lstm/weightmatrix.cpp): one mode byte
// (1 = int8, 4 = Adam, 128 = double), then the matrix as a
// GENERIC_2D_ARRAY (src/ccstruct/matrix.h): int32 dim1, int32
// dim2, the empty value (1 byte int8, 4 or 8 bytes float), then
// dim1*dim2 values row-major. Int8 mode then stores the row
// scales as a GenericVector: int32 count (== dim1) + that many
// float64 (float32 in the pre-double format, mode without 128).
// Eng mode is 133 = int8|Adam|double on all 18 matrices.
// tessdata_best models ship in training state (node Training
// flag set) with plain float64 matrices (mode 128) and a
// bigger network (eng best: Lfys64/Lfx512 vs fast Lfys48/
// Lfx192, 15.4MB vs 4.1MB); they parse and run as-is. A true
// training checkpoint with appended Adam/update matrices
// would misalign and fail the consumed-bytes check in
// Weights() — honest error, never a silent misread.
//
// Scales are stored as written in the file. Upstream writes
// in-memory scale * INT8_MAX, where in-memory scale is
// max_abs_weight / INT8_MAX^2 (the extra factor because int8
// inputs also carry INT8_MAX in the int accumulation), so the
// file scale of a row is about max_abs/127 and the float
// weight is int8 * file_scale. Matrix.Weight applies exactly
// that. (An earlier slice divided by 127 once more; inference
// on the eng fixture proved that 127x too small — constant
// bias-only output — and int8*file_scale reads the page.)

import (
	"encoding/binary"
	"fmt"
	"math"
)

// FlagLayerSpecificLR is NF_LAYER_SPECIFIC_LR: plumbing nodes
// serialize a learning-rate vector after their children.
const FlagLayerSpecificLR = 64

// FlagAdam is NF_ADAM.
const FlagAdam = 128

// Shape is an Input node's StaticShape. Zero width (or height)
// means variable, determined at runtime.
type Shape struct {
	Batch, Height, Width, Depth int
	LossType                    int // 0 = none, 1 = CTC upstream
}

// Matrix is one serialized WeightMatrix. Exactly one of Int8 /
// Floats is set. Rows is the output count, Cols the input count
// plus one bias column (last). Scales is per-row, as stored in
// the file, int8 mode only.
type Matrix struct {
	Mode   int
	Rows   int
	Cols   int
	Int8   []int8
	Floats []float64
	Scales []float64
	Offset int // byte offset within the LSTM component
	Bytes  int // serialized size
}

// Weight is the dequantized weight at (row, col); col == Cols-1
// is the bias. Out-of-range indexes return 0.
func (m *Matrix) Weight(row, col int) float64 {
	if m == nil || row < 0 || row >= m.Rows || col < 0 || col >= m.Cols {
		return 0
	}
	i := row*m.Cols + col
	if m.Int8 != nil {
		return float64(m.Int8[i]) * m.Scales[row]
	}
	return m.Floats[i]
}

// Dequantized returns the matrix as row-major float64 weights,
// computing and caching them in Floats on first call for an
// int8 matrix. Values are exactly Weight(row, col) per entry.
// Not safe for concurrent first calls; callers that run the
// matrix concurrently dequantize once at load time.
func (m *Matrix) Dequantized() []float64 {
	if m.Floats != nil {
		return m.Floats
	}
	m.Floats = make([]float64, m.Rows*m.Cols)
	for r := 0; r < m.Rows; r++ {
		scale := m.Scales[r]
		row := m.Floats[r*m.Cols : (r+1)*m.Cols]
		for c, v := range m.Int8[r*m.Cols : (r+1)*m.Cols] {
			row[c] = float64(v) * scale
		}
	}
	return m.Floats
}

// Gate is one LSTM gate matrix, named in serialization order.
type Gate struct {
	Name   string // CI, GI, GF1, GFS, GO
	Matrix *Matrix
}

// Node is one serialized network layer. Children is set for
// plumbing types; Shape for Input; HalfX/HalfY for Convolve;
// XScale/YScale for Maxpool/Reconfig; NA and Gates for
// LSTM/SummLSTM; Matrix for the fully-connected family.
type Node struct {
	Type          string
	Name          string
	Training      bool
	NeedsBackprop bool
	Flags         int
	Inputs        int // ni
	Outputs       int // no
	NumWeights    int
	Offset        int // byte offset within the LSTM component
	Bytes         int // serialized size including children

	Children       []*Node
	LearningRates  []float32
	Shape          *Shape
	HalfX, HalfY   int
	XScale, YScale int
	NA             int
	Gates          []Gate
	Matrix         *Matrix
}

// Flatten returns the tree in preorder, root first.
func (n *Node) Flatten() []*Node {
	out := []*Node{n}
	for _, c := range n.Children {
		out = append(out, c.Flatten()...)
	}
	return out
}

// XScaleFactor is the integer reduction the network applies to
// the time (x) sequence: Maxpool/Reconfig contribute their
// x_scale, plumbing composes children (Series multiplies,
// Parallel takes the minimum path, the transpose/reverse
// wrappers pass their child's factor through — XYTranspose
// transposes y, it does not shrink x). Eng: 3, from Mp3,3.
func (n *Node) XScaleFactor() int {
	switch n.Type {
	case "Maxpool", "Reconfig":
		if n.XScale > 0 {
			return n.XScale
		}
		return 1
	case "Series":
		f := 1
		for _, c := range n.Children {
			f *= c.XScaleFactor()
		}
		return f
	case "Parallel":
		f := 0
		for _, c := range n.Children {
			if cf := c.XScaleFactor(); f == 0 || cf < f {
				f = cf
			}
		}
		if f == 0 {
			return 1
		}
		return f
	case "Reversed", "RTLReversed", "XYTranspose":
		if len(n.Children) > 0 {
			return n.Children[0].XScaleFactor()
		}
		return 1
	}
	return 1
}

var plumbingTypes = map[string]bool{
	"Series": true, "Parallel": true, "Reversed": true,
	"RTLReversed": true, "XYTranspose": true,
}

var fullyConnectedTypes = map[string]bool{
	"Tanh": true, "Logistic": true, "Relu": true,
	"Softmax": true, "FullyConnected": true,
}

type weightReader struct {
	b     []byte
	pos   int
	order binary.ByteOrder
}

func (r *weightReader) take(n int, what string) ([]byte, error) {
	if n < 0 || r.pos+n > len(r.b) {
		return nil, fmt.Errorf("traineddata: weights truncated at %d reading %s (%d bytes, component %d)",
			r.pos, what, n, len(r.b))
	}
	out := r.b[r.pos : r.pos+n]
	r.pos += n
	return out, nil
}

func (r *weightReader) u8(what string) (int, error) {
	b, err := r.take(1, what)
	if err != nil {
		return 0, err
	}
	return int(b[0]), nil
}

func (r *weightReader) i32(what string) (int, error) {
	b, err := r.take(4, what)
	if err != nil {
		return 0, err
	}
	return int(int32(r.order.Uint32(b))), nil
}

func (r *weightReader) str(what string) (string, error) {
	n, err := r.i32(what + " length")
	if err != nil {
		return "", err
	}
	if n < 0 || n > 4096 {
		return "", fmt.Errorf("traineddata: weights %s length %d implausible at %d", what, n, r.pos-4)
	}
	b, err := r.take(n, what)
	if err != nil {
		return "", err
	}
	return string(b), nil
}

func (r *weightReader) matrix(what string) (*Matrix, error) {
	start := r.pos
	mode, err := r.u8(what + " mode")
	if err != nil {
		return nil, err
	}
	rows, err := r.i32(what + " dim1")
	if err != nil {
		return nil, err
	}
	cols, err := r.i32(what + " dim2")
	if err != nil {
		return nil, err
	}
	if rows <= 0 || cols <= 0 || rows > 1<<20 || cols > 1<<20 {
		return nil, fmt.Errorf("traineddata: weights %s dims %dx%d implausible at %d", what, rows, cols, start)
	}
	m := &Matrix{Mode: mode, Rows: rows, Cols: cols, Offset: start}
	elems := rows * cols
	switch {
	case mode&1 != 0: // int8
		if _, err := r.take(1, what+" empty"); err != nil {
			return nil, err
		}
		raw, err := r.take(elems, what+" int8 data")
		if err != nil {
			return nil, err
		}
		m.Int8 = make([]int8, elems)
		for i, v := range raw {
			m.Int8[i] = int8(v)
		}
		n, err := r.i32(what + " scale count")
		if err != nil {
			return nil, err
		}
		if n != rows {
			return nil, fmt.Errorf("traineddata: weights %s has %d scales for %d rows at %d", what, n, rows, start)
		}
		m.Scales = make([]float64, n)
		for i := range m.Scales {
			if mode&128 != 0 {
				b, err := r.take(8, what+" scale")
				if err != nil {
					return nil, err
				}
				m.Scales[i] = math.Float64frombits(r.order.Uint64(b))
			} else {
				b, err := r.take(4, what+" scale")
				if err != nil {
					return nil, err
				}
				m.Scales[i] = float64(math.Float32frombits(r.order.Uint32(b)))
			}
			if math.IsNaN(m.Scales[i]) || math.IsInf(m.Scales[i], 0) || m.Scales[i] < 0 {
				return nil, fmt.Errorf("traineddata: weights %s scale %d is %g at %d", what, i, m.Scales[i], start)
			}
		}
	case mode&128 != 0: // float64
		if _, err := r.take(8, what+" empty"); err != nil {
			return nil, err
		}
		m.Floats = make([]float64, elems)
		for i := range m.Floats {
			b, err := r.take(8, what+" float data")
			if err != nil {
				return nil, err
			}
			m.Floats[i] = math.Float64frombits(r.order.Uint64(b))
		}
	default: // float32, pre-double format
		if _, err := r.take(4, what+" empty"); err != nil {
			return nil, err
		}
		m.Floats = make([]float64, elems)
		for i := range m.Floats {
			b, err := r.take(4, what+" float data")
			if err != nil {
				return nil, err
			}
			m.Floats[i] = float64(math.Float32frombits(r.order.Uint32(b)))
		}
	}
	m.Bytes = r.pos - start
	return m, nil
}

func (r *weightReader) node(depth int) (*Node, error) {
	if depth > 32 {
		return nil, fmt.Errorf("traineddata: weights nesting deeper than 32 at %d", r.pos)
	}
	start := r.pos
	marker, err := r.u8("node marker")
	if err != nil {
		return nil, err
	}
	if marker != 0 {
		return nil, fmt.Errorf("traineddata: weights node marker %d at %d, want 0 (NT_NONE)", marker, start)
	}
	typ, err := r.str("node type")
	if err != nil {
		return nil, err
	}
	training, err := r.u8("training state")
	if err != nil {
		return nil, err
	}
	backprop, err := r.u8("needs-backprop")
	if err != nil {
		return nil, err
	}
	n := &Node{Type: typ, Training: training != 0, NeedsBackprop: backprop != 0, Offset: start}
	if n.Flags, err = r.i32("flags"); err != nil {
		return nil, err
	}
	if n.Inputs, err = r.i32("ni"); err != nil {
		return nil, err
	}
	if n.Outputs, err = r.i32("no"); err != nil {
		return nil, err
	}
	if n.NumWeights, err = r.i32("num_weights"); err != nil {
		return nil, err
	}
	if n.Name, err = r.str("node name"); err != nil {
		return nil, err
	}
	if n.Inputs < 0 || n.Outputs < 0 || n.NumWeights < 0 ||
		n.Inputs > 1<<24 || n.Outputs > 1<<24 || n.NumWeights > 1<<31-1 {
		return nil, fmt.Errorf("traineddata: weights %s %q header ni=%d no=%d num_weights=%d implausible at %d",
			typ, n.Name, n.Inputs, n.Outputs, n.NumWeights, start)
	}

	switch {
	case plumbingTypes[typ]:
		count, err := r.i32(typ + " child count")
		if err != nil {
			return nil, err
		}
		if count < 1 || count > 10000 {
			return nil, fmt.Errorf("traineddata: weights %s %q child count %d implausible at %d", typ, n.Name, count, start)
		}
		sum := 0
		for i := 0; i < count; i++ {
			child, err := r.node(depth + 1)
			if err != nil {
				return nil, err
			}
			n.Children = append(n.Children, child)
			sum += child.NumWeights
		}
		if sum != n.NumWeights {
			return nil, fmt.Errorf("traineddata: weights %s %q num_weights %d, children sum %d", typ, n.Name, n.NumWeights, sum)
		}
		if n.Flags&FlagLayerSpecificLR != 0 {
			rates, err := r.i32(typ + " learning-rate count")
			if err != nil {
				return nil, err
			}
			if rates != count {
				return nil, fmt.Errorf("traineddata: weights %s %q has %d learning rates for %d children", typ, n.Name, rates, count)
			}
			n.LearningRates = make([]float32, rates)
			for i := range n.LearningRates {
				b, err := r.take(4, typ+" learning rate")
				if err != nil {
					return nil, err
				}
				n.LearningRates[i] = math.Float32frombits(r.order.Uint32(b))
			}
		}
	case typ == "Input":
		var v [5]int
		for i := range v {
			if v[i], err = r.i32("input shape"); err != nil {
				return nil, err
			}
			if v[i] < 0 {
				return nil, fmt.Errorf("traineddata: weights Input shape field %d is %d at %d", i, v[i], start)
			}
		}
		n.Shape = &Shape{Batch: v[0], Height: v[1], Width: v[2], Depth: v[3], LossType: v[4]}
		if n.NumWeights != 0 {
			return nil, fmt.Errorf("traineddata: weights Input num_weights %d, want 0", n.NumWeights)
		}
	case typ == "Convolve":
		if n.HalfX, err = r.i32("convolve half_x"); err != nil {
			return nil, err
		}
		if n.HalfY, err = r.i32("convolve half_y"); err != nil {
			return nil, err
		}
		if n.HalfX < 0 || n.HalfY < 0 || n.HalfX > 64 || n.HalfY > 64 {
			return nil, fmt.Errorf("traineddata: weights Convolve half extents %d,%d implausible at %d", n.HalfX, n.HalfY, start)
		}
		if want := n.Inputs * (2*n.HalfX + 1) * (2*n.HalfY + 1); n.Outputs != want {
			return nil, fmt.Errorf("traineddata: weights Convolve %q no=%d, ni %d with half %d,%d gives %d",
				n.Name, n.Outputs, n.Inputs, n.HalfX, n.HalfY, want)
		}
		if n.NumWeights != 0 {
			return nil, fmt.Errorf("traineddata: weights Convolve num_weights %d, want 0", n.NumWeights)
		}
	case typ == "Maxpool" || typ == "Reconfig":
		if n.XScale, err = r.i32(typ + " x_scale"); err != nil {
			return nil, err
		}
		if n.YScale, err = r.i32(typ + " y_scale"); err != nil {
			return nil, err
		}
		if n.XScale <= 0 || n.YScale <= 0 || n.XScale > 1024 || n.YScale > 1024 {
			return nil, fmt.Errorf("traineddata: weights %s scales %d,%d implausible at %d", typ, n.XScale, n.YScale, start)
		}
		if n.NumWeights != 0 {
			return nil, fmt.Errorf("traineddata: weights %s num_weights %d, want 0", typ, n.NumWeights)
		}
	case fullyConnectedTypes[typ]:
		m, err := r.matrix(typ + " " + n.Name)
		if err != nil {
			return nil, err
		}
		if m.Rows != n.Outputs || m.Cols != n.Inputs+1 {
			return nil, fmt.Errorf("traineddata: weights %s %q matrix %dx%d, want %dx%d (no x ni+1)",
				typ, n.Name, m.Rows, m.Cols, n.Outputs, n.Inputs+1)
		}
		if m.Rows*m.Cols != n.NumWeights {
			return nil, fmt.Errorf("traineddata: weights %s %q num_weights %d, matrix holds %d",
				typ, n.Name, n.NumWeights, m.Rows*m.Cols)
		}
		n.Matrix = m
	case typ == "LSTM" || typ == "SummLSTM":
		if n.NA, err = r.i32(typ + " na"); err != nil {
			return nil, err
		}
		ns := n.Outputs
		var gateNames []string
		switch n.NA {
		case n.Inputs + ns:
			gateNames = []string{"CI", "GI", "GF1", "GO"}
		case n.Inputs + 2*ns:
			gateNames = []string{"CI", "GI", "GF1", "GFS", "GO"}
		default:
			return nil, fmt.Errorf("traineddata: weights %s %q na=%d, ni=%d ns=%d: want ni+ns or ni+2ns",
				typ, n.Name, n.NA, n.Inputs, ns)
		}
		sum := 0
		for _, g := range gateNames {
			m, err := r.matrix(typ + " " + n.Name + " gate " + g)
			if err != nil {
				return nil, err
			}
			if m.Rows != ns || m.Cols != n.NA+1 {
				return nil, fmt.Errorf("traineddata: weights %s %q gate %s matrix %dx%d, want %dx%d (ns x na+1)",
					typ, n.Name, g, m.Rows, m.Cols, ns, n.NA+1)
			}
			n.Gates = append(n.Gates, Gate{Name: g, Matrix: m})
			sum += m.Rows * m.Cols
		}
		if sum != n.NumWeights {
			return nil, fmt.Errorf("traineddata: weights %s %q num_weights %d, gates hold %d",
				typ, n.Name, n.NumWeights, sum)
		}
	default:
		return nil, fmt.Errorf("traineddata: weights unknown node type %q (%q) at %d", typ, n.Name, start)
	}
	n.Bytes = r.pos - start
	return n, nil
}

// ParseWeights parses a serialized network tree from the start
// of b (the LSTM component) and reports bytes consumed. The
// caller checks consumption against the spec location so no
// trailing bytes go unaccounted.
func ParseWeights(b []byte) (*Node, int, error) {
	return parseWeights(b, binary.LittleEndian)
}

func parseWeights(b []byte, order binary.ByteOrder) (*Node, int, error) {
	r := &weightReader{b: b, order: order}
	root, err := r.node(0)
	if err != nil {
		return nil, 0, err
	}
	return root, r.pos, nil
}

// Weights parses the serialized network tree of the LSTM
// component and verifies it ends exactly where the spec string
// begins: tree + spec length + spec + 28-byte tail is the whole
// component, no trailing garbage.
func (f *File) Weights() (*Node, error) {
	net, err := f.Network()
	if err != nil {
		return nil, err
	}
	b := f.Bytes(LSTM)
	root, consumed, err := parseWeights(b, f.order())
	if err != nil {
		return nil, err
	}
	if consumed != net.WeightsBytes {
		return nil, fmt.Errorf("traineddata: weights tree consumed %d bytes, spec starts at %d: %d unaccounted",
			consumed, net.WeightsBytes, net.WeightsBytes-consumed)
	}
	return root, nil
}
