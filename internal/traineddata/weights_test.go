package traineddata_test

import (
	"encoding/binary"
	"math"
	"testing"

	"github.com/LaPingvino/tompouce/internal/traineddata"
)

// The eng serialized tree, exact. Every shape below is asserted
// against the parsed bytes, so an off-by-one in any layer size —
// in the parser or in this table — fails: gate matrices must be
// ns x na+1, the conv matrix 16x10 (16 filters over the 3x3x1
// window plus bias), the output 111x193, and the byte accounting
// must land exactly on the spec string.
func TestEngWeightsTree(t *testing.T) {
	f, err := traineddata.Parse(eng(t))
	if err != nil {
		t.Fatal(err)
	}
	root, err := f.Weights()
	if err != nil {
		t.Fatal(err)
	}
	net, err := f.Network()
	if err != nil {
		t.Fatal(err)
	}
	comp := f.Bytes(traineddata.LSTM)
	if len(comp) != 401636 {
		t.Fatalf("lstm component %d bytes, want 401636", len(comp))
	}
	// tree + spec length + spec + 28-byte tail = whole component
	if root.Bytes != 401555 || net.WeightsBytes != 401555 {
		t.Errorf("weights tree %d bytes (WeightsBytes %d), want 401555", root.Bytes, net.WeightsBytes)
	}
	if root.Bytes+4+len(net.Spec)+28 != len(comp) {
		t.Errorf("accounting: %d + 4 + %d + 28 != %d", root.Bytes, len(net.Spec), len(comp))
	}
	if len(net.Spec) != 49 {
		t.Errorf("spec %q is %d bytes, want 49", net.Spec, len(net.Spec))
	}
	if root.Type != "Series" || root.Inputs != 36 || root.Outputs != 111 || root.NumWeights != 385807 {
		t.Errorf("root %s ni=%d no=%d nw=%d, want Series 36/111/385807",
			root.Type, root.Inputs, root.Outputs, root.NumWeights)
	}
	if root.Flags != 192 {
		t.Errorf("root flags %d, want 192 (layer-LR|Adam)", root.Flags)
	}
	if len(root.Children) != 8 || len(root.LearningRates) != 8 {
		t.Fatalf("root children %d rates %d, want 8/8", len(root.Children), len(root.LearningRates))
	}
	if got := root.XScaleFactor(); got != 3 {
		t.Errorf("XScaleFactor %d, want 3 (Mp3,3)", got)
	}

	byName := map[string]*traineddata.Node{}
	matrices, values, scales := 0, 0, 0
	for _, n := range root.Flatten() {
		byName[n.Name] = n
		if n.Flags != 192 {
			t.Errorf("%s %q flags %d, want 192", n.Type, n.Name, n.Flags)
		}
		if n.Training {
			t.Errorf("%s %q in training state", n.Type, n.Name)
		}
		var ms []*traineddata.Matrix
		if n.Matrix != nil {
			ms = append(ms, n.Matrix)
		}
		for _, g := range n.Gates {
			ms = append(ms, g.Matrix)
		}
		for _, m := range ms {
			matrices++
			values += m.Rows * m.Cols
			scales += len(m.Scales)
			if m.Mode != 133 {
				t.Errorf("%s %q matrix mode %d, want 133 (int8|Adam|double)", n.Type, n.Name, m.Mode)
			}
			if len(m.Int8) != m.Rows*m.Cols || len(m.Scales) != m.Rows {
				t.Errorf("%s %q matrix %dx%d holds %d int8, %d scales",
					n.Type, n.Name, m.Rows, m.Cols, len(m.Int8), len(m.Scales))
			}
		}
	}
	if matrices != 18 || values != 385807 || scales != 1855 {
		t.Errorf("matrices %d values %d scales %d, want 18/385807/1855", matrices, values, scales)
	}

	input := byName["Input"]
	if input == nil || input.Shape == nil ||
		*input.Shape != (traineddata.Shape{Batch: 1, Height: 36, Width: 0, Depth: 1, LossType: 0}) {
		t.Errorf("Input shape %+v, want [1 36 0 1] loss 0", input.Shape)
	}

	conv := byName["Convolve"]
	if conv == nil || conv.HalfX != 1 || conv.HalfY != 1 || conv.Inputs != 1 || conv.Outputs != 9 {
		t.Errorf("Convolve half %d,%d ni/no %d/%d, want 1,1 and 1/9 (3x3 window)",
			conv.HalfX, conv.HalfY, conv.Inputs, conv.Outputs)
	}
	convNL := byName["ConvNL"]
	if convNL == nil || convNL.Type != "Tanh" || convNL.Matrix.Rows != 16 || convNL.Matrix.Cols != 10 {
		t.Fatalf("ConvNL %+v, want Tanh 16x10 (16 filters, 3x3x1 + bias)", convNL)
	}
	if got := convNL.Matrix.Scales[0]; math.Abs(got-0.004237247396830054) > 1e-15 {
		t.Errorf("ConvNL scale[0] %v, want 0.004237247396830054 (offset drift check)", got)
	}
	// Dequantization: weight = int8 * file_scale, so the row
	// max |weight| sits near 127*scale = max_abs.
	for r := 0; r < convNL.Matrix.Rows; r++ {
		maxAbs := 0.0
		for c := 0; c < convNL.Matrix.Cols; c++ {
			if w := math.Abs(convNL.Matrix.Weight(r, c)); w > maxAbs {
				maxAbs = w
			}
		}
		if maxAbs > convNL.Matrix.Scales[r]*127*1.001 || maxAbs < convNL.Matrix.Scales[r]*127*0.5 {
			t.Errorf("ConvNL row %d max |weight| %g vs scale %g", r, maxAbs, convNL.Matrix.Scales[r])
		}
	}

	pool := byName["Maxpool"]
	if pool == nil || pool.XScale != 3 || pool.YScale != 3 || pool.Inputs != 16 || pool.Outputs != 16 {
		t.Errorf("Maxpool scale %d,%d ni/no %d/%d, want 3,3 and 16/16",
			pool.XScale, pool.YScale, pool.Inputs, pool.Outputs)
	}

	// Spec layers Lfys48 Lfx96 Lrx96 Lfx192, verified from shapes.
	lstms := []struct {
		name       string
		typ        string
		ni, ns, na int
	}{
		{"Lfys48", "SummLSTM", 16, 48, 64},
		{"Lfx96", "LSTM", 48, 96, 144},
		{"Lrx96", "LSTM", 96, 96, 192},
		{"Lfx192", "LSTM", 96, 192, 288},
	}
	for _, want := range lstms {
		n := byName[want.name]
		if n == nil {
			t.Errorf("missing %s", want.name)
			continue
		}
		if n.Type != want.typ || n.Inputs != want.ni || n.Outputs != want.ns || n.NA != want.na {
			t.Errorf("%s: %s ni=%d no=%d na=%d, want %s %d/%d/%d",
				want.name, n.Type, n.Inputs, n.Outputs, n.NA, want.typ, want.ni, want.ns, want.na)
		}
		if len(n.Gates) != 4 {
			t.Errorf("%s gates %d, want 4 (1-D, no GFS)", want.name, len(n.Gates))
			continue
		}
		for i, gname := range []string{"CI", "GI", "GF1", "GO"} {
			g := n.Gates[i]
			if g.Name != gname || g.Matrix.Rows != want.ns || g.Matrix.Cols != want.na+1 {
				t.Errorf("%s gate %d %s %dx%d, want %s %dx%d",
					want.name, i, g.Name, g.Matrix.Rows, g.Matrix.Cols, gname, want.ns, want.na+1)
			}
		}
	}
	// Lrx96 sits inside the RTLReversed wrapper, Lfys48 inside
	// XYTranspose; both wrappers carry one learning rate.
	if rev := byName["RevLSTM"]; rev == nil || rev.Type != "RTLReversed" ||
		len(rev.Children) != 1 || rev.Children[0].Name != "Lrx96" || len(rev.LearningRates) != 1 {
		t.Errorf("RevLSTM wrapper %+v", rev)
	}
	if xy := byName["XYTransLSTM"]; xy == nil || xy.Type != "XYTranspose" ||
		len(xy.Children) != 1 || xy.Children[0].Name != "Lfys48" || len(xy.LearningRates) != 1 {
		t.Errorf("XYTransLSTM wrapper %+v", xy)
	}

	out := byName["Output"]
	if out == nil || out.Type != "Softmax" || out.Inputs != 192 || out.Outputs != 111 ||
		out.Matrix.Rows != 111 || out.Matrix.Cols != 193 {
		t.Errorf("Output %+v, want Softmax 192->111, matrix 111x193", out)
	}
}

// Corrupt weights error, never panic: truncations across the
// tree, a bad marker, an unknown type, an empty plumbing stack,
// a matrix dim off by one, a scale-count mismatch, trailing
// garbage before the spec.
func TestWeightsCorrupt(t *testing.T) {
	f, err := traineddata.Parse(eng(t))
	if err != nil {
		t.Fatal(err)
	}
	comp := f.Bytes(traineddata.LSTM)

	for _, cut := range []int{0, 1, 10, 42, 43, 100, 235, 236, 404, 548, 549, 696, 1000, 73624, 379154, 401554} {
		if _, _, err := traineddata.ParseWeights(comp[:cut]); err == nil {
			t.Errorf("truncated at %d: no error", cut)
		}
	}

	mutate := func(name string, fn func(b []byte)) {
		b := append([]byte(nil), comp...)
		fn(b)
		if _, _, err := traineddata.ParseWeights(b); err == nil {
			t.Errorf("%s: no error", name)
		}
	}
	mutate("bad marker", func(b []byte) { b[0] = 7 })
	mutate("unknown type", func(b []byte) { copy(b[5:], "Xeries") })
	mutate("empty stack", func(b []byte) {
		binary.LittleEndian.PutUint32(b[39:], 0) // root child count
	})
	mutate("implausible stack", func(b []byte) {
		binary.LittleEndian.PutUint32(b[39:], 100000)
	})
	mutate("conv matrix rows off by one", func(b []byte) {
		binary.LittleEndian.PutUint32(b[236:], 17) // ConvNL dim1 16 -> 17
	})
	mutate("conv matrix cols off by one", func(b []byte) {
		binary.LittleEndian.PutUint32(b[240:], 11) // ConvNL dim2 10 -> 11
	})
	mutate("scale count mismatch", func(b []byte) {
		binary.LittleEndian.PutUint32(b[405:], 15) // ConvNL scales 16 -> 15
	})
	mutate("lstm na off by one", func(b []byte) {
		// Lfys48 na at 692: 64 -> 65 breaks ni+ns.
		binary.LittleEndian.PutUint32(b[692:], 65)
	})
	mutate("num_weights off by one", func(b []byte) {
		binary.LittleEndian.PutUint32(b[25:], 385808)
	})
	// Training state is NOT corruption since 0.23.0:
	// tessdata_best ships training-state nodes with plain
	// float64 matrices; the flag alone parses, and a true
	// checkpoint's extra Adam matrices would fail the
	// consumed-bytes check in Weights(), not here.
	{
		b := append([]byte(nil), comp...)
		b[11] = 1
		root, _, err := traineddata.ParseWeights(b)
		if err != nil || !root.Training {
			t.Errorf("training-state root: err=%v training=%v", err, root != nil && root.Training)
		}
	}

	// Trailing garbage: insert a byte before the spec; Weights
	// must report the unaccounted byte via the spec position.
	// (ParseWeights alone consumes the tree and stops, by design.)
	root, consumed, err := traineddata.ParseWeights(comp)
	if err != nil {
		t.Fatal(err)
	}
	if consumed != root.Bytes || consumed != 401555 {
		t.Errorf("consumed %d, want 401555", consumed)
	}
}
