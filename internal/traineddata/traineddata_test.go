package traineddata_test

import (
	"crypto/sha256"
	"encoding/hex"
	"os"
	"strings"
	"testing"

	"github.com/LaPingvino/tompouce/internal/traineddata"
)

func eng(t *testing.T) []byte {
	t.Helper()
	data, err := os.ReadFile("../../testdata/eng.traineddata")
	if err != nil {
		t.Fatal(err)
	}
	return data
}

// Exact anatomy of the eng tessdata_fast fixture. These numbers
// are the mutation check: misread an offset by a byte and the
// sizes/hashes stop matching.
func TestEngAnatomy(t *testing.T) {
	data := eng(t)
	if len(data) != 4113088 {
		t.Fatalf("fixture size %d, want 4113088", len(data))
	}
	f, err := traineddata.Parse(data)
	if err != nil {
		t.Fatal(err)
	}
	if f.Entries() != 24 {
		t.Errorf("entries %d, want 24", f.Entries())
	}
	want := []struct {
		typ    traineddata.Type
		offset int64
		size   int64
		sha    string
	}{
		{traineddata.LSTM, 196, 401636, "78637462a335f887f7acc052f34fc5bf60c8015908352587e638a69ea4ca2756"},
		{traineddata.LSTMPuncDawg, 401832, 4322, "c3e90e22c6bfc25365e5f5cdf09397e9e3fd58e07903b6d1f76a4450893601bf"},
		{traineddata.LSTMSystemDawg, 406154, 3694794, "a5dabb1725487e85b364a49b095b5a9af5cc2720ef29c962189e4cf5294fc81c"},
		{traineddata.LSTMNumberDawg, 4100948, 4738, "7104fc60ebd9093f2ebfefd5bd27347a68fe9b6ce03be3135c8cbdabcdd99994"},
		{traineddata.LSTMUnicharset, 4105686, 6360, "3a18fb4e5d2df0ffa66092609a4b07434c23160c90c2b9a315e3992e389a95fa"},
		{traineddata.LSTMRecoder, 4112046, 1012, "a481e4cb27c2b832269a0578a1438c243a13228a70f9556162b7f06131d2e664"},
		{traineddata.Version, 4113058, 30, "cf95d9a22facbcde050f9bf57150823fbfe98addfd8aba4f7e52a699bc442f74"},
	}
	comps := f.Components()
	if len(comps) != len(want) {
		t.Fatalf("components %v, want %d", comps, len(want))
	}
	largest := comps[0]
	for i, w := range want {
		c := comps[i]
		if c.Type != w.typ || c.Offset != w.offset || c.Size != w.size {
			t.Errorf("component %d = %s offset %d size %d, want %s %d %d",
				i, c.Type, c.Offset, c.Size, w.typ, w.offset, w.size)
		}
		sum := sha256.Sum256(f.Bytes(w.typ))
		if hex.EncodeToString(sum[:]) != w.sha {
			t.Errorf("component %s sha256 %s, want %s", w.typ, hex.EncodeToString(sum[:]), w.sha)
		}
		if c.Size > largest.Size {
			largest = c
		}
	}
	// The system dawg, not the LSTM, is most of the file.
	if largest.Type != traineddata.LSTMSystemDawg {
		t.Errorf("largest component %s, want lstm-system-dawg", largest.Type)
	}
	if got := f.VersionString(); got != "4.00.00alpha:eng:synth20170629" {
		t.Errorf("version %q", got)
	}
}

func TestEngUnicharsetAndRecoder(t *testing.T) {
	f, err := traineddata.Parse(eng(t))
	if err != nil {
		t.Fatal(err)
	}
	ucs, err := f.Unicharset()
	if err != nil {
		t.Fatal(err)
	}
	if len(ucs) != 112 {
		t.Fatalf("unichars %d, want 112", len(ucs))
	}
	if ucs[0].Text != "NULL" || ucs[1].Text != "Joined" || ucs[2].Text != "|Broken|0|1" {
		t.Errorf("specials %q %q %q", ucs[0].Text, ucs[1].Text, ucs[2].Text)
	}
	charset := string(traineddata.Charset(ucs))
	for _, r := range "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789" {
		if !strings.ContainsRune(charset, r) {
			t.Errorf("charset missing %q", r)
		}
	}
	if strings.ContainsRune(charset, ' ') {
		t.Errorf("charset has a space; LSTM models encode spacing via Joined, not a space entry")
	}
	if len([]rune(charset)) != 109 {
		t.Errorf("charset runes %d, want 109 (112 entries minus 3 specials)", len([]rune(charset)))
	}
	// A spot-checked entry with its properties.
	var e *traineddata.Unichar
	for i := range ucs {
		if ucs[i].Text == "é" {
			e = &ucs[i]
		}
	}
	if e == nil || e.ID != 111 || e.Script != "Latin" {
		t.Errorf("é entry %+v", e)
	}

	codes, codeRange, err := f.Recoder()
	if err != nil {
		t.Fatal(err)
	}
	if len(codes) != 112 || codeRange != 111 {
		t.Fatalf("recoder %d codes, range %d; want 112, 111", len(codes), codeRange)
	}
	// NULL -> 0, Joined/Broken -> 110 (the null char), then
	// 1..109 in unichar order. Every code is length 1 for eng.
	if codes[0].Codes[0] != 0 || codes[1].Codes[0] != 110 || codes[2].Codes[0] != 110 {
		t.Errorf("special codes %v %v %v", codes[0].Codes, codes[1].Codes, codes[2].Codes)
	}
	for i, c := range codes {
		if len(c.Codes) != 1 {
			t.Fatalf("entry %d code length %d, want 1", i, len(c.Codes))
		}
		if i >= 3 && c.Codes[0] != int32(i-2) {
			t.Errorf("entry %d code %d, want %d", i, c.Codes[0], i-2)
		}
	}
}

func TestEngNetwork(t *testing.T) {
	f, err := traineddata.Parse(eng(t))
	if err != nil {
		t.Fatal(err)
	}
	n, err := f.Network()
	if err != nil {
		t.Fatal(err)
	}
	wantSpec := "[1,36,0,1Ct3,3,16Mp3,3Lfys48Lfx96Lrx96Lfx192O1c1]"
	if n.Spec != wantSpec {
		t.Errorf("spec %q, want %q", n.Spec, wantSpec)
	}
	if n.Batch != 1 || n.InputHeight != 36 || n.InputWidth != 0 || n.InputDepth != 1 {
		t.Errorf("input batch %d h %d w %d d %d", n.Batch, n.InputHeight, n.InputWidth, n.InputDepth)
	}
	wantLayers := []struct{ raw, kind string }{
		{"Ct3,3,16", "conv"},
		{"Mp3,3", "maxpool"},
		{"Lfys48", "lstm"},
		{"Lfx96", "lstm"},
		{"Lrx96", "lstm"},
		{"Lfx192", "lstm"},
		{"O1c1", "output"},
	}
	if len(n.Layers) != len(wantLayers) {
		t.Fatalf("layers %+v", n.Layers)
	}
	for i, w := range wantLayers {
		if n.Layers[i].Raw != w.raw || n.Layers[i].Kind != w.kind {
			t.Errorf("layer %d = %q %q, want %q %q", i, n.Layers[i].Raw, n.Layers[i].Kind, w.raw, w.kind)
		}
	}
	if got := n.Layers[0].Params; len(got) != 3 || got[0] != 3 || got[1] != 3 || got[2] != 16 {
		t.Errorf("conv params %v", got)
	}
	if n.SpecOutputClasses != 1 {
		t.Errorf("spec output classes %d, want the ignored 1", n.SpecOutputClasses)
	}
	if n.TrainingFlags != 65 || !n.IntMode || !n.Recoding {
		t.Errorf("flags %d int %v recoding %v", n.TrainingFlags, n.IntMode, n.Recoding)
	}
	if n.NullChar != 110 {
		t.Errorf("null char %d, want 110", n.NullChar)
	}
	if n.TrainingIteration != 6352400 || n.SampleIteration != 6352704 {
		t.Errorf("iterations %d/%d", n.TrainingIteration, n.SampleIteration)
	}
	// Relationship: 112 unichars -> 112 recoder entries -> code
	// range 111 -> 111 network outputs, blank = 110.
	s, err := f.Summarize()
	if err != nil {
		t.Fatal(err)
	}
	if s.Unichars != 112 || s.RecoderCodes != 112 || s.CodeRange != 111 || s.OutputClasses != 111 {
		t.Errorf("summary unichars %d codes %d range %d outputs %d",
			s.Unichars, s.RecoderCodes, s.CodeRange, s.OutputClasses)
	}
}

func TestParseSpecVariants(t *testing.T) {
	n, err := traineddata.ParseSpec("[1,0,0,3 Ct5,5,16 Mp3,3 Lfys64 (Lfx128 Lrx128) Lfx256 O1c105]")
	if err != nil {
		t.Fatal(err)
	}
	kinds := []string{}
	for _, l := range n.Layers {
		kinds = append(kinds, l.Kind)
	}
	want := "conv,maxpool,lstm,parallel,lstm,lstm,lstm,output"
	if strings.Join(kinds, ",") != want {
		t.Errorf("kinds %v, want %s", kinds, want)
	}
	if n.SpecOutputClasses != 105 || n.InputDepth != 3 {
		t.Errorf("spec classes %d depth %d", n.SpecOutputClasses, n.InputDepth)
	}
	for _, bad := range []string{"", "1,36,0,1", "[1,36]", "[x,36,0,1 O1c1]"} {
		if _, err := traineddata.ParseSpec(bad); err == nil {
			t.Errorf("ParseSpec(%q) accepted", bad)
		}
	}
}

func TestCorruptInputs(t *testing.T) {
	data := eng(t)
	mutate := func(fn func([]byte)) []byte {
		b := append([]byte(nil), data...)
		fn(b)
		return b
	}
	cases := map[string][]byte{
		"empty":           {},
		"two bytes":       {1, 0},
		"count only":      data[:4],
		"truncated table": data[:100],
		"truncated file":  data[:100000],
		"zero count":      mutate(func(b []byte) { b[0] = 0 }),
		"huge count":      mutate(func(b []byte) { b[0], b[1] = 0xff, 0x7f }),
		"offset into hdr": mutate(func(b []byte) { b[4+8*17] = 10 }),
		"offset past EOF": mutate(func(b []byte) { b[4+8*17+3] = 0xff }),
		"duplicate offset": mutate(func(b []byte) { // punc-dawg onto lstm's offset
			copy(b[4+8*18:4+8*19], b[4+8*17:4+8*18])
		}),
		"garbage": []byte("not a traineddata file at all, honestly"),
	}
	for name, b := range cases {
		if _, err := traineddata.Parse(b); err == nil {
			t.Errorf("%s: Parse accepted corrupt input", name)
		}
	}
	// Corrupt component contents: container parses, content
	// parsers must error, not panic.
	f, err := traineddata.Parse(mutate(func(b []byte) {
		copy(b[4105686:], []byte("999\nonly one line\n"))
	}))
	if err != nil {
		t.Fatal(err)
	}
	if _, err := f.Unicharset(); err == nil {
		t.Errorf("unicharset count mismatch accepted")
	}
	f, err = traineddata.Parse(mutate(func(b []byte) {
		b[4112046] = 0xff // recoder count explodes
		b[4112047] = 0xff
	}))
	if err != nil {
		t.Fatal(err)
	}
	if _, _, err := f.Recoder(); err == nil {
		t.Errorf("recoder count explosion accepted")
	}
	f, err = traineddata.Parse(mutate(func(b []byte) {
		b[196+401636-29] = 'x' // spec closing bracket
	}))
	if err != nil {
		t.Fatal(err)
	}
	if _, err := f.Network(); err == nil {
		t.Errorf("broken spec tail accepted")
	}
	// Random single-byte mutations across the header: never panic.
	for i := 0; i < 196; i += 7 {
		b := mutate(func(b []byte) { b[i] ^= 0xff })
		if f, err := traineddata.Parse(b); err == nil {
			_, _ = f.Summarize() // error is fine, panic is not
		}
	}
}
