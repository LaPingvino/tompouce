// Package traineddata parses Tesseract .traineddata model files:
// the container, the LSTM unicharset, the recoder, the
// recognizer header (network spec and training fields), and the
// serialized network weights tree (weights.go). It does not run
// the network; inference is a later slice.
//
// Format sources (read 2026-12-28, no code copied): Tesseract
// src/ccutil/tessdatamanager.h/.cpp (container: int32 entry
// count, then that many int64 offsets, -1 absent; TessdataType
// enum order; endianness flip when the count is implausible),
// src/lstm/lstmrecognizer.cpp (Serialize order: network, then
// network spec string, training flags/iterations, null char,
// adam beta, learning rate, momentum; charsets live in their own
// components when present), src/ccutil/unicharcompress.h
// (recoder: count, then per entry int8 self-normalized, int32
// length, length int32 codes), and the VGSL spec documentation
// (network spec syntax; the output class count in the spec is
// ignored upstream, the real count comes from the recoder /
// unicharset).
package traineddata

import (
	"encoding/binary"
	"fmt"
	"math"
	"strconv"
	"strings"
	"unicode/utf8"
)

// Type is a traineddata component type, in TessdataType enum
// order. The order is the format: offset table index i holds
// component Type(i).
type Type int

const (
	LangConfig Type = iota
	Unicharset
	Ambigs
	Inttemp
	Pffmtable
	Normproto
	PuncDawg
	SystemDawg
	NumberDawg
	FreqDawg
	FixedLengthDawgs
	CubeUnicharset
	CubeSystemDawg
	ShapeTable
	BigramDawg
	UnambigDawg
	ParamsModel
	LSTM
	LSTMPuncDawg
	LSTMSystemDawg
	LSTMNumberDawg
	LSTMUnicharset
	LSTMRecoder
	Version
	NumTypes
)

// names and suffixes per type, from tessdatamanager's
// kTessdataFileSuffixes.
var typeInfo = []struct{ name, suffix string }{
	{"lang-config", "config"},
	{"unicharset", "unicharset"},
	{"ambigs", "unicharambigs"},
	{"inttemp", "inttemp"},
	{"pffmtable", "pffmtable"},
	{"normproto", "normproto"},
	{"punc-dawg", "punc-dawg"},
	{"system-dawg", "word-dawg"},
	{"number-dawg", "number-dawg"},
	{"freq-dawg", "freq-dawg"},
	{"fixed-length-dawgs", "fixed-length-dawgs"},
	{"cube-unicharset", "cube-unicharset"},
	{"cube-system-dawg", "cube-word-dawg"},
	{"shape-table", "shapetable"},
	{"bigram-dawg", "bigram-dawg"},
	{"unambig-dawg", "unambig-dawg"},
	{"params-model", "params-model"},
	{"lstm", "lstm"},
	{"lstm-punc-dawg", "lstm-punc-dawg"},
	{"lstm-system-dawg", "lstm-word-dawg"},
	{"lstm-number-dawg", "lstm-number-dawg"},
	{"lstm-unicharset", "lstm-unicharset"},
	{"lstm-recoder", "lstm-recoder"},
	{"version", "version"},
}

func (t Type) String() string {
	if t < 0 || int(t) >= len(typeInfo) {
		return fmt.Sprintf("type-%d", int(t))
	}
	return typeInfo[t].name
}

// Suffix is the component's file suffix in combine_tessdata terms.
func (t Type) Suffix() string {
	if t < 0 || int(t) >= len(typeInfo) {
		return ""
	}
	return typeInfo[t].suffix
}

// Component is one present component's place in the file.
type Component struct {
	Type   Type
	Offset int64
	Size   int64
}

func (c Component) Name() string { return c.Type.String() }

// File is a parsed traineddata container. It borrows the input
// bytes; component access slices them, nothing is copied.
type File struct {
	data       []byte
	entries    int
	components []Component
	byType     map[Type]Component
	byteOrder  binary.ByteOrder
}

// order is the container byte order detected by Parse; nil
// (zero File) means little-endian.
func (f *File) order() binary.ByteOrder {
	if f.byteOrder == nil {
		return binary.LittleEndian
	}
	return f.byteOrder
}

// Parse reads the container header and offset table and validates
// every offset. Component contents are parsed by the methods
// below, on demand.
func Parse(data []byte) (*File, error) {
	if len(data) < 4 {
		return nil, fmt.Errorf("traineddata: %d bytes, too small for a header", len(data))
	}
	// Endianness: upstream flips when the count is implausible
	// (> kMaxNumTessdataEntries = 1000). Mirror that.
	order := binary.ByteOrder(binary.LittleEndian)
	entries := int(int32(order.Uint32(data)))
	if entries <= 0 || entries > 1000 {
		order = binary.BigEndian
		entries = int(int32(order.Uint32(data)))
		if entries <= 0 || entries > 1000 {
			return nil, fmt.Errorf("traineddata: implausible entry count in header % x", data[:4])
		}
	}
	header := 4 + 8*entries
	if len(data) < header {
		return nil, fmt.Errorf("traineddata: %d bytes, offset table for %d entries needs %d", len(data), entries, header)
	}
	type present struct {
		typ    Type
		offset int64
	}
	var found []present
	for i := 0; i < entries; i++ {
		off := int64(order.Uint64(data[4+8*i:]))
		if off == -1 {
			continue
		}
		if off < int64(header) || off >= int64(len(data)) {
			return nil, fmt.Errorf("traineddata: component %d (%s) offset %d outside file of %d bytes (header %d)",
				i, Type(i), off, len(data), header)
		}
		found = append(found, present{Type(i), off})
	}
	if len(found) == 0 {
		return nil, fmt.Errorf("traineddata: no components present")
	}
	f := &File{data: data, entries: entries, byType: map[Type]Component{}, byteOrder: order}
	for j, p := range found {
		end := int64(len(data))
		if j+1 < len(found) {
			end = found[j+1].offset
		}
		if end <= p.offset {
			return nil, fmt.Errorf("traineddata: component %s offset %d not before next offset %d (offsets must increase)",
				p.typ, p.offset, end)
		}
		c := Component{Type: p.typ, Offset: p.offset, Size: end - p.offset}
		f.components = append(f.components, c)
		f.byType[p.typ] = c
	}
	return f, nil
}

// Entries is the offset table size the file declares (24 for
// current models; older files declare fewer).
func (f *File) Entries() int { return f.entries }

// Components lists present components in enum order.
func (f *File) Components() []Component {
	out := make([]Component, len(f.components))
	copy(out, f.components)
	return out
}

// Has reports whether a component is present.
func (f *File) Has(t Type) bool { _, ok := f.byType[t]; return ok }

// Bytes returns a component's bytes, or nil if absent.
func (f *File) Bytes(t Type) []byte {
	c, ok := f.byType[t]
	if !ok {
		return nil
	}
	return f.data[c.Offset : c.Offset+c.Size]
}

// VersionString is the version component as text, "" if absent.
func (f *File) VersionString() string {
	b := f.Bytes(Version)
	if b == nil {
		return ""
	}
	return strings.TrimSpace(string(b))
}

// Unichar is one unicharset entry, in index order. Text is the
// unichar string ("a", "é", "NULL", "Joined", "|Broken|0|1");
// the rest are the properties the file records, kept raw where
// this slice does not interpret them.
type Unichar struct {
	ID         int
	Text       string
	Properties string // as written (hex bitfield upstream)
	Script     string
	OtherCase  int // id of the other-case twin, -1 unknown
	Direction  int // bidi direction class as written, -1 unknown
	Mirror     int // mirror twin id, -1 unknown
	Normed     string
	Raw        string
}

// Unicharset parses the LSTM unicharset component (falling back
// to the legacy unicharset component). Format: first line the
// entry count, then one entry per line: unichar, properties,
// [grapheme ranges,] script, other-case id, direction, mirror
// id, normed form, tab, comment. The NULL line is short; parsing
// is tolerant of missing trailing fields but not of a count that
// disagrees with the lines present.
func (f *File) Unicharset() ([]Unichar, error) {
	b := f.Bytes(LSTMUnicharset)
	if b == nil {
		b = f.Bytes(Unicharset)
	}
	if b == nil {
		return nil, fmt.Errorf("traineddata: no unicharset component")
	}
	lines := strings.Split(strings.TrimRight(string(b), "\n"), "\n")
	if len(lines) == 0 {
		return nil, fmt.Errorf("traineddata: empty unicharset")
	}
	count, err := strconv.Atoi(strings.TrimSpace(lines[0]))
	if err != nil || count < 0 {
		return nil, fmt.Errorf("traineddata: unicharset count line %q", lines[0])
	}
	body := lines[1:]
	if len(body) != count {
		return nil, fmt.Errorf("traineddata: unicharset declares %d entries, %d lines present", count, len(body))
	}
	out := make([]Unichar, 0, count)
	for i, line := range body {
		u := Unichar{ID: i, Raw: line, OtherCase: -1, Direction: -1, Mirror: -1}
		fields := strings.Fields(line)
		if len(fields) == 0 {
			return nil, fmt.Errorf("traineddata: unicharset entry %d is empty", i)
		}
		u.Text = fields[0]
		if len(fields) > 1 {
			u.Properties = fields[1]
		}
		// Script is the first field that is a known script name
		// shape: alphabetic, after the properties/ranges. The
		// numeric tail follows it.
		for j := 2; j < len(fields); j++ {
			if isScriptName(fields[j]) {
				u.Script = fields[j]
				tail := fields[j+1:]
				nums := []int{}
				for _, s := range tail {
					n, err := strconv.Atoi(s)
					if err != nil {
						break
					}
					nums = append(nums, n)
				}
				if len(nums) > 0 {
					u.OtherCase = nums[0]
				}
				if len(nums) > 1 {
					u.Direction = nums[1]
				}
				if len(nums) > 2 {
					u.Mirror = nums[2]
				}
				if len(tail) > len(nums) {
					u.Normed = tail[len(nums)]
				}
				break
			}
		}
		out = append(out, u)
	}
	return out, nil
}

func isScriptName(s string) bool {
	if s == "" {
		return false
	}
	for _, r := range s {
		if (r < 'a' || r > 'z') && (r < 'A' || r > 'Z') && r != '_' {
			return false
		}
	}
	return true
}

// Charset is the model's producible runes in unicharset order:
// single-rune entries only. The special entries (NULL, Joined,
// |Broken|..) are not runes; notably there is no space entry in
// LSTM models — Joined (id 1) is the joiner/space role, and word
// spacing is reconstructed at decode time.
func Charset(unichars []Unichar) []rune {
	var out []rune
	for _, u := range unichars {
		if utf8.RuneCountInString(u.Text) == 1 {
			r, _ := utf8.DecodeRuneInString(u.Text)
			out = append(out, r)
		}
	}
	return out
}

// Recoded is one recoder entry: the code sequence a unichar id
// encodes to. Length 1 for English; longer for large charsets,
// where the network outputs code elements, not characters.
type Recoded struct {
	SelfNormalized bool
	Codes          []int32
}

// Recoder parses the lstm-recoder component. It returns the
// entries (one per unichar id, in order) and the code range:
// max code + 1, which is the network's real output class count.
func (f *File) Recoder() ([]Recoded, int, error) {
	b := f.Bytes(LSTMRecoder)
	if b == nil {
		return nil, 0, fmt.Errorf("traineddata: no lstm-recoder component")
	}
	if len(b) < 4 {
		return nil, 0, fmt.Errorf("traineddata: recoder %d bytes, too small", len(b))
	}
	count := int(int32(binary.LittleEndian.Uint32(b)))
	if count < 0 || count > 1<<20 {
		return nil, 0, fmt.Errorf("traineddata: recoder count %d implausible", count)
	}
	rest := b[4:]
	out := make([]Recoded, 0, count)
	codeRange := 0
	for i := 0; i < count; i++ {
		if len(rest) < 5 {
			return nil, 0, fmt.Errorf("traineddata: recoder entry %d truncated", i)
		}
		selfNorm := rest[0] != 0
		length := int(int32(binary.LittleEndian.Uint32(rest[1:])))
		rest = rest[5:]
		if length < 0 || length > 9 {
			return nil, 0, fmt.Errorf("traineddata: recoder entry %d code length %d", i, length)
		}
		if len(rest) < 4*length {
			return nil, 0, fmt.Errorf("traineddata: recoder entry %d codes truncated", i)
		}
		codes := make([]int32, length)
		for j := range codes {
			codes[j] = int32(binary.LittleEndian.Uint32(rest[4*j:]))
			if codes[j] < 0 || codes[j] >= 65535 {
				return nil, 0, fmt.Errorf("traineddata: recoder entry %d code %d out of sane range", i, codes[j])
			}
			if int(codes[j])+1 > codeRange {
				codeRange = int(codes[j]) + 1
			}
		}
		rest = rest[4*length:]
		out = append(out, Recoded{SelfNormalized: selfNorm, Codes: codes})
	}
	if len(rest) != 0 {
		return nil, 0, fmt.Errorf("traineddata: recoder has %d trailing bytes", len(rest))
	}
	return out, codeRange, nil
}

// Layer is one parsed VGSL network-spec element.
type Layer struct {
	Raw    string // as written, e.g. "Ct3,3,16", "Lfys48", "O1c1"
	Kind   string // conv, maxpool, lstm, fully-connected, output, series, parallel, rescale, other
	Params []int  // numeric parameters in order
	Detail string // nonlinearity/direction letters, e.g. "t", "fys", "1c"
}

// Network is the parsed VGSL spec plus the recognizer header
// fields serialized after it in the lstm component.
type Network struct {
	Spec              string
	Batch             int
	InputHeight       int // 0 = variable
	InputWidth        int // 0 = variable
	InputDepth        int
	Layers            []Layer
	SpecOutputClasses int // the O..n number; ignored upstream
	TrainingFlags     int32
	IntMode           bool // flags & 1: int8 quantized weights
	Recoding          bool // flags & 64: unicharset compression
	TrainingIteration int32
	SampleIteration   int32
	NullChar          int32 // recoder code of the CTC blank
	AdamBeta          float32
	LearningRate      float32
	Momentum          float32
	WeightsBytes      int // serialized network tree before the spec length+string (see Weights)
}

// Network parses the lstm component's recognizer header. The
// serialized network weights come first (opaque here), then the
// spec string (int32 length + bytes) and seven fixed fields
// (28 bytes) at the very end. The spec is located by validating
// candidates against that tail, not by scanning for brackets
// alone: a candidate must end exactly where the fixed fields
// begin and carry its own correct length prefix.
func (f *File) Network() (*Network, error) {
	b := f.Bytes(LSTM)
	if b == nil {
		return nil, fmt.Errorf("traineddata: no lstm component")
	}
	const tail = 28 // flags, train iter, sample iter, null, adam, lr, momentum
	if len(b) < tail+8 {
		return nil, fmt.Errorf("traineddata: lstm component %d bytes, too small", len(b))
	}
	specEnd := len(b) - tail
	if b[specEnd-1] != ']' {
		return nil, fmt.Errorf("traineddata: lstm spec does not end before the header tail")
	}
	specStart := -1
	// Spec strings are short; search the last 4KiB for a '['
	// whose length prefix matches the distance to specEnd.
	lo := specEnd - 4096
	if lo < 4 {
		lo = 4
	}
	for i := specEnd - 2; i >= lo; i-- {
		if b[i] != '[' {
			continue
		}
		if int(int32(binary.LittleEndian.Uint32(b[i-4:]))) == specEnd-i {
			specStart = i
			break
		}
	}
	if specStart < 0 {
		return nil, fmt.Errorf("traineddata: lstm network spec not found before header tail")
	}
	spec := string(b[specStart:specEnd])
	n, err := ParseSpec(spec)
	if err != nil {
		return nil, err
	}
	t := b[specEnd:]
	le := binary.LittleEndian
	n.TrainingFlags = int32(le.Uint32(t[0:]))
	n.IntMode = n.TrainingFlags&1 != 0
	n.Recoding = n.TrainingFlags&64 != 0
	n.TrainingIteration = int32(le.Uint32(t[4:]))
	n.SampleIteration = int32(le.Uint32(t[8:]))
	n.NullChar = int32(le.Uint32(t[12:]))
	n.AdamBeta = math.Float32frombits(le.Uint32(t[16:]))
	n.LearningRate = math.Float32frombits(le.Uint32(t[20:]))
	n.Momentum = math.Float32frombits(le.Uint32(t[24:]))
	n.WeightsBytes = specStart - 4
	return n, nil
}

// ParseSpec parses a VGSL network spec string:
// [batch,height,width,depth layers... O<dim><kind><classes>]
// Layers may nest in [] series and () parallel groups; nesting
// is recorded as series/parallel marker layers with the inner
// layers flattened after them, in order.
func ParseSpec(spec string) (*Network, error) {
	s := strings.TrimSpace(spec)
	if !strings.HasPrefix(s, "[") || !strings.HasSuffix(s, "]") {
		return nil, fmt.Errorf("traineddata: network spec %q not bracketed", spec)
	}
	n := &Network{Spec: spec}
	inner := strings.TrimSpace(s[1 : len(s)-1])
	// Input: four comma numbers, possibly attached to the first
	// layer ("1,36,0,1Ct3,3,16").
	rest := inner
	nums := []int{}
	for len(nums) < 4 {
		i := 0
		for i < len(rest) && rest[i] >= '0' && rest[i] <= '9' {
			i++
		}
		if i == 0 {
			return nil, fmt.Errorf("traineddata: network spec input malformed at %q", rest)
		}
		v, _ := strconv.Atoi(rest[:i])
		nums = append(nums, v)
		rest = rest[i:]
		if len(nums) < 4 {
			if !strings.HasPrefix(rest, ",") {
				return nil, fmt.Errorf("traineddata: network spec input malformed at %q", rest)
			}
			rest = rest[1:]
		}
	}
	n.Batch, n.InputHeight, n.InputWidth, n.InputDepth = nums[0], nums[1], nums[2], nums[3]
	layers, err := parseLayers(rest)
	if err != nil {
		return nil, err
	}
	n.Layers = layers
	for _, l := range layers {
		if l.Kind == "output" && len(l.Params) > 0 {
			n.SpecOutputClasses = l.Params[len(l.Params)-1]
		}
	}
	return n, nil
}

func parseLayers(s string) ([]Layer, error) {
	var out []Layer
	i := 0
	for i < len(s) {
		c := s[i]
		if c == ' ' || c == '\t' || c == '\n' {
			i++
			continue
		}
		if c == '[' || c == '(' {
			kind := "series"
			close := byte(']')
			if c == '(' {
				kind = "parallel"
				close = ')'
			}
			depth := 0
			j := i
			for j < len(s) {
				if s[j] == c {
					depth++
				}
				if s[j] == close {
					depth--
					if depth == 0 {
						break
					}
				}
				j++
			}
			if j >= len(s) {
				return nil, fmt.Errorf("traineddata: network spec unclosed %q", string(c))
			}
			inner, err := parseLayers(s[i+1 : j])
			if err != nil {
				return nil, err
			}
			out = append(out, Layer{Raw: s[i : j+1], Kind: kind})
			out = append(out, inner...)
			i = j + 1
			continue
		}
		// One layer token: letters/digits/commas until space or
		// a bracket. A new layer starts at a capital letter
		// following a digit/comma run; VGSL tokens are like
		// Ct3,3,16 Mp3,3 Lfys48 O1c1, often space-separated but
		// not always (eng has none).
		j := i + 1
		for j < len(s) {
			d := s[j]
			if d == ' ' || d == '\t' || d == '\n' || d == '[' || d == '(' || d == ']' || d == ')' {
				break
			}
			if d >= 'A' && d <= 'Z' && j > i+1 {
				break // next layer begins
			}
			j++
		}
		tok := s[i:j]
		out = append(out, parseLayer(tok))
		i = j
	}
	return out, nil
}

func parseLayer(tok string) Layer {
	l := Layer{Raw: tok, Kind: "other"}
	// Params: every integer in the token, in order.
	for i := 0; i < len(tok); {
		if tok[i] >= '0' && tok[i] <= '9' {
			j := i
			for j < len(tok) && tok[j] >= '0' && tok[j] <= '9' {
				j++
			}
			v, _ := strconv.Atoi(tok[i:j])
			l.Params = append(l.Params, v)
			i = j
		} else {
			i++
		}
	}
	letters := strings.Map(func(r rune) rune {
		if (r >= 'a' && r <= 'z') || (r >= 'A' && r <= 'Z') {
			return r
		}
		return -1
	}, tok)
	switch {
	case strings.HasPrefix(tok, "Mp"):
		l.Kind, l.Detail = "maxpool", "p"
	case strings.HasPrefix(tok, "C"):
		l.Kind, l.Detail = "conv", strings.TrimPrefix(letters, "C")
	case strings.HasPrefix(tok, "L"):
		l.Kind, l.Detail = "lstm", strings.TrimPrefix(letters, "L")
	case strings.HasPrefix(tok, "F"):
		l.Kind, l.Detail = "fully-connected", strings.TrimPrefix(letters, "F")
	case strings.HasPrefix(tok, "O"):
		l.Kind = "output"
		// Detail like "1c": dimension digit + kind letter.
		if len(tok) >= 3 {
			l.Detail = tok[1:3]
		}
	case strings.HasPrefix(tok, "S"):
		l.Kind, l.Detail = "rescale", strings.TrimPrefix(letters, "S")
	default:
		l.Detail = letters
	}
	return l
}

// Summary is the whole model at a glance.
type Summary struct {
	Version       string
	Entries       int
	Components    []Component
	Unichars      int    // unicharset entries, specials included
	Charset       []rune // producible runes, unicharset order
	RecoderCodes  int    // recoder entries (one per unichar id)
	CodeRange     int    // max recoder code + 1
	OutputClasses int    // network outputs: CodeRange when recoding
	Network       *Network
}

// Summarize parses everything this package knows how to parse.
// A missing optional piece leaves its fields zero; a present
// but corrupt piece is an error.
func (f *File) Summarize() (*Summary, error) {
	s := &Summary{
		Version:    f.VersionString(),
		Entries:    f.entries,
		Components: f.Components(),
	}
	if f.Has(LSTMUnicharset) || f.Has(Unicharset) {
		ucs, err := f.Unicharset()
		if err != nil {
			return nil, err
		}
		s.Unichars = len(ucs)
		s.Charset = Charset(ucs)
	}
	if f.Has(LSTMRecoder) {
		codes, codeRange, err := f.Recoder()
		if err != nil {
			return nil, err
		}
		s.RecoderCodes = len(codes)
		s.CodeRange = codeRange
		s.OutputClasses = codeRange
	} else if s.Unichars > 0 {
		s.OutputClasses = s.Unichars
	}
	if f.Has(LSTM) {
		n, err := f.Network()
		if err != nil {
			return nil, err
		}
		s.Network = n
	}
	return s, nil
}
