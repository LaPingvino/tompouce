package tompouce

import (
	"fmt"

	"github.com/LaPingvino/tompouce/internal/traineddata"
)

// ModelComponent is one component of a traineddata model file.
type ModelComponent struct {
	Name   string // "lstm", "lstm-unicharset", "version", ...
	Suffix string // combine_tessdata file suffix
	Offset int64
	Size   int64
}

// ModelLayer is one layer of the model's VGSL network spec.
type ModelLayer struct {
	Raw    string // as written, e.g. "Ct3,3,16", "Lfys48"
	Kind   string // conv, maxpool, lstm, output, ...
	Params []int
	Detail string // nonlinearity/direction letters
}

// ModelSummary is a traineddata model at a glance, from
// InspectModel. It is what tracing slices build on: the
// container, charset, recoder and network spec are read for
// real; the weights are not run yet.
type ModelSummary struct {
	Version    string // version component, e.g. "4.00.00alpha:eng:synth20170629"
	Components []ModelComponent
	Unichars   int    // unicharset entries, specials (NULL/Joined/Broken) included
	Charset    []rune // producible runes in unicharset order; no space (see below)
	// RecoderCodes is the recoder entry count (one per unichar
	// id); CodeRange is max code + 1. OutputClasses is the
	// network's real output width: CodeRange when recoding,
	// because the spec's own O..n number is ignored upstream.
	RecoderCodes  int
	CodeRange     int
	OutputClasses int
	NetworkSpec   string
	InputHeight   int // network input height in pixels, 0 variable
	InputWidth    int // 0 variable (the usual case: text lines)
	InputDepth    int
	Layers        []ModelLayer
	IntMode       bool  // int8-quantized weights (tessdata_fast)
	Recoding      bool  // unicharset compression via the recoder
	NullChar      int32 // recoder code of the CTC blank
}

// InspectModel parses a .traineddata model and summarizes it.
// English first: the eng tessdata_fast model is the fixture the
// trace is measured against. A corrupt model is an error here;
// Info() is the forgiving path.
func InspectModel(data []byte) (*ModelSummary, error) {
	f, err := traineddata.Parse(data)
	if err != nil {
		return nil, fmt.Errorf("tompouce: %w", err)
	}
	s, err := f.Summarize()
	if err != nil {
		return nil, fmt.Errorf("tompouce: %w", err)
	}
	out := &ModelSummary{
		Version:       s.Version,
		Unichars:      s.Unichars,
		Charset:       s.Charset,
		RecoderCodes:  s.RecoderCodes,
		CodeRange:     s.CodeRange,
		OutputClasses: s.OutputClasses,
	}
	for _, c := range s.Components {
		out.Components = append(out.Components, ModelComponent{
			Name: c.Name(), Suffix: c.Type.Suffix(), Offset: c.Offset, Size: c.Size,
		})
	}
	if s.Network != nil {
		out.NetworkSpec = s.Network.Spec
		out.InputHeight = s.Network.InputHeight
		out.InputWidth = s.Network.InputWidth
		out.InputDepth = s.Network.InputDepth
		out.IntMode = s.Network.IntMode
		out.Recoding = s.Network.Recoding
		out.NullChar = s.Network.NullChar
		for _, l := range s.Network.Layers {
			out.Layers = append(out.Layers, ModelLayer{
				Raw: l.Raw, Kind: l.Kind, Params: l.Params, Detail: l.Detail,
			})
		}
	}
	return out, nil
}
