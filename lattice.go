package tompouce

import "image"

// LatticeStep is one timestep of a line's posterior lattice:
// the label candidates the network scored there, best first.
// Box is the timestep's slice of the line box in page pixels.
// Present only when Options.Lattice asked for it.
type LatticeStep struct {
	Box  image.Rectangle
	Arcs []LatticeArc
}

// LatticeArc is one label candidate: Text is the unichar
// ("" for Blank, " " for Space, the word-separator symbol),
// Probability its softmax posterior at that timestep.
// A path picking one arc per step, repeats collapsed and
// blanks dropped, is a reading; the arc-probability product
// is that alignment's probability — the rescoring surface
// Tesseract computes internally and never surfaces.
type LatticeArc struct {
	Text        string
	Probability float64
	Blank       bool
	Space       bool
}
