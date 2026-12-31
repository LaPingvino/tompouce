package tompouce

import (
	"image"
	"math"
)

// Low-DPI upscale. Feature extraction scales every line crop
// to the model's input height anyway, but from a tiny crop
// (low-DPI scan: line bands of ~7px) that scale is a harsh
// resample of aliased strokes. Bilinear-upscaling the crop
// first gives the extractor a smoother source: measured
// 2026-12-31 on the fixture page downscaled area-average
// (850x1100 is ~100dpi; 0.5x is ~50dpi) — see README 0.22.0
// for the numbers. Only small crops upscale, so ordinary
// pages read byte-identically; boxes map back through the
// factor, so coordinates stay in original page pixels.
// Options.NoLowDPIUpscale opts out.

// upscaleFactor is the bilinear factor for a line crop of
// height h: 1 at ordinary sizes, 2 under 20px (24px measured worse: skew2 F1 0.933 -> 0.914).
func upscaleFactor(h int) int {
	if h > 0 && h < 20 {
		return 2
	}
	return 1
}

// upscaleCrop bilinear-upscales area of img by factor into a
// grey image with origin (0,0). Luminance only: the model
// reads greyscale, and ink colour evidence is measured on
// the original elsewhere.
func upscaleCrop(img image.Image, area image.Rectangle, factor int) *image.Gray {
	w, h := area.Dx()*factor, area.Dy()*factor
	out := image.NewGray(image.Rect(0, 0, w, h))
	for y := 0; y < h; y++ {
		sy := float64(y)/float64(factor) - 0.5 + 0.5/float64(factor)
		y0 := int(math.Floor(sy))
		fy := sy - float64(y0)
		for x := 0; x < w; x++ {
			sx := float64(x)/float64(factor) - 0.5 + 0.5/float64(factor)
			x0 := int(math.Floor(sx))
			fx := sx - float64(x0)
			at := func(dx, dy int) float64 {
				px := area.Min.X + min(max(x0+dx, 0), area.Dx()-1)
				py := area.Min.Y + min(max(y0+dy, 0), area.Dy()-1)
				return float64(lumAt(img, px, py))
			}
			v := at(0, 0)*(1-fx)*(1-fy) + at(1, 0)*fx*(1-fy) +
				at(0, 1)*(1-fx)*fy + at(1, 1)*fx*fy
			out.Pix[y*out.Stride+x] = uint8(math.Round(v))
		}
	}
	return out
}

// scalePageBoxes maps a page read on an upscaled image back
// to original coordinates: every box divided by factor and
// offset by origin (the read area's Min), size-like evidence
// halved. Enumerated traversal — a new box-carrying field
// must be added here or it leaks upscaled coordinates.
func scalePageBoxes(p *Page, factor int, origin image.Point) {
	f := float64(factor)
	box := func(r image.Rectangle) image.Rectangle {
		return image.Rect(
			origin.X+int(math.Round(float64(r.Min.X)/f)),
			origin.Y+int(math.Round(float64(r.Min.Y)/f)),
			origin.X+int(math.Round(float64(r.Max.X)/f)),
			origin.Y+int(math.Round(float64(r.Max.Y)/f)))
	}
	var scaleLine func(*Line)
	scaleLine = func(ln *Line) {
		ln.Box = box(ln.Box)
		ln.Baseline = float64(origin.Y) + ln.Baseline/f
		ln.Size, ln.XHeight, ln.CapHeight, ln.CellWidth = ln.Size/f, ln.XHeight/f, ln.CapHeight/f, ln.CellWidth/f
		for i := range ln.Words {
			ln.Words[i].Box = box(ln.Words[i].Box)
			ln.Words[i].Rise /= f
			for j := range ln.Words[i].Chars {
				ln.Words[i].Chars[j].Box = box(ln.Words[i].Chars[j].Box)
			}
		}
		for i := range ln.Lattice {
			ln.Lattice[i].Box = box(ln.Lattice[i].Box)
		}
	}
	for i := range p.Regions {
		p.Regions[i].Box = box(p.Regions[i].Box)
		for j := range p.Regions[i].Lines {
			scaleLine(&p.Regions[i].Lines[j])
		}
		for j := range p.Regions[i].Cells {
			p.Regions[i].Cells[j].Box = box(p.Regions[i].Cells[j].Box)
			for k := range p.Regions[i].Cells[j].Lines {
				scaleLine(&p.Regions[i].Cells[j].Lines[k])
			}
		}
	}
	for i := range p.Graphics {
		p.Graphics[i].Box = box(p.Graphics[i].Box)
	}
	if st := p.Structure; st != nil {
		st.TextBox = box(st.TextBox)
		st.TypicalLineHeight /= f
		for i := range st.Columns {
			st.Columns[i].Box = box(st.Columns[i].Box)
		}
		for i := range st.Blocks {
			st.Blocks[i].Box = box(st.Blocks[i].Box)
			for j := range st.Blocks[i].Cells {
				st.Blocks[i].Cells[j].Box = box(st.Blocks[i].Cells[j].Box)
			}
		}
		for i := range st.Lines {
			st.Lines[i].Box = box(st.Lines[i].Box)
			st.Lines[i].Band = box(st.Lines[i].Band)
			st.Lines[i].Size /= f
			st.Lines[i].GapBefore = int(math.Round(float64(st.Lines[i].GapBefore) / f))
			st.Lines[i].Indent = int(math.Round(float64(st.Lines[i].Indent) / f))
		}
		for i := range st.Graphics {
			st.Graphics[i].Box = box(st.Graphics[i].Box)
		}
		for i := range st.Ink {
			st.Ink[i].Box = box(st.Ink[i].Box)
		}
	}
	if d := p.Diagnostics; d != nil {
		for i := range d.Lines {
			d.Lines[i].Box = box(d.Lines[i].Box)
			d.Lines[i].Band = box(d.Lines[i].Band)
			d.Lines[i].Crop = box(d.Lines[i].Crop)
		}
		for i := range d.Layout.Bands {
			d.Layout.Bands[i].Box = box(d.Layout.Bands[i].Box)
		}
		for i := range d.Layout.Rejected {
			d.Layout.Rejected[i].Box = box(d.Layout.Rejected[i].Box)
		}
		for i := range d.Ink.Spots {
			d.Ink.Spots[i].Box = box(d.Ink.Spots[i].Box)
		}
		for i := range d.Failed {
			d.Failed[i].Box = box(d.Failed[i].Box)
		}
	}
}

// halfGrey area-averages img down by 2 (test/measurement
// helper for the low-DPI path, kept with the upscale code).
func halfGrey(img image.Image) *image.Gray {
	b := img.Bounds()
	out := image.NewGray(image.Rect(0, 0, b.Dx()/2, b.Dy()/2))
	for y := 0; y < out.Bounds().Dy(); y++ {
		for x := 0; x < out.Bounds().Dx(); x++ {
			sum := 0
			for dy := 0; dy < 2; dy++ {
				for dx := 0; dx < 2; dx++ {
					sum += int(lumAt(img, b.Min.X+2*x+dx, b.Min.Y+2*y+dy))
				}
			}
			out.Pix[y*out.Stride+x] = uint8(sum / 4)
		}
	}
	return out
}
