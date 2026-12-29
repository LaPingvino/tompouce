package tompouce

// Page layout, make-it-work slice: find text lines by ink
// projection over an adaptive ink threshold (inkMap: faint
// print, grey paper, blur and scanner specks read; see
// degraded_test.go for the measured floors), split
// side-by-side columns apart, group lines into regions. No
// skew correction, no table or
// graphics classification yet — a ruled table or a photograph
// will come out as line-shaped ink and say so only by reading
// badly; Warnings name the heuristic so nobody mistakes this
// for traced Tesseract layout.
//
// Method:
//   - Row projection: maximal bands of rows containing ink,
//     merging a dot/accent band into its line: the smaller
//     band at most half the taller one's height, across a gap
//     of at most a quarter of the taller height. Bands of
//     comparable height are separate lines however tight the
//     leading — single-spaced Courier at 150 dpi puts 3-5px
//     between 17-22px bands, and merging on gap alone fused
//     speaker/dialogue/action lines into garble (Lexington's
//     scanned-av-test.pdf).
//   - Column split: within a band, column projection segments
//     split at ink-free x gaps wider than twice the band
//     height. Ordinary word gaps measure ~1.2x band height on
//     the fixture; screenplay scene numbers and dual-dialogue
//     columns sit across gaps of 3x-20x, so they become their
//     own segments instead of garbling one wide line crop.
//   - Reading order: bands top to bottom, segments left to
//     right within a band. For dual dialogue that is line
//     pairs (ANNA BRAM / You didn't. I did.), matching the
//     ocrwasm oracle's order on the fixture; a consumer that
//     wants column blocks can regroup segments by x, the
//     boxes carry the evidence.
//   - Regions: a new region when the vertical gap before a
//     band exceeds 1.2x the previous band's height (paragraph
//     spacing), so consecutive lines stay grouped.

import (
	"image"
	"sort"
)

// layoutLine is one found line segment: Box is the segment's
// ink box, Band the full row band it came from (region
// grouping measures gaps between bands, not segments).
type layoutLine struct {
	Box  image.Rectangle
	Band image.Rectangle
}

// findLines returns the line segments inside area, in reading
// order. Blank area: nil.
func findLines(img image.Image, area image.Rectangle) []layoutLine {
	b := area.Intersect(img.Bounds())
	if b.Empty() {
		return nil
	}
	w, h := b.Dx(), b.Dy()
	ink := inkMap(img, b)
	rowInk := make([]int, h)
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			if ink[y*w+x] {
				rowInk[y]++
			}
		}
	}
	type band struct{ top, bottom, pixels int } // bottom exclusive
	var bands []band
	for y := 0; y < h; {
		if rowInk[y] == 0 {
			y++
			continue
		}
		top, pixels := y, 0
		for y < h && rowInk[y] > 0 {
			pixels += rowInk[y]
			y++
		}
		bands = append(bands, band{top, y, pixels})
	}
	// Merge bands split only by a dot/accent gap; drop specks
	// (a band of under 3 ink pixels is noise, not a line).
	var merged []band
	for _, bd := range bands {
		if bd.pixels < 3 {
			continue
		}
		if n := len(merged); n > 0 {
			prev := &merged[n-1]
			gap := bd.top - prev.bottom
			ph, bh := prev.bottom-prev.top, bd.bottom-bd.top
			if gap <= max(1, max(ph, bh)/4) && min(ph, bh)*2 <= max(ph, bh) {
				prev.bottom = bd.bottom
				prev.pixels += bd.pixels
				continue
			}
		}
		merged = append(merged, bd)
	}

	var lines []layoutLine
	for _, bd := range merged {
		height := bd.bottom - bd.top
		colInk := make([]bool, w)
		for y := bd.top; y < bd.bottom; y++ {
			for x := 0; x < w; x++ {
				if ink[y*w+x] {
					colInk[x] = true
				}
			}
		}
		// Segments: ink columns separated by gaps wider than
		// twice the band height are separate columns.
		splitGap := 2 * height
		segStart, lastInk := -1, -1
		flush := func() {
			if segStart < 0 {
				return
			}
			box := segmentBox(ink, w, bd.top, bd.bottom, segStart, lastInk+1)
			lines = append(lines, layoutLine{
				Box:  box.Add(b.Min),
				Band: image.Rect(b.Min.X, b.Min.Y+bd.top, b.Max.X, b.Min.Y+bd.bottom),
			})
			segStart = -1
		}
		for x := 0; x < w; x++ {
			if !colInk[x] {
				continue
			}
			if segStart < 0 {
				segStart = x
			} else if x-lastInk-1 > splitGap {
				flush()
				segStart = x
			}
			lastInk = x
		}
		flush()
	}
	sort.SliceStable(lines, func(i, j int) bool {
		if lines[i].Band.Min.Y != lines[j].Band.Min.Y {
			return lines[i].Band.Min.Y < lines[j].Band.Min.Y
		}
		return lines[i].Box.Min.X < lines[j].Box.Min.X
	})
	return lines
}

// segmentBox is the tight ink box within columns [x0,x1) of a band.
func segmentBox(ink []bool, w, top, bottom, x0, x1 int) image.Rectangle {
	box := image.Rectangle{}
	found := false
	for y := top; y < bottom; y++ {
		for x := x0; x < x1; x++ {
			if !ink[y*w+x] {
				continue
			}
			if !found {
				box = image.Rect(x, y, x+1, y+1)
				found = true
			} else {
				box = box.Union(image.Rect(x, y, x+1, y+1))
			}
		}
	}
	return box
}

// groupRegions groups recognised lines into regions at
// paragraph gaps. found and lines are parallel slices.
func groupRegions(found []layoutLine, lines []Line, lang string) []Region {
	var regions []Region
	for i, l := range lines {
		if i == 0 || found[i].Band.Min.Y-found[i-1].Band.Max.Y > max(4, found[i-1].Band.Dy()*6/5) {
			regions = append(regions, Region{
				Kind:  RegionText,
				Box:   l.Box,
				Lang:  lang,
				Order: len(regions),
			})
		}
		r := &regions[len(regions)-1]
		r.Box = r.Box.Union(l.Box)
		r.Lines = append(r.Lines, l)
	}
	return regions
}

// inkMap thresholds area into ink/paper adaptively: paper is
// the median luminance, ink core the 0.1th percentile, the
// threshold their midpoint. A clean black-on-white page gets
// the old mid-grey threshold (255+0)/2, capped at 128 when
// the core is truly dark so anti-aliased edges keep their
// old classification; faint print (ink 175 on 255) thresholds
// at 215 instead of finding no ink at all, and blurred
// strokes (core ~121) at 188, reconnecting what mid-grey
// fragmented. Contrast under 40 levels is declared blank
// rather than thresholding noise. Isolated single ink pixels
// (scanner dust) are removed: real glyph parts, punctuation
// dots included, touch a neighbour.
func inkMap(img image.Image, b image.Rectangle) []bool {
	w, h := b.Dx(), b.Dy()
	lum := make([]uint8, w*h)
	var hist [256]int
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			v := lumAt(img, b.Min.X+x, b.Min.Y+y)
			lum[y*w+x] = v
			hist[v]++
		}
	}
	pct := func(frac float64) int {
		want := int(frac * float64(w*h))
		cum := 0
		for v, c := range hist {
			cum += c
			if cum > want {
				return v
			}
		}
		return 255
	}
	paper, core := pct(0.5), pct(0.001)
	ink := make([]bool, w*h)
	if paper-core < 40 {
		return ink
	}
	thr := (paper + core) / 2
	if core < 100 && thr > 128 {
		thr = 128
	}
	for i, v := range lum {
		ink[i] = int(v) < thr
	}
	// Drop isolated specks.
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			if !ink[y*w+x] {
				continue
			}
			near := false
			for dy := -1; dy <= 1 && !near; dy++ {
				for dx := -1; dx <= 1; dx++ {
					if dx == 0 && dy == 0 {
						continue
					}
					nx, ny := x+dx, y+dy
					if nx >= 0 && ny >= 0 && nx < w && ny < h && ink[ny*w+nx] {
						near = true
						break
					}
				}
			}
			if !near {
				ink[y*w+x] = false
			}
		}
	}
	return ink
}

// lumAt is the un-premultiplied 8-bit luminance of a pixel,
// 255 for fully transparent. Like inkAt it fast-paths the
// common concrete types Pix-direct, replicating each type's
// RGBA() arithmetic exactly; other types fall back to At.
func lumAt(img image.Image, x, y int) uint8 {
	switch im := img.(type) {
	case *image.RGBA:
		i := im.PixOffset(x, y)
		r, g, bl, a := im.Pix[i], im.Pix[i+1], im.Pix[i+2], im.Pix[i+3]
		return lumRGBA(uint32(r)|uint32(r)<<8, uint32(g)|uint32(g)<<8,
			uint32(bl)|uint32(bl)<<8, uint32(a)|uint32(a)<<8)
	case *image.NRGBA:
		i := im.PixOffset(x, y)
		r, g, bl, a := uint32(im.Pix[i]), uint32(im.Pix[i+1]), uint32(im.Pix[i+2]), uint32(im.Pix[i+3])
		r |= r << 8
		g |= g << 8
		bl |= bl << 8
		a |= a << 8
		r = r * a / 0xffff
		g = g * a / 0xffff
		bl = bl * a / 0xffff
		return lumRGBA(r, g, bl, a)
	case *image.Gray:
		return im.Pix[im.PixOffset(x, y)]
	}
	r, g, bl, a := img.At(x, y).RGBA()
	return lumRGBA(r, g, bl, a)
}

func lumRGBA(r, g, bl, a uint32) uint8 {
	if a == 0 {
		return 255
	}
	l := (299*r + 587*g + 114*bl) / 1000
	// Un-premultiply: scale by full alpha.
	l = l * 0xffff / a
	if l > 0xffff {
		l = 0xffff
	}
	return uint8(l >> 8)
}
