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
	rowMin, rowMax := make([]int, h), make([]int, h)
	for y := 0; y < h; y++ {
		rowMin[y] = w
		for x := 0; x < w; x++ {
			if ink[y*w+x] {
				rowInk[y]++
				rowMin[y] = min(rowMin[y], x)
				rowMax[y] = max(rowMax[y], x)
			}
		}
	}
	type band struct{ top, bottom, pixels, x0, x1 int } // bottom exclusive
	var bands []band
	for y := 0; y < h; {
		if rowInk[y] == 0 {
			y++
			continue
		}
		top, pixels, x0, x1 := y, 0, w, 0
		for y < h && rowInk[y] > 0 {
			pixels += rowInk[y]
			x0 = min(x0, rowMin[y])
			x1 = max(x1, rowMax[y])
			y++
		}
		bands = append(bands, band{top, y, pixels, x0, x1})
	}
	// Typical text-band height: median over ink-heavy bands.
	// It caps dot merges and identifies speck bands below.
	typical := 0
	{
		// Pixel-weighted median: spot bands are numerous but
		// carry almost no ink, text bands carry nearly all.
		type hp struct{ h, pix int }
		var hs []hp
		total := 0
		for _, bd := range bands {
			if bd.pixels > (bd.bottom-bd.top)*4 {
				hs = append(hs, hp{bd.bottom - bd.top, bd.pixels})
				total += bd.pixels
			}
		}
		sort.Slice(hs, func(i, j int) bool { return hs[i].h < hs[j].h })
		cum := 0
		for _, e := range hs {
			cum += e.pix
			if cum >= total/2 {
				typical = e.h
				break
			}
		}
	}
	// Merge bands split only by a dot/accent gap; drop specks
	// (a band of under 3 ink pixels is noise, not a line, and
	// a short band with very little ink is spotty-paper dirt
	// between lines, not a dot band: a real dot band carries
	// a dot per dotted letter).
	var merged []band
	for i, bd := range bands {
		if bd.pixels < 3 {
			continue
		}
		if typical > 0 && bd.bottom-bd.top <= typical/3 &&
			bd.pixels < typical*typical/16 {
			// A dot/accent band sits over its glyphs: its
			// x-range overlaps the neighbouring text band.
			// Dirt usually does not.
			overlaps := false
			for _, j := range []int{i - 1, i + 1} {
				if j >= 0 && j < len(bands) &&
					bd.x0 <= bands[j].x1 && bands[j].x0 <= bd.x1 {
					overlaps = true
				}
			}
			if !overlaps {
				continue
			}
		}
		if n := len(merged); n > 0 {
			prev := &merged[n-1]
			gap := bd.top - prev.bottom
			ph, bh := prev.bottom-prev.top, bd.bottom-bd.top
			// Anti-chain: a dot/accent merge grows the band by
			// at most half the taller height. Without this, a
			// spotty scan's speck bands between lines chain:
			// each merge makes prev taller, until a whole text
			// band counts as the "small" band and the page
			// fuses into one segment (real 300dpi scan,
			// 2026-12-29: 3137px line, 3 words a page).
			if gap <= max(1, max(ph, bh)/4) && min(ph, bh)*2 <= max(ph, bh) &&
				bd.bottom-prev.top <= max(ph, bh)*3/2 &&
				(typical == 0 || bd.bottom-prev.top <= typical*7/4) {
				prev.bottom = bd.bottom
				prev.pixels += bd.pixels
				prev.x0 = min(prev.x0, bd.x0)
				prev.x1 = max(prev.x1, bd.x1)
				continue
			}
		}
		merged = append(merged, bd)
	}

	// Split fused bands: skew (half a degree over a wide
	// line drifts a full line gap) or tight leading bridges
	// adjacent lines into one band 2-3x typical height.
	// Split at the row-ink valley nearest the expected line
	// pitch, recursively. The valley row itself is mostly
	// descender/ascender tips; either side may claim it.
	if typical > 0 {
		var split []band
		var rec func(bd band)
		rec = func(bd band) {
			if bd.bottom-bd.top <= typical*9/5 {
				split = append(split, bd)
				return
			}
			lo, hi := bd.top+typical/2, bd.bottom-typical/2
			valley, best := lo, rowInk[lo]
			for y := lo; y < hi; y++ {
				if rowInk[y] < best {
					valley, best = y, rowInk[y]
				}
			}
			rec(band{bd.top, valley, bd.pixels / 2, bd.x0, bd.x1})
			rec(band{valley, bd.bottom, bd.pixels / 2, bd.x0, bd.x1})
		}
		for _, bd := range merged {
			rec(bd)
		}
		merged = split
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
			// Spot segment: far shorter than a text line and
			// narrow — margin dirt or a spot inside the band,
			// split off by the column gap. A punctuation-only
			// segment keeps full line height and survives.
			if typical > 0 && box.Dy()*3 < typical && box.Dx() < typical*3/2 {
				segStart = -1
				return
			}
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
	removeSpots(ink, w, h)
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

// removeSpots drops small connected ink components: dirty,
// spotty paper (and JBIG2 artefacts) put clusters of a few
// pixels between text lines, where projection layout reads
// them as dot bands and junk lines. The area limit scales
// with page area, so it tracks scan resolution for a given
// physical page: ~21px on a 300dpi A4/Letter scan, where
// measured spots run 1-20px and punctuation components
// 21-50px (real scan, 2026-12-29). A component must also be
// small in both dimensions, so a thin rule or scratch
// survives to be classified, not silently eaten. Braille
// dots (~1.5mm) are far above the limit at scan resolutions.
func removeSpots(ink []bool, w, h int) {
	limit := max(2, w*h/400000)
	seen := make([]bool, w*h)
	var stack []int
	var comp []int
	for i, v := range ink {
		if !v || seen[i] {
			continue
		}
		comp = comp[:0]
		stack = append(stack[:0], i)
		seen[i] = true
		minX, maxX, minY, maxY := w, 0, h, 0
		for len(stack) > 0 {
			j := stack[len(stack)-1]
			stack = stack[:len(stack)-1]
			comp = append(comp, j)
			x, y := j%w, j/w
			minX, maxX = min(minX, x), max(maxX, x)
			minY, maxY = min(minY, y), max(maxY, y)
			for dy := -1; dy <= 1; dy++ {
				for dx := -1; dx <= 1; dx++ {
					nx, ny := x+dx, y+dy
					if nx < 0 || ny < 0 || nx >= w || ny >= h {
						continue
					}
					k := ny*w + nx
					if ink[k] && !seen[k] {
						seen[k] = true
						stack = append(stack, k)
					}
				}
			}
		}
		// Small in area and in both dimensions (a spot, not a
		// rule): 2*sqrt(limit) bounds each side generously.
		side := 2
		for side*side < limit {
			side++
		}
		if len(comp) <= limit && maxX-minX+1 <= 2*side && maxY-minY+1 <= 2*side {
			for _, j := range comp {
				ink[j] = false
			}
		}
	}
}
