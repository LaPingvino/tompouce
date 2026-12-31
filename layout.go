package tompouce

// Page layout, make-it-work slice: find text lines by ink
// projection over a locally adaptive ink threshold (inkMap:
// faint print, grey paper, blur, scanner specks and
// mixed-contrast regions read; see degraded_test.go for the
// measured floors), after projection-variance deskew with
// local strip warp where the page disagrees with itself
// (deskew.go), split side-by-side columns apart, group lines
// into regions. No table or graphics classification yet — a
// ruled table or a photograph will come out as line-shaped
// ink and say so only by reading badly (solid full-width
// bands are dropped as rules); Warnings name the heuristic
// so nobody mistakes this for traced Tesseract layout.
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
	"math"
	"sort"
)

// layoutLine is one found line segment: Box is the segment's
// ink box, Band the full row band it came from (region
// grouping measures gaps between bands, not segments).
type layoutLine struct {
	Box  image.Rectangle
	Band image.Rectangle
	// BandIndex is the kept band this segment came from
	// (diagnostics), GapBefore the pixels between the
	// previous band's bottom and this band's top (from the
	// area top for the first band).
	BandIndex int
	GapBefore int
}

// findLines returns the line segments inside area, in reading
// order. Blank area: nil.
func findLines(img image.Image, area image.Rectangle) []layoutLine {
	lines, _, _ := findLinesDiag(img, area, false)
	return lines
}

// findLinesDiag is findLines with instrumentation: layout
// and ink diagnostics when wantDiag, zero values otherwise.
// Diagnostics boxes are in img coordinates (the work image
// under deskew; callers map back).
func findLinesDiag(img image.Image, area image.Rectangle, wantDiag bool) ([]layoutLine, LayoutDiagnostics, InkDiagnostics) {
	lines, diag, inkDiag, _ := findLinesFull(img, area)
	if !wantDiag {
		// Ink evidence is always returned: Page.Quality
		// fills from it on every read, diagnostics or not.
		// Only band/rejected recording is opt-in here;
		// structure analysis always wants it.
		return lines, LayoutDiagnostics{}, inkDiag
	}
	return lines, diag, inkDiag
}

// findLinesFull is findLines with full instrumentation and
// the cleaned ink map (row-major over the intersected
// area), for structure analysis: spot/text classification
// needs the components layout saw.
func findLinesFull(img image.Image, area image.Rectangle) ([]layoutLine, LayoutDiagnostics, InkDiagnostics, []bool) {
	b := area.Intersect(img.Bounds())
	if b.Empty() {
		return nil, LayoutDiagnostics{}, InkDiagnostics{}, nil
	}
	w, h := b.Dx(), b.Dy()
	ink, inkDiag := inkMapStats(img, b)
	var diag LayoutDiagnostics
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
	// base is the tallest constituent band merged into this
	// one. Merge qualification uses base, never the merged
	// height: a band grown by dot merges must not thereby
	// qualify the next text line as its dot band (merge
	// chaining, tight-leading real scan page 110).
	type band struct {
		top, bottom, pixels, x0, x1 int // bottom exclusive
		base                        int
	}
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
		bands = append(bands, band{top: top, bottom: y, pixels: pixels, x0: x0, x1: x1, base: y - top})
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
	reject := func(bd band, reason string) {
		{
			diag.Rejected = append(diag.Rejected, RejectedInk{
				Box:    image.Rect(b.Min.X+bd.x0, b.Min.Y+bd.top, b.Min.X+bd.x1+1, b.Min.Y+bd.bottom),
				Pixels: bd.pixels,
				Reason: reason,
			})
		}
	}
	for i, bd := range bands {
		if bd.pixels < 3 {
			reject(bd, "speck-band")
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
				reject(bd, "dirt-band")
				continue
			}
		}
		if n := len(merged); n > 0 {
			prev := &merged[n-1]
			gap := bd.top - prev.bottom
			// Qualify on constituent heights (prev.base, bh),
			// never on prev's merged height. The merged
			// height grows with every dot merge; qualifying
			// on it lets each merge make the next band look
			// more like a dot band — merge chaining. A
			// spotty scan's speck bands between lines chained
			// this way until a whole text band counted as
			// "small" and the page fused into one segment
			// (real 300dpi scan, 2026-12-29: 3137px line, 3
			// words a page), and a tight-leading page still
			// chained after deskew (page 110 of the same
			// scan). Total merged height is likewise capped
			// against the taller constituent, not against
			// the already-grown band.
			ph, bh := prev.base, bd.bottom-bd.top
			if gap <= max(1, max(ph, bh)/4) && min(ph, bh)*2 <= max(ph, bh) &&
				bd.bottom-prev.top <= max(ph, bh)*3/2 &&
				(typical == 0 || bd.bottom-prev.top <= typical*7/4) {
				prev.bottom = bd.bottom
				prev.pixels += bd.pixels
				prev.x0 = min(prev.x0, bd.x0)
				prev.x1 = max(prev.x1, bd.x1)
				prev.base = max(prev.base, bh)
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
			rec(band{top: bd.top, bottom: valley, pixels: bd.pixels / 2, x0: bd.x0, x1: bd.x1, base: valley - bd.top})
			rec(band{top: valley, bottom: bd.bottom, pixels: bd.pixels / 2, x0: bd.x0, x1: bd.x1, base: bd.bottom - valley})
		}
		for _, bd := range merged {
			rec(bd)
		}
		merged = split
	}

	diag.TypicalBandHeight = typical
	var lines []layoutLine
	for bi, bd := range merged {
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
			// Solid band: a segment that is nearly all ink
			// across most of the width is a rule, a photo
			// edge, or a paper-boundary strip from local
			// thresholding — not a text line. Text lines
			// are mostly paper inside their box.
			if box.Dx() > w/2 && inkDensity(ink, w, box) > 0.85 {
				{
					diag.Rejected = append(diag.Rejected, RejectedInk{
						Box: box.Add(b.Min), Reason: "solid-band",
					})
				}
				segStart = -1
				return
			}
			// Spot segment: far shorter than a text line and
			// narrow — margin dirt or a spot inside the band,
			// split off by the column gap. A punctuation-only
			// segment keeps full line height and survives.
			if typical > 0 && box.Dy()*3 < typical && box.Dx() < typical*3/2 {
				{
					diag.Rejected = append(diag.Rejected, RejectedInk{
						Box: box.Add(b.Min), Reason: "spot-segment",
					})
				}
				segStart = -1
				return
			}
			gapBefore := bd.top
			if bi > 0 {
				gapBefore = bd.top - merged[bi-1].bottom
			}
			lines = append(lines, layoutLine{
				Box:       box.Add(b.Min),
				Band:      image.Rect(b.Min.X, b.Min.Y+bd.top, b.Max.X, b.Min.Y+bd.bottom),
				BandIndex: bi,
				GapBefore: gapBefore,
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
	{
		diag.Segments = len(lines)
		for bi, bd := range merged {
			segs := 0
			for _, ln := range lines {
				if ln.BandIndex == bi {
					segs++
				}
			}
			diag.Bands = append(diag.Bands, BandDiagnostics{
				Box:        image.Rect(b.Min.X, b.Min.Y+bd.top, b.Max.X, b.Min.Y+bd.bottom),
				BaseHeight: bd.base,
				Height:     bd.bottom - bd.top,
				Pixels:     bd.pixels,
				Segments:   segs,
			})
		}
		return lines, diag, inkDiag, ink
	}
}

// inkDensity is the ink fraction inside box (box in
// ink-map coordinates, origin at the area's top-left).
func inkDensity(ink []bool, w int, box image.Rectangle) float64 {
	n := 0
	for y := box.Min.Y; y < box.Max.Y; y++ {
		for x := box.Min.X; x < box.Max.X; x++ {
			if ink[y*w+x] {
				n++
			}
		}
	}
	if box.Dx()*box.Dy() == 0 {
		return 0
	}
	return float64(n) / float64(box.Dx()*box.Dy())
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

// inkMap thresholds area into ink/paper adaptively, locally:
// the area is divided into a grid of cells (about 128px,
// scaled with the area), each cell gets an Otsu threshold
// when its histogram is genuinely bimodal (ink cluster and
// paper cluster; between-class variance at least 60% of
// total, class means at least 40 levels apart) and its paper
// differs from the page paper by at least 25 levels — where
// paper matches the page, the global threshold is the
// measured one. Nearest-cell, not interpolated: interpolation
// across a real paper boundary inks the dark paper along
// the seam.
// A unimodal cell — blank paper, noise, a photograph's
// texture — has no local evidence and inherits the global
// threshold (median paper, 0.1th-percentile core, midpoint).
// Percentile cores per cell were tried and rejected: in a
// paper-only noisy cell the 1st percentile is noise tail,
// and thresholding there inks the noise (noise30 page read
// nothing). A clean black-on-white page gets the old mid-grey
// threshold (255+0)/2 everywhere, capped at 128 when the
// core is truly dark so anti-aliased edges keep their old
// classification; faint print (ink 175 on 255) thresholds at
// 215 instead of finding no ink at all, blurred strokes
// (core ~121) at 188, reconnecting what mid-grey fragmented,
// and a page that is faint in one region and dark in another
// (bound-book shading, mixed sources) thresholds each region
// by its own paper — globally, the dark region's core capped
// the threshold at 128 and the faint text vanished entirely
// (measured 2026-12-29: mixed-contrast page F1 0.000 global).
// Faint pages (ink within ~40 levels of paper) read when the
// histogram is strongly bimodal (Otsu eta >= 0.85, class means
// >= 10 levels apart): two tight clusters are print, however
// faint; a unimodal spread at the same contrast is noise and
// stays blank (measured: ink 215/225/235 on 255 read nothing
// under the old 40-level floor, blank noise sigma 15 inks
// nothing under the bimodal rule — Gaussian eta ~0.64).
// Isolated single ink pixels
// (scanner dust) are removed: real glyph parts, punctuation
// dots included, touch a neighbour.
func inkMap(img image.Image, b image.Rectangle) []bool {
	ink, _ := inkMapStats(img, b)
	return ink
}

// inkMapStats is inkMap plus its evidence (InkDiagnostics).
func inkMapStats(img image.Image, b image.Rectangle) ([]bool, InkDiagnostics) {
	w, h := b.Dx(), b.Dy()
	lum := make([]uint8, w*h)
	var hist [256]int
	fillLum(img, b, lum, &hist)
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
	diag := InkDiagnostics{Paper: paper, Core: core, Contrast: paper - core}
	{
		grad, edgeSum := 0.0, 0.0
		edgeN := 0
		for y := 0; y < h; y++ {
			for x := 1; x < w; x++ {
				d := int(lum[y*w+x]) - int(lum[y*w+x-1])
				if d < 0 {
					d = -d
				}
				grad += float64(d)
				if d >= 16 {
					edgeSum += float64(d)
					edgeN++
				}
			}
		}
		if w > 1 && h > 0 {
			diag.GradientMean = grad / float64(h*(w-1))
		}
		if edgeN > 0 {
			diag.EdgeGradient = edgeSum / float64(edgeN)
		}
	}
	// No global blank return: a page faint in one region and
	// dark-papered in another has global paper/core from
	// different regions and contrast under 40, while its
	// cells are each clearly bimodal. Blank is decided per
	// cell below (unimodal cells fall back under their own
	// paper, so a truly blank page still inks nothing).
	globalThr := (paper + core) / 2
	if core < 100 && globalThr > 128 {
		globalThr = 128
	}
	// Faint-page threshold: low global contrast but a strongly
	// bimodal histogram is faint print, not blank noise. The
	// Otsu midpoint is the threshold, and the per-cell paper
	// floor below relaxes from 40 to a third of the class
	// separation so faint cells are not capped back to blank.
	faintFloor := 40.0
	if paper-core <= 64 {
		if otsu, eta, sep, ok := otsuThreshold(hist); ok && eta >= 0.85 && sep >= 10 {
			globalThr = int(otsu)
			faintFloor = max(8, sep/3)
		}
	}
	diag.Threshold = globalThr
	// Local threshold grid. Cell size tracks area size so a
	// cell holds a few text lines at any scan resolution.
	cell := max(64, min(w, h)/6)
	if cell > 256 {
		cell = 256
	}
	cols := (w + cell - 1) / cell
	rows := (h + cell - 1) / cell
	diag.CellSize, diag.Cells = cell, cols*rows
	diag.ThresholdMin, diag.ThresholdMax = 255, 0
	cellThr := make([]float64, cols*rows)
	for cy := 0; cy < rows; cy++ {
		for cx := 0; cx < cols; cx++ {
			x0, x1 := cx*cell, min(w, (cx+1)*cell)
			y0, y1 := cy*cell, min(h, (cy+1)*cell)
			var chist [256]int
			for y := y0; y < y1; y++ {
				for x := x0; x < x1; x++ {
					chist[lum[y*w+x]]++
				}
			}
			// Unimodal fallback: global threshold, but never
			// above this cell's own paper minus the contrast
			// floor — a dark-papered blank region must not
			// ink itself under a threshold set by a brighter
			// region.
			cpaper := 255
			{
				n := (x1 - x0) * (y1 - y0)
				cum := 0
				for v, c := range chist {
					cum += c
					if cum > n/2 {
						cpaper = v
						break
					}
				}
			}
			thr := math.Min(float64(globalThr), float64(cpaper)-faintFloor)
			// Local threshold only where the cell's paper
			// actually differs from the page's: where paper
			// matches, the global threshold is the measured
			// one and a cell Otsu only adds variance (blur
			// page: F1 0.854 global, 0.827 local-everywhere).
			paperDiff := cpaper - paper
			if paperDiff < 0 {
				paperDiff = -paperDiff
			}
			if otsu, eta, sep, ok := otsuThreshold(chist); ok &&
				((eta >= 0.6 && sep >= 40 && paperDiff >= 25) ||
					// Faint cell: strongly bimodal with the
					// threshold up near its own paper — faint
					// print in this cell even when the page
					// paper matches (mixed faint/dark page).
					(eta >= 0.85 && sep >= 10 && sep <= 50 && otsu > float64(cpaper)-45)) {
				diag.LocalCells++
				thr = otsu
				if thr > 128 && core < 100 {
					// Dark-core page: cap like the global
					// rule, so anti-aliased edges keep
					// their classification — unless the
					// cell's own ink cluster is faint,
					// which sep/eta already proved and
					// the Otsu midpoint reflects. The cap
					// therefore applies only when the
					// cell ink mean is itself dark.
					if inkMean := otsu - sep/2; inkMean < 100 {
						thr = 128
					}
				}
			}
			cellThr[cy*cols+cx] = thr
			diag.ThresholdMin = math.Min(diag.ThresholdMin, thr)
			diag.ThresholdMax = math.Max(diag.ThresholdMax, thr)
		}
	}
	// Nearest-cell threshold: bilinear interpolation across
	// a real paper boundary (faint region over dark-papered
	// region) passes through values that ink the dark paper
	// itself, drawing a false line along the seam. Adjacent
	// cells in one region agree closely, so the step at a
	// cell border inside a region is small. A cell straddling
	// the boundary still inks a solid strip of the dark
	// paper; layout drops solid full-width bands as rules,
	// not text (findLines).
	for y := 0; y < h; y++ {
		cy := min(y/cell, rows-1)
		for x := 0; x < w; x++ {
			cx := min(x/cell, cols-1)
			ink[y*w+x] = float64(lum[y*w+x]) < cellThr[cy*cols+cx]
		}
	}
	for _, v := range ink {
		if v {
			diag.InkPixelsRaw++
		}
	}
	diag.SpotComponents, diag.SpotPixels, diag.Spots = removeSpotsRecorded(ink, w, h, b.Min)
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
				diag.SpecksRemoved++
			}
		}
	}
	for _, v := range ink {
		if v {
			diag.InkPixels++
		}
	}
	if w*h > 0 {
		diag.InkFraction = float64(diag.InkPixels) / float64(w*h)
	}
	return ink, diag
}

// otsuThreshold is the Otsu split of a luminance histogram:
// the threshold (midpoint of the two class means at the best
// split), eta (between-class variance over total variance,
// 0..1 — how bimodal the histogram is), and sep (class-mean
// separation in levels). ok=false for an empty or single-
// value histogram.
func otsuThreshold(hist [256]int) (thr, eta, sep float64, ok bool) {
	total, sum := 0, 0.0
	for v, c := range hist {
		total += c
		sum += float64(v) * float64(c)
	}
	if total == 0 {
		return 0, 0, 0, false
	}
	mean := sum / float64(total)
	totalVar := 0.0
	for v, c := range hist {
		d := float64(v) - mean
		totalVar += d * d * float64(c)
	}
	if totalVar == 0 {
		return 0, 0, 0, false
	}
	bestBetween := -1.0
	w0, sum0 := 0, 0.0
	for v := 0; v < 255; v++ {
		w0 += hist[v]
		sum0 += float64(v) * float64(hist[v])
		w1 := total - w0
		if w0 == 0 || w1 == 0 {
			continue
		}
		m0 := sum0 / float64(w0)
		m1 := (sum - sum0) / float64(w1)
		between := float64(w0) * float64(w1) / float64(total) * (m0 - m1) * (m0 - m1)
		if between > bestBetween {
			bestBetween = between
			thr = (m0 + m1) / 2
			sep = m1 - m0
		}
	}
	if bestBetween < 0 {
		return 0, 0, 0, false
	}
	// between here is total * between-class variance.
	eta = bestBetween / totalVar
	return thr, eta, sep, true
}

// fillLum fills lum (row-major over b) and hist with
// lumAt values, row-slice fast paths for the concrete
// types scans arrive as (Gray/RGBA/NRGBA): at 300dpi the
// per-pixel type switch + PixOffset dominated deskew and
// layout, which each build a full-page ink map. Values are
// lumAt's exactly (TestFillLumEquivalence).
func fillLum(img image.Image, b image.Rectangle, lum []uint8, hist *[256]int) {
	w, h := b.Dx(), b.Dy()
	switch im := img.(type) {
	case *image.Gray:
		for y := 0; y < h; y++ {
			row := im.Pix[im.PixOffset(b.Min.X, b.Min.Y+y):]
			dst := lum[y*w : y*w+w]
			copy(dst, row[:w])
			for _, v := range dst {
				hist[v]++
			}
		}
		return
	case *image.RGBA:
		for y := 0; y < h; y++ {
			row := im.Pix[im.PixOffset(b.Min.X, b.Min.Y+y):]
			dst := lum[y*w : y*w+w]
			for x := 0; x < w; x++ {
				p := row[x*4 : x*4+4]
				r, g, bl, a := p[0], p[1], p[2], p[3]
				v := lumRGBA(uint32(r)|uint32(r)<<8, uint32(g)|uint32(g)<<8,
					uint32(bl)|uint32(bl)<<8, uint32(a)|uint32(a)<<8)
				dst[x] = v
				hist[v]++
			}
		}
		return
	case *image.NRGBA:
		for y := 0; y < h; y++ {
			row := im.Pix[im.PixOffset(b.Min.X, b.Min.Y+y):]
			dst := lum[y*w : y*w+w]
			for x := 0; x < w; x++ {
				p := row[x*4 : x*4+4]
				if p[3] == 0xff {
					// Opaque: premultiply/un-premultiply
					// cancel; lumRGBA on expanded values
					// is this integer luminance.
					v := uint8(((299*uint32(p[0]) + 587*uint32(p[1]) + 114*uint32(p[2])) * 257 / 1000) >> 8)
					dst[x] = v
					hist[v]++
					continue
				}
				r, g, bl, a := uint32(p[0]), uint32(p[1]), uint32(p[2]), uint32(p[3])
				r |= r << 8
				g |= g << 8
				bl |= bl << 8
				a |= a << 8
				r = r * a / 0xffff
				g = g * a / 0xffff
				bl = bl * a / 0xffff
				v := lumRGBA(r, g, bl, a)
				dst[x] = v
				hist[v]++
			}
		}
		return
	}
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			v := lumAt(img, b.Min.X+x, b.Min.Y+y)
			lum[y*w+x] = v
			hist[v]++
		}
	}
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
// removeSpotsRecorded is removeSpots plus the dropped
// components' boxes (offset by origin into image
// coordinates), for structure spot prediction: garbage
// seen as characters starts here, so where it was is
// evidence, not just a count.
func removeSpotsRecorded(ink []bool, w, h int, origin image.Point) (components, pixels int, spots []RejectedInk) {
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
			components++
			pixels += len(comp)
			spots = append(spots, RejectedInk{
				Box:    image.Rect(origin.X+minX, origin.Y+minY, origin.X+maxX+1, origin.Y+maxY+1),
				Pixels: len(comp), Reason: "spot-component",
			})
			for _, j := range comp {
				ink[j] = false
			}
		}
	}
	return components, pixels, spots
}
