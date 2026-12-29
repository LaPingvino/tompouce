package tompouce

// Typographic evidence (InQuire blanks, 2026-12-29): Style
// (bold/italic/small-caps), Ink colour, Rise, Baseline,
// Line.Size and CellWidth computed from line/word geometry
// and ink statistics after recognition, in work-image
// coordinates. Honest confidence: Style.Confidence > 0
// means measured (flags may all be false); 0 means
// unmeasured. Ink "" means black/grey or unknown. Rise 0
// means on the baseline within measurement noise, or
// unknown when the line has no baseline.
//
// Method, deliberately simple and stated so a consumer can
// calibrate: per word, the ink bounding box inside the
// word box; stroke width as the median horizontal ink run
// (bold = wider runs than the page median); italic as the
// horizontal shear of ink centroids between the word's top
// and bottom thirds; small-caps as all-uppercase letters at
// clearly sub-cap height on the baseline; baseline as the
// median word ink bottom (descenders and superscripts are
// minorities); rise as baseline minus ink bottom for
// short words clearly off it; ink colour as the mean
// colour of ink pixels when it is clearly chromatic;
// cell width as the median character advance when advances
// are uniform (monospace grid), else 0.

import (
	"fmt"
	"image"
	"math"
	"sort"
	"unicode"
)

type wordInk struct {
	box     image.Rectangle // ink bbox, empty when no ink
	pixels  int
	stroke  float64 // median horizontal run length
	shear   float64 // dx per dy, top centroid vs bottom
	r, g, b float64 // mean ink colour 0..255
}

// measureWordInk scans ink (row-major over area) inside box
// and samples img colour at ink pixels.
func measureWordInk(img image.Image, ink []bool, area, box image.Rectangle) wordInk {
	var m wordInk
	b := box.Intersect(area).Intersect(img.Bounds())
	if b.Empty() || ink == nil {
		return m
	}
	w := area.Dx()
	var runs []float64
	// Centroids of top/bottom thirds need ink bbox first;
	// collect ink points (word-sized, bounded).
	type pt struct{ x, y int }
	var pts []pt
	minX, minY := b.Max.X, b.Max.Y
	maxX, maxY := b.Min.X, b.Min.Y
	var sr, sg, sb float64
	for y := b.Min.Y; y < b.Max.Y; y++ {
		run := 0
		for x := b.Min.X; x < b.Max.X; x++ {
			if ink[(y-area.Min.Y)*w+(x-area.Min.X)] {
				run++
				pts = append(pts, pt{x, y})
				minX, minY = min(minX, x), min(minY, y)
				maxX, maxY = max(maxX, x), max(maxY, y)
				r, g, bl, _ := img.At(x, y).RGBA()
				sr += float64(r >> 8)
				sg += float64(g >> 8)
				sb += float64(bl >> 8)
			} else if run > 0 {
				runs = append(runs, float64(run))
				run = 0
			}
		}
		if run > 0 {
			runs = append(runs, float64(run))
		}
	}
	m.pixels = len(pts)
	if m.pixels == 0 {
		return m
	}
	m.box = image.Rect(minX, minY, maxX+1, maxY+1)
	m.r, m.g, m.b = sr/float64(m.pixels), sg/float64(m.pixels), sb/float64(m.pixels)
	// Stroke: median run, but long horizontal strokes
	// (underlines, = , -) skew it; cap runs at word height.
	capped := runs[:0]
	for _, r := range runs {
		if r <= float64(max(2, m.box.Dy())) {
			capped = append(capped, r)
		}
	}
	if len(capped) > 0 {
		m.stroke = medianFloat(capped)
	}
	// Shear: centroid x of top third vs bottom third.
	h := float64(m.box.Dy())
	if h >= 6 {
		var tx, bx float64
		var tn, bn int
		for y := m.box.Min.Y; y < m.box.Max.Y; y++ {
			frac := float64(y-m.box.Min.Y) / h
			if frac >= 1.0/3 && frac < 2.0/3 {
				continue
			}
			for x := m.box.Min.X; x < m.box.Max.X; x++ {
				if !ink[(y-area.Min.Y)*w+(x-area.Min.X)] {
					continue
				}
				if frac < 1.0/3 {
					tx += float64(x)
					tn++
				} else {
					bx += float64(x)
					bn++
				}
			}
		}
		if tn > 0 && bn > 0 {
			m.shear = ((tx / float64(tn)) - (bx / float64(bn))) / (2 * h / 3)
		}
	}
	return m
}

// fillEvidence computes Baseline/Size/XHeight/CapHeight/
// CellWidth/Ink per line and Weight/Shear/Style/Ink/Rise
// per word for recognised lines, in work-image
// coordinates (ink row-major over area). Semantics agreed
// with InQuire: Size is x-height-derived em, not band
// height; Baseline is the mode of word ink bottoms;
// CellWidth median character advance; Weight/Shear are
// the evidence, Style the named derivation (bold
// Weight>=1.35, italic Shear>=0.12).
func fillEvidence(img image.Image, ink []bool, area image.Rectangle, lines []Line) {
	if ink == nil {
		return
	}
	measures := make([][]wordInk, len(lines))
	var strokes []float64
	for i := range lines {
		measures[i] = make([]wordInk, len(lines[i].Words))
		for j, wd := range lines[i].Words {
			measures[i][j] = measureWordInk(img, ink, area, wd.Box)
			if measures[i][j].stroke > 0 && measures[i][j].pixels >= 20 {
				strokes = append(strokes, measures[i][j].stroke)
			}
		}
	}
	pageStroke := medianFloat(strokes)
	for i := range lines {
		ln := &lines[i]
		var bottoms, xHeights, capHeights []float64
		inkBox := image.Rectangle{}
		var lr, lg, lb float64
		var lpix int
		for j, m := range measures[i] {
			if m.pixels == 0 {
				continue
			}
			bottoms = append(bottoms, float64(m.box.Max.Y))
			if inkBox.Empty() {
				inkBox = m.box
			} else {
				inkBox = inkBox.Union(m.box)
			}
			lr += m.r * float64(m.pixels)
			lg += m.g * float64(m.pixels)
			lb += m.b * float64(m.pixels)
			lpix += m.pixels
			switch {
			case isXHeightWord(ln.Words[j].Text):
				xHeights = append(xHeights, float64(m.box.Dy()))
			case hasCapOrDigit(ln.Words[j].Text):
				capHeights = append(capHeights, float64(m.box.Dy()))
			}
		}
		if len(bottoms) > 0 {
			ln.Baseline = modeFloat(bottoms)
		}
		ln.XHeight = medianFloat(xHeights)
		ln.CapHeight = medianFloat(capHeights)
		switch {
		case ln.XHeight > 0:
			ln.Size = ln.XHeight / 0.5
		case ln.CapHeight > 0:
			ln.Size = ln.CapHeight / 0.7
		case !inkBox.Empty():
			ln.Size = float64(inkBox.Dy()) // last resort, stated
		}
		if lpix > 0 {
			ln.Ink = chromaticInk(lr/float64(lpix), lg/float64(lpix), lb/float64(lpix))
		}
		ln.CellWidth = cellWidth(ln)
		// Reference height for rise/small-caps: median word
		// ink height (a superscript digit must not define
		// cap height for its own line).
		var heights []float64
		for _, m := range measures[i] {
			if m.pixels > 0 {
				heights = append(heights, float64(m.box.Dy()))
			}
		}
		refH := math.Max(ln.CapHeight, math.Max(ln.XHeight, medianFloat(heights)))
		for j := range ln.Words {
			wd := &ln.Words[j]
			m := measures[i][j]
			if m.pixels < 8 {
				continue
			}
			style := Style{Confidence: 0.55}
			if pageStroke > 0 && m.stroke > 0 {
				wd.Weight = m.stroke / pageStroke
				if wd.Weight >= 1.35 {
					style.Bold = true
					style.Confidence = math.Min(0.9, 0.55+0.35*(wd.Weight-1.35))
				} else if wd.Weight <= 1.15 {
					style.Confidence = math.Max(style.Confidence, 0.7)
				}
			}
			wd.Shear = m.shear
			if m.shear >= 0.12 {
				style.Italic = true
				style.Confidence = math.Max(style.Confidence,
					math.Min(0.85, 0.5+1.2*(m.shear-0.12)))
			} else if math.Abs(m.shear) <= 0.05 {
				style.Confidence = math.Max(style.Confidence, 0.65)
			}
			if isAllCaps(wd.Text) && refH > 0 {
				ratio := float64(m.box.Dy()) / refH
				onBaseline := ln.Baseline == 0 ||
					math.Abs(float64(m.box.Max.Y)-ln.Baseline) <= 0.12*refH
				if ratio >= 0.5 && ratio <= 0.88 && onBaseline && len(ln.Words) > 1 {
					style.SmallCaps = true
					style.Confidence = math.Max(style.Confidence, 0.65)
				}
			}
			wd.Style = style
			wd.Ink = chromaticInk(m.r, m.g, m.b)
			if ln.Baseline > 0 && refH > 0 {
				rise := ln.Baseline - float64(m.box.Max.Y)
				short := float64(m.box.Dy()) <= 0.75*refH
				if short && math.Abs(rise) > 0.15*refH {
					wd.Rise = rise
				}
			}
		}
	}
}

// chromaticInk is "#rrggbb" for clearly chromatic mean
// ink, "" for black/grey (unknown/black by contract).
func chromaticInk(r, g, b float64) string {
	mx := math.Max(r, math.Max(g, b))
	mn := math.Min(r, math.Min(g, b))
	if mx-mn < 40 {
		return ""
	}
	return fmt.Sprintf("#%02x%02x%02x",
		int(math.Round(r)), int(math.Round(g)), int(math.Round(b)))
}

// modeFloat is the most common value, binning within 1px
// (ink bottoms jitter by antialiasing); ties take the
// larger count, then the median of the winning bin.
func modeFloat(v []float64) float64 {
	best, bestN := 0.0, -1
	for _, c := range v {
		n := 0
		for _, x := range v {
			if math.Abs(x-c) <= 1 {
				n++
			}
		}
		if n > bestN {
			best, bestN = c, n
		}
	}
	return best
}

// isXHeightWord: letters only, all x-height lowercase
// (no ascenders bdfhklt, no descenders gjpqy, no i/j dots
// above x-height in most faces — i/j excluded).
func isXHeightWord(s string) bool {
	n := 0
	for _, r := range s {
		if !unicode.IsLetter(r) {
			return false
		}
		if !unicode.IsLower(r) || !containsRune("acemnorsuvwxz", r) {
			return false
		}
		n++
	}
	return n >= 2
}

func hasCapOrDigit(s string) bool {
	for _, r := range s {
		if unicode.IsUpper(r) || unicode.IsDigit(r) {
			return true
		}
	}
	return false
}

func containsRune(s string, r rune) bool {
	for _, c := range s {
		if c == r {
			return true
		}
	}
	return false
}

func isAllCaps(s string) bool {
	letters := 0
	for _, r := range s {
		if unicode.IsLetter(r) {
			letters++
			if !unicode.IsUpper(r) {
				return false
			}
		}
	}
	return letters >= 2
}

// cellWidth is the monospace character-cell width: median
// character advance (char start to next char start, word
// starts included with the space cell inferred) when
// advances are uniform. 0 for proportional or too few
// chars: unknown, not a guess.
func cellWidth(ln *Line) float64 {
	var starts []int
	for _, wd := range ln.Words {
		for _, c := range wd.Chars {
			starts = append(starts, c.Box.Min.X)
		}
	}
	if len(starts) < 8 {
		return 0
	}
	sort.Ints(starts)
	var adv []float64
	for i := 1; i < len(starts); i++ {
		d := float64(starts[i] - starts[i-1])
		if d > 0 {
			adv = append(adv, d)
		}
	}
	if len(adv) < 7 {
		return 0
	}
	med := medianFloat(adv)
	if med <= 0 {
		return 0
	}
	// Uniformity: most advances near the median or near a
	// small multiple of it (space cells, wide gaps in
	// dialogue measures are multiples, not evidence
	// against the grid).
	near := 0
	for _, d := range adv {
		k := math.Round(d / med)
		if k >= 1 && k <= 8 && math.Abs(d-k*med) <= 0.25*med {
			near++
		}
	}
	if float64(near)/float64(len(adv)) < 0.8 {
		return 0
	}
	return med
}
