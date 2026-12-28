package tompouce

// Page layout, make-it-work slice: find text lines on a clean
// scan by ink projection, split side-by-side columns apart,
// group lines into regions. No skew correction, no table or
// graphics classification yet — a ruled table or a photograph
// will come out as line-shaped ink and say so only by reading
// badly; Warnings name the heuristic so nobody mistakes this
// for traced Tesseract layout.
//
// Method:
//   - Row projection: maximal bands of rows containing ink,
//     merging bands separated by a gap of at most a quarter of
//     the smaller band's height (the dot of an i over its stem,
//     a detached accent), never merging real line spacing.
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
	ink := make([]bool, w*h)
	rowInk := make([]int, h)
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			if isInk(img.At(b.Min.X+x, b.Min.Y+y)) {
				ink[y*w+x] = true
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
			if gap <= max(1, min(prev.bottom-prev.top, bd.bottom-bd.top)/4) {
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
