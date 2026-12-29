package tompouce

import (
	"fmt"
	"image"
	"math/bits"
	"sort"
)

// Column slicing for connected vertical scripts (traditional
// Mongolian): letters join along a stem, so a connected
// component is a whole word, not a glyph. Each word column is
// sliced top-to-bottom by dynamic programming: every candidate
// slice is template-matched against positional templates
// (initial/medial/final/isolate, ligatures included), and the
// cheapest segmentation of the whole word wins. Cost is
// template distance with a heavy penalty past 0.30, so a tall
// slice that matches nothing well loses to honest letters.
//
// Columns progress left-to-right (DirectionVertical) or
// right-to-left (DirectionVerticalRTL); words within a column
// are separated by empty row gaps, letters are not.

// columnSliceUnknown is the distance over which a slice reads
// as □. Higher than the component-matching threshold: a slice
// includes stem tails and neighbour dots, so honest matches
// run farther (ga after ang in ᠮᠣᠩᠭᠣᠯ measures 0.55) while a
// foreign mark (an X) measures 0.67.
const columnSliceUnknown = 0.60

// normaliseBox scales ink into a fixed bitmap by box average:
// a cell is ink when more than ~37% of its source rectangle is
// ink (the bundled profile generator's Pillow BOX resize +
// threshold, matched here). Column slices need coverage
// weighting; point mapping (normalise) lets stem tails fill
// cells they barely touch.
func normaliseBox(ink map[image.Point]bool, box image.Rectangle) [templateSize][templateSize]bool {
	var bm [templateSize][templateSize]bool
	w, h := box.Dx(), box.Dy()
	if w == 0 || h == 0 {
		return bm
	}
	var count, area [templateSize][templateSize]int
	for y := box.Min.Y; y < box.Max.Y; y++ {
		cy := (y - box.Min.Y) * templateSize / h
		for x := box.Min.X; x < box.Max.X; x++ {
			cx := (x - box.Min.X) * templateSize / w
			area[cy][cx]++
			if ink[image.Pt(x, y)] {
				count[cy][cx]++
			}
		}
	}
	for cy := 0; cy < templateSize; cy++ {
		for cx := 0; cx < templateSize; cx++ {
			if area[cy][cx] > 0 && float64(count[cy][cx])/float64(area[cy][cx]) > 0.37 {
				bm[cy][cx] = true
			}
		}
	}
	return bm
}

// bitmapBits packs a template bitmap for popcount distance:
// the DP tries every slice height at every row, so matching
// is the hot loop (174 templates x ~20k slices a page).
func bitmapBits(bm [templateSize][templateSize]bool) [4]uint64 {
	var out [4]uint64
	for y := 0; y < templateSize; y++ {
		for x := 0; x < templateSize; x++ {
			if bm[y][x] {
				i := y*templateSize + x
				out[i/64] |= 1 << (i % 64)
			}
		}
	}
	return out
}

func bitsDistance(a, b [4]uint64) float64 {
	diff, union := 0, 0
	for i := range a {
		diff += bits.OnesCount64(a[i] ^ b[i])
		union += bits.OnesCount64(a[i] | b[i])
	}
	if union == 0 {
		return 1
	}
	return float64(diff) / float64(union)
}

// normaliseGrid is normaliseBox over a word-local ink grid
// (rows y0..y1, cols x0..x1): the DP hot loop cannot afford
// map lookups per pixel per candidate slice.
func normaliseGrid(grid [][]float64, x0, y0, x1, y1 int) [templateSize][templateSize]bool {
	var bm [templateSize][templateSize]bool
	w, h := x1-x0, y1-y0
	if w == 0 || h == 0 {
		return bm
	}
	// Exact box average: each pixel contributes darkness in
	// proportion to its overlap with each cell (Pillow BOX
	// resize in the generator), not whole-pixel assignment.
	var sum [templateSize][templateSize]float64
	for y := y0; y < y1; y++ {
		fy0 := float64(y-y0) * templateSize / float64(h)
		fy1 := float64(y-y0+1) * templateSize / float64(h)
		row := grid[y]
		for x := x0; x < x1; x++ {
			d := row[x]
			if d == 0 {
				continue
			}
			fx0 := float64(x-x0) * templateSize / float64(w)
			fx1 := float64(x-x0+1) * templateSize / float64(w)
			for cy := int(fy0); cy < templateSize && float64(cy) < fy1; cy++ {
				oy := min(fy1, float64(cy+1)) - max(fy0, float64(cy))
				for cx := int(fx0); cx < templateSize && float64(cx) < fx1; cx++ {
					ox := min(fx1, float64(cx+1)) - max(fx0, float64(cx))
					sum[cy][cx] += d * ox * oy
				}
			}
		}
	}
	// A fully inked cell sums to 1, so sum is average darkness.
	for cy := 0; cy < templateSize; cy++ {
		for cx := 0; cx < templateSize; cx++ {
			if sum[cy][cx] > 0.37 {
				bm[cy][cx] = true
			}
		}
	}
	return bm
}

type slicedGlyph struct {
	box    image.Rectangle // slice box, column width
	inkBox image.Rectangle
	cands  []candidate
	bm     [templateSize][templateSize]bool
	pos    string
	// rightDots counts small detached ink components right
	// of the stem: γ's dots, which q lacks.
	rightDots int
}

// matchBitmap returns the best candidate per label for a
// bitmap, restricted to templates of the given position
// (positionless templates match any, for hand-taught sheets).
func (p *Profile) matchBitmap(bm [templateSize][templateSize]bool, pos string, allowed map[rune]bool) []candidate {
	bmBits := bitmapBits(bm)
	if len(p.bits) != len(p.templates) {
		p.bits = make([][4]uint64, len(p.templates))
		for i, t := range p.templates {
			p.bits[i] = bitmapBits(t.Bitmap)
		}
	}
	best := map[string]candidate{}
	for ti, t := range p.templates {
		if t.Position != "" && t.Position != pos {
			continue
		}
		if allowed != nil && !allowed[t.Rune] {
			continue
		}
		d := bitsDistance(bmBits, p.bits[ti])
		label := t.Gloss
		if label == "" {
			label = string(t.Rune)
		}
		if cur, ok := best[label]; !ok || d < cur.dist {
			best[label] = candidate{r: t.Rune, dist: d, system: t.System, gloss: label, script: label}
		}
	}
	out := make([]candidate, 0, len(best))
	for _, c := range best {
		out = append(out, c)
	}
	sort.Slice(out, func(i, j int) bool {
		if out[i].dist != out[j].dist {
			return out[i].dist < out[j].dist
		}
		return out[i].gloss < out[j].gloss
	})
	return out
}

// matchBest is matchBitmap's winner only, no map or sort:
// DP cost needs nothing else, and alternatives are recomputed
// for the winning segmentation.
func (p *Profile) matchBest(bm [templateSize][templateSize]bool, pos string, allowed map[rune]bool) (candidate, bool) {
	bmBits := bitmapBits(bm)
	if len(p.bits) != len(p.templates) {
		p.bits = make([][4]uint64, len(p.templates))
		for i, t := range p.templates {
			p.bits[i] = bitmapBits(t.Bitmap)
		}
	}
	var best candidate
	ok := false
	for ti, t := range p.templates {
		if t.Position != "" && t.Position != pos {
			continue
		}
		if allowed != nil && !allowed[t.Rune] {
			continue
		}
		d := bitsDistance(bmBits, p.bits[ti])
		if !ok || d < best.dist {
			label := t.Gloss
			if label == "" {
				label = string(t.Rune)
			}
			best = candidate{r: t.Rune, dist: d, system: t.System, gloss: label, script: label}
			ok = true
		}
	}
	return best, ok
}

// sliceWord segments one word column into letter slices by DP.
func (p *Profile) sliceWord(ink map[image.Point]bool, dark map[image.Point]float64, box image.Rectangle, allowed map[rune]bool) []slicedGlyph {
	h, w := box.Dy(), box.Dx()
	minH := max(8, w/5)
	maxH := max(minH+1, w*120/100)
	rowMin := make([]int, h)
	rowMax := make([]int, h)
	for i := range rowMin {
		rowMin[i] = box.Max.X
		rowMax[i] = box.Min.X - 1
	}
	grid := make([][]float64, h)
	for i := range grid {
		grid[i] = make([]float64, w)
	}
	for pt := range ink {
		if pt.Y >= box.Min.Y && pt.Y < box.Max.Y && pt.X >= box.Min.X && pt.X < box.Max.X {
			r := pt.Y - box.Min.Y
			rowMin[r] = min(rowMin[r], pt.X)
			rowMax[r] = max(rowMax[r], pt.X)
			grid[r][pt.X-box.Min.X] = dark[pt]
		}
	}
	type state struct {
		cost float64
		prev int
		g    slicedGlyph
		ok   bool
	}
	dp := make([]state, h+1)
	dp[0].ok = true
	for y := 0; y < h; y++ {
		if !dp[y].ok {
			continue
		}
		for segH := minH; segH <= maxH && y+segH <= h; segH++ {
			y2 := y + segH
			x0, x1 := box.Max.X, box.Min.X-1
			ty0, ty1 := -1, -1
			for r := y; r < y2; r++ {
				if rowMax[r] >= rowMin[r] {
					x0 = min(x0, rowMin[r])
					x1 = max(x1, rowMax[r])
					if ty0 < 0 {
						ty0 = r
					}
					ty1 = r
				}
			}
			if ty0 < 0 {
				continue
			}
			segBox := image.Rect(x0, box.Min.Y+ty0, x1+1, box.Min.Y+ty1+1)
			bm := normaliseGrid(grid, x0-box.Min.X, ty0, x1+1-box.Min.X, ty1+1)
			pos := "med"
			switch {
			case y == 0 && y2 == h:
				pos = "iso"
			case y == 0:
				pos = "init"
			case y2 == h:
				pos = "fin"
			}
			best, ok := p.matchBest(bm, pos, allowed)
			if !ok {
				continue
			}
			d := best.dist
			cost := dp[y].cost + d + max(0.0, d-0.30)*4 + 0.03
			if !dp[y2].ok || cost < dp[y2].cost {
				dp[y2] = state{cost: cost, prev: y, ok: true, g: slicedGlyph{
					box:    image.Rect(box.Min.X, box.Min.Y+y, box.Max.X, box.Min.Y+y2),
					inkBox: segBox,
					cands:  []candidate{best},
					bm:     bm,
					pos:    pos,
				}}
			}
		}
	}
	if !dp[h].ok {
		return nil
	}
	var out []slicedGlyph
	for y := h; y > 0; {
		out = append(out, dp[y].g)
		y = dp[y].prev
	}
	sort.Slice(out, func(i, j int) bool { return out[i].box.Min.Y < out[j].box.Min.Y })
	for i := range out {
		out[i].cands = p.matchBitmap(out[i].bm, out[i].pos, allowed)
		out[i].rightDots = countRightDots(grid, box,
			out[i].box.Min.Y-box.Min.Y, out[i].box.Max.Y-box.Min.Y)
	}
	return out
}

// countRightDots counts small detached components right of
// the stem column in a slice: γ carries dots there, q does
// not, and template distance alone nearly ties them when the
// slice also carries the previous letter's dots.
func countRightDots(grid [][]float64, box image.Rectangle, y0, y1 int) int {
	w := box.Dx()
	colInk := make([]int, w)
	for y := y0; y < y1; y++ {
		for x := 0; x < w; x++ {
			if grid[y][x] > 0.5 {
				colInk[x]++
			}
		}
	}
	stem := 0
	for x := range colInk {
		if colInk[x] > colInk[stem] {
			stem = x
		}
	}
	seen := make([][]bool, y1-y0)
	for i := range seen {
		seen[i] = make([]bool, w)
	}
	dots := 0
	for y := y0; y < y1; y++ {
		for x := stem + 6; x < w; x++ {
			if grid[y][x] <= 0.5 || seen[y-y0][x] {
				continue
			}
			// Flood one component.
			minX, maxX, minY, maxY, n := x, x, y, y, 0
			stack := []image.Point{{x, y}}
			seen[y-y0][x] = true
			for len(stack) > 0 {
				pt := stack[len(stack)-1]
				stack = stack[:len(stack)-1]
				n++
				minX, maxX = min(minX, pt.X), max(maxX, pt.X)
				minY, maxY = min(minY, pt.Y), max(maxY, pt.Y)
				for dy := -1; dy <= 1; dy++ {
					for dx := -1; dx <= 1; dx++ {
						nx, ny := pt.X+dx, pt.Y+dy
						if nx > stem+5 && nx < w && ny >= y0 && ny < y1 &&
							!seen[ny-y0][nx] && grid[ny][nx] > 0.5 {
							seen[ny-y0][nx] = true
							stack = append(stack, image.Point{nx, ny})
						}
					}
				}
			}
			if maxX-minX < w/4 && maxY-minY < (y1-y0)/2 && n > 4 {
				dots++
			}
		}
	}
	return dots
}

// Mongolian inherent ambiguities: some letter pairs share one
// glyph in a position (o/u, ö/ü, medial a/e, final a/e/n,
// q/γ, final ya/i). A Mongolian reader resolves them from
// vowel harmony and context; resolveMongolian does the same
// where the rule is mechanical, and leaves the rest as
// canonical letter + alternatives, named in Warnings.
var (
	mongBackVowels  = map[rune]bool{'ᠠ': true, 'ᠣ': true, 'ᠤ': true}
	mongFrontVowels = map[rune]bool{'ᠡ': true, 'ᠥ': true, 'ᠦ': true, 'ᠧ': true}
	mongVowels      = map[rune]bool{
		'ᠠ': true, 'ᠡ': true, 'ᠢ': true, 'ᠣ': true,
		'ᠤ': true, 'ᠥ': true, 'ᠦ': true, 'ᠧ': true,
	}
)

// resolveMongolian picks the harmony/context letter among
// near-tied candidates of one word, in place on the chosen
// index per glyph. Returns how many glyphs were ambiguous.
func resolveMongolian(glyphs []slicedGlyph, chosen []int) int {
	// Harmony from unambiguous vowels in the word.
	back, front := false, false
	for i, g := range glyphs {
		for _, r := range g.cands[chosen[i]].gloss {
			if mongBackVowels[r] {
				back = true
			}
			if mongFrontVowels[r] {
				front = true
			}
		}
	}
	ambiguous := 0
	pick := func(i int, want rune) {
		for j, c := range glyphs[i].cands {
			if []rune(c.gloss)[0] == want && len([]rune(c.gloss)) == 1 &&
				c.dist <= glyphs[i].cands[chosen[i]].dist+0.03 {
				chosen[i] = j
				return
			}
		}
	}
	for i, g := range glyphs {
		label := []rune(g.cands[chosen[i]].gloss)
		if len(label) != 1 {
			continue
		}
		r := label[0]
		last := i == len(glyphs)-1
		switch {
		case r == 'ᠠ' || r == 'ᠡ':
			// a/e tooth; final a/e/n share a glyph too.
			if last && i > 0 {
				prev := []rune(glyphs[i-1].cands[chosen[i-1]].gloss)
				if mongVowels[prev[len(prev)-1]] {
					pick(i, 'ᠨ')
					ambiguous++
					continue
				}
			}
			if front && !back {
				pick(i, 'ᠡ')
			} else if back && !front {
				pick(i, 'ᠠ')
			}
			ambiguous++
		case r == 'ᠨ' && last && i > 0:
			prev := []rune(glyphs[i-1].cands[chosen[i-1]].gloss)
			if !mongVowels[prev[len(prev)-1]] {
				if front && !back {
					pick(i, 'ᠡ')
				} else {
					pick(i, 'ᠠ')
				}
			}
			ambiguous++
		case r == 'ᠬ' || r == 'ᠭ':
			// Dots distinguish q/γ medially; word-finally
			// the glyphs converge and front/neutral words
			// take γ (ᠪᠢᠴᠢᠭ bičig).
			if last && !back {
				pick(i, 'ᠭ')
			} else if g.rightDots > 0 {
				pick(i, 'ᠭ')
			}
			ambiguous++
		case r == 'ᠣ' || r == 'ᠤ' || r == 'ᠥ' || r == 'ᠦ':
			// o/u and ö/ü share glyphs; canonical o/ö,
			// the other stays in Alternatives.
			if r == 'ᠤ' {
				pick(i, 'ᠣ')
			}
			if r == 'ᠦ' {
				pick(i, 'ᠥ')
			}
			ambiguous++
		case (r == 'ᠶ' || r == 'ᠢ') && last:
			ambiguous++
		}
	}
	return ambiguous
}

// readColumnSlice is Read with a ColumnSlice profile: find
// columns by x-projection, words by empty row gaps, slice
// each word, assemble lines (columns) of words.
func (o *OCR) readColumnSlice(img image.Image, opts *Options, p *Profile, area image.Rectangle) *Page {
	area = area.Intersect(img.Bounds())
	ink := map[image.Point]bool{}
	dark := map[image.Point]float64{}
	for y := area.Min.Y; y < area.Max.Y; y++ {
		for x := area.Min.X; x < area.Max.X; x++ {
			// Darkness 0..1 (alpha over white), matching the
			// generator's grayscale box average.
			r, g, b, a := img.At(x, y).RGBA()
			if a == 0 {
				continue
			}
			lum := float64(299*r+587*g+114*b) / 1000 / 65535
			d := (1 - lum) * float64(a) / 65535
			if d > 0.37 {
				dark[image.Pt(x, y)] = d
			}
			if inkAt(img, x, y) {
				ink[image.Pt(x, y)] = true
			}
		}
	}
	var allowed map[rune]bool
	if opts != nil && (opts.Charset != "" || opts.Blacklist != "") {
		allowed = map[rune]bool{}
		for _, r := range p.Charset {
			allowed[r] = true
		}
		if opts.Charset != "" {
			allowed = map[rune]bool{}
			for _, r := range opts.Charset {
				allowed[r] = true
			}
		}
		for _, r := range opts.Blacklist {
			delete(allowed, r)
		}
	}
	nAlt := 3
	if opts != nil && opts.Alternatives > 0 {
		nAlt = opts.Alternatives
	}

	// Column bands by x-projection; merge bands separated by
	// less than half the narrower band (dots sit left of the
	// stem, inside the column's x-range on a full page, but a
	// short column can split).
	colInk := make([]bool, area.Dx())
	for pt := range ink {
		colInk[pt.X-area.Min.X] = true
	}
	type band struct{ x0, x1 int }
	var bands []band
	for x := 0; x < len(colInk); {
		if !colInk[x] {
			x++
			continue
		}
		x0 := x
		for x < len(colInk) && colInk[x] {
			x++
		}
		bands = append(bands, band{area.Min.X + x0, area.Min.X + x})
	}
	for merged := true; merged && len(bands) > 1; {
		merged = false
		for i := 0; i+1 < len(bands); i++ {
			gap := bands[i+1].x0 - bands[i].x1
			narrow := min(bands[i].x1-bands[i].x0, bands[i+1].x1-bands[i+1].x0)
			if gap*2 < narrow {
				bands[i].x1 = bands[i+1].x1
				bands = append(bands[:i+1], bands[i+2:]...)
				merged = true
				break
			}
		}
	}
	if p.Direction == DirectionVerticalRTL {
		for i, j := 0, len(bands)-1; i < j; i, j = i+1, j-1 {
			bands[i], bands[j] = bands[j], bands[i]
		}
	}

	matched, unknown, ambiguous := 0, 0, 0
	var lines []Line
	for _, b := range bands {
		// Word bands by empty rows inside the column. The
		// stem is continuous within a word, so any empty row
		// run is a word gap; require a run taller than a
		// quarter column width to ignore broken print.
		rowInk := make([]bool, area.Dy())
		for pt := range ink {
			if pt.X >= b.x0 && pt.X < b.x1 {
				rowInk[pt.Y-area.Min.Y] = true
			}
		}
		gapMin := max(4, (b.x1-b.x0)/4)
		var words []image.Rectangle
		y := 0
		for y < len(rowInk) {
			if !rowInk[y] {
				y++
				continue
			}
			y0, y1, gap := y, y, 0
			for y < len(rowInk) {
				if rowInk[y] {
					y1 = y
					gap = 0
				} else {
					gap++
					if gap >= gapMin {
						break
					}
				}
				y++
			}
			words = append(words, image.Rect(b.x0, area.Min.Y+y0, b.x1, area.Min.Y+y1+1))
		}
		line := Line{Direction: p.Direction, Lang: p.Language, Size: float64(b.x1 - b.x0), Block: -1, Column: -1}
		for _, wb := range words {
			glyphs := p.sliceWord(ink, dark, wb, allowed)
			word := Word{Box: wb, Lang: p.Language}
			if len(glyphs) == 0 {
				word.Text = "□"
				word.Transcription = "□"
				word.ScriptText = "□"
				word.Chars = []Char{{Text: "□", Transcription: "□", ScriptText: "□",
					Box: wb, Alternatives: []Alternative{}}}
				unknown++
				line.Words = append(line.Words, word)
				line.Box = line.Box.Union(wb)
				continue
			}
			chosen := make([]int, len(glyphs))
			if p.Script == "Mongolian" {
				ambiguous += resolveMongolian(glyphs, chosen)
			}
			confSum := 0.0
			for i, g := range glyphs {
				c := g.cands[chosen[i]]
				ch := Char{Box: g.inkBox, Alternatives: []Alternative{}}
				alt := func(cc candidate) Alternative {
					return Alternative{
						Text: cc.gloss, Transcription: cc.gloss,
						ScriptText: cc.scriptText(),
						Score:      -cc.dist, Confidence: 1 - cc.dist,
					}
				}
				if c.dist > columnSliceUnknown {
					ch.Text, ch.Transcription, ch.ScriptText = "□", "□", "□"
					ch.Confidence = (1 - c.dist) * 0.5
					unknown++
				} else {
					ch.Text, ch.Transcription = c.gloss, c.gloss
					ch.ScriptText = c.scriptText()
					ch.Confidence = 1 - c.dist
					matched++
				}
				for j, cc := range g.cands {
					if j == chosen[i] || len(ch.Alternatives) >= nAlt {
						continue
					}
					ch.Alternatives = append(ch.Alternatives, alt(cc))
				}
				confSum += ch.Confidence
				word.Text += ch.Text
				word.Transcription += ch.Transcription
				word.ScriptText += ch.ScriptText
				word.Chars = append(word.Chars, ch)
			}
			word.Confidence = confSum / float64(len(glyphs))
			line.Words = append(line.Words, word)
			line.Box = line.Box.Union(wb)
		}
		if len(line.Words) > 0 {
			lines = append(lines, line)
		}
	}

	warnings := []string{fmt.Sprintf(
		"read by column-slice template matching (%s %s profile, %d templates): few-shot identification, not a trained model",
		p.Language, p.Script, len(p.templates))}
	total := matched + unknown
	if total == 0 {
		warnings = append(warnings, "no glyphs segmented on the page")
	} else {
		warnings = append(warnings, fmt.Sprintf(
			"glyph coverage %d/%d matched, %d unknown (□)", matched, total, unknown))
	}
	if ambiguous > 0 {
		warnings = append(warnings, fmt.Sprintf(
			"%d glyphs are inherently ambiguous in Mongolian script (o/u, ö/ü, a/e, final a/e/n, q/γ, final ya/i share glyphs); vowel harmony and context resolved what they could, canonical letters elsewhere, alternatives on each char",
			ambiguous))
	}
	warnings = append(warnings, p.Warnings...)
	page := &Page{
		Bounds:   img.Bounds(),
		DPI:      opts.dpi(),
		Language: p.Language,
		Warnings: warnings,
	}
	if opts != nil {
		page.OutputForm = opts.OutputForm
	}
	if len(lines) > 0 {
		box := lines[0].Box
		for _, l := range lines[1:] {
			box = box.Union(l.Box)
		}
		page.Regions = []Region{{
			Kind: RegionText, Box: box, Lines: lines,
			Lang: p.Language, Order: 0,
		}}
	}
	return page
}
