package tompouce

import (
	"context"
	"encoding/json"
	"fmt"
	"image"
	"io"
	"sort"
	"strings"
	"unicode"
)

// Reference-sheet reading is the bottom rung of the best-effort
// ladder: a script with no language model and no script model
// (traditional Mongolian, Coptic, a local or house script) can
// still be read, better than nothing, from sheets the user
// provides — an alphabet chart, or a sample page with its known
// transcription. Learn turns sheets into a Profile of glyph
// templates; Read with that profile identifies glyphs on the fly
// by template matching.
//
// Honest bounds: this is few-shot template matching, not a
// trained model. It segments separated print glyphs by connected
// components, so connected or cursive scripts segment poorly
// that way; ColumnSlice profiles (traditional Mongolian,
// letters joined along a stem) slice word columns by dynamic
// programming instead (columnslice.go). A
// reference in the same font at a similar size works best.
// Unknown glyphs come out as □ with box, low confidence and
// nearest alternatives: located and flagged, never dropped,
// never silently guessed.

// ReferenceKind is what a reference sheet is.
type ReferenceKind int

const (
	// ReferenceChart is an alphabet sheet: glyphs in reading
	// order, Charset naming them in the same order.
	ReferenceChart ReferenceKind = iota
	// ReferenceSample is a page or line image with its known
	// transcription in Text; glyphs zip with the text's
	// non-space runes in reading order.
	ReferenceSample
)

func (k ReferenceKind) String() string {
	switch k {
	case ReferenceChart:
		return "chart"
	case ReferenceSample:
		return "sample"
	}
	return fmt.Sprintf("reference(%d)", int(k))
}

// Reference is one user-provided sheet to learn a script from.
type Reference struct {
	Kind ReferenceKind
	// Image is the sheet. Required.
	Image image.Image
	// Text is the known transcription (ReferenceSample).
	Text string
	// Charset names the chart's glyphs in reading order
	// (ReferenceChart); whitespace is ignored. For a sample it
	// may name the full charset, so Profile can report which
	// runes no sheet covered yet.
	Charset string
	// Language is the BCP 47 tag ("mn-Mong"), Script the script
	// name ("Mongolian"). Either may be empty; the profile
	// carries what the sheets agree on.
	Language string
	Script   string
	// Direction is the sheet's writing direction. Traditional
	// Mongolian is DirectionVertical: glyphs top-to-bottom,
	// columns left-to-right.
	Direction Direction
	// ClusterGlyphs merges nearby connected components into one
	// glyph before matching: logographs like sitelen pona are
	// often several detached strokes (63 of 148 nasin-nanpa
	// glyphs), and component-per-glyph segmentation shreds
	// them. Clustering needs glyphs spaced wider than their
	// internal gaps — a chart or spaced print; tightly-set
	// text stays ambiguous and is a documented bound.
	ClusterGlyphs bool
	// Gloss names what a glyph rune means as a word, for
	// logographic scripts where one glyph is one word and the
	// charset rune is a private-use codepoint: sitelen pona
	// U+F1954 -> "pona". Read returns the gloss as the word
	// (and char) text, never the PUA rune; each glossed glyph
	// is its own word. Nil for ordinary alphabetic profiles.
	Gloss map[rune]string
	// ColumnSlice marks a connected vertical script: Read
	// slices each word column top-to-bottom (DP over template
	// distances, positional templates) instead of segmenting
	// connected components, which are whole words there.
	// Templates learned from sheets are box-normalised to
	// match the slicer; positional variants come from a
	// generated profile (profiles/generate_mongolian.py).
	ColumnSlice bool
}

// glyphTemplate is one learned glyph: a normalised bitmap plus
// the aspect ratio normalisation threw away.
type glyphTemplate struct {
	Rune   rune
	Bitmap [templateSize][templateSize]bool
	Aspect float64 // width / height of the source glyph box
	// System is the tag of the profile this template came from
	// ("tok-Qabp"), stamped by Learn/UnionProfiles so a union
	// recogniser can attribute each glyph to its system.
	System string
	// Gloss is this template's word (logographs), carried per
	// template because union systems may reuse a rune for a
	// different word. "" falls back to Profile.Gloss.
	Gloss string
	// Position is the letter position this template shows:
	// "init", "med", "fin" or "iso" for column-slice scripts
	// whose letters change shape by position; "" matches any.
	// Gloss then carries the letter(s) the slice reads as,
	// ligatures included (ba+vowel is one slice, two letters).
	Position string
}

const templateSize = 16

// unknownDistance is the normalised template distance over which
// a glyph is reported as □ instead of a guess.
const unknownDistance = 0.35

// Profile is a script learned from reference sheets: glyph
// templates plus what they cover. It is saveable (Save/LoadProfile,
// versioned JSON) so a taught script survives sessions and can be
// shared — teach Mongolian once, everyone reads it.
type Profile struct {
	Language  string
	Script    string
	Direction Direction
	// ClusterGlyphs and Gloss carry the Reference meanings:
	// cluster detached strokes into glyphs, and gloss glyph
	// runes to words (logographs). See Reference.
	ClusterGlyphs bool
	Gloss         map[rune]string
	// ColumnSlice carries the Reference meaning: slice word
	// columns instead of segmenting components.
	ColumnSlice bool
	// Union marks a merged multi-system profile (UnionProfiles):
	// templates carry their system, matches attribute per glyph,
	// and line/page language is the vote of confident glyphs.
	// Systems lists the member tags in union order.
	Union   bool
	Systems []string
	// Charset is every rune the sheets named, in first-seen order.
	Charset []rune
	// Warnings are caveats from learning, as text.
	Warnings []string

	templates []glyphTemplate
	bits      [][4]uint64 // cached template bitmaps, column slice
}

// TemplateCount is how many glyph templates the profile holds
// for r (0: not covered).
func (p *Profile) TemplateCount(r rune) int {
	n := 0
	for _, t := range p.templates {
		if t.Rune == r {
			n++
		}
	}
	return n
}

// Glyphs is the total number of learned glyph templates.
func (p *Profile) Glyphs() int { return len(p.templates) }

// Missing is the charset runes no sheet covered with a glyph.
func (p *Profile) Missing() []rune {
	var out []rune
	for _, r := range p.Charset {
		if p.TemplateCount(r) == 0 {
			out = append(out, r)
		}
	}
	return out
}

// Coverage is the fraction of the charset with at least one
// template, 0..1 (1 when the charset is empty).
func (p *Profile) Coverage() float64 {
	if len(p.Charset) == 0 {
		return 1
	}
	return float64(len(p.Charset)-len(p.Missing())) / float64(len(p.Charset))
}

// gloss is the word a glyph rune means, or the rune itself
// when the profile has no gloss for it.
func (p *Profile) gloss(r rune) string {
	if w, ok := p.Gloss[r]; ok {
		return w
	}
	return string(r)
}

// Learn builds a Profile from reference sheets. Glyphs are
// segmented by connected components in reading order and zipped
// with the runes the sheet names; a count mismatch is an error
// with both counts, never a silent misalignment — a shifted zip
// would teach every glyph the wrong name.
func Learn(ctx context.Context, refs []Reference) (*Profile, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if len(refs) == 0 {
		return nil, fmt.Errorf("%w: no reference sheets", ErrInvalidOptions)
	}
	p := &Profile{}
	seen := map[rune]bool{}
	addCharset := func(rs []rune) {
		for _, r := range rs {
			if !seen[r] {
				seen[r] = true
				p.Charset = append(p.Charset, r)
			}
		}
	}
	for i, ref := range refs {
		if err := checkImage(ref.Image); err != nil {
			return nil, fmt.Errorf("reference %d (%s): %w", i, ref.Kind, err)
		}
		var runes []rune
		switch ref.Kind {
		case ReferenceChart:
			runes = nonSpaceRunes(ref.Charset)
			if len(runes) == 0 {
				return nil, fmt.Errorf("%w: reference %d chart has empty Charset", ErrInvalidOptions, i)
			}
			addCharset(runes)
		case ReferenceSample:
			runes = nonSpaceRunes(ref.Text)
			if len(runes) == 0 {
				return nil, fmt.Errorf("%w: reference %d sample has empty Text", ErrInvalidOptions, i)
			}
			addCharset(nonSpaceRunes(ref.Charset))
			addCharset(runes)
		default:
			return nil, fmt.Errorf("%w: reference %d kind %d", ErrInvalidOptions, i, int(ref.Kind))
		}
		if p.Language == "" {
			p.Language = ref.Language
		} else if ref.Language != "" && ref.Language != p.Language {
			p.Warnings = append(p.Warnings, fmt.Sprintf(
				"reference %d language %q differs from %q; keeping %q", i, ref.Language, p.Language, p.Language))
		}
		if p.Script == "" {
			p.Script = ref.Script
		} else if ref.Script != "" && ref.Script != p.Script {
			p.Warnings = append(p.Warnings, fmt.Sprintf(
				"reference %d script %q differs from %q; keeping %q", i, ref.Script, p.Script, p.Script))
		}
		dir := ref.Direction
		if dir == DirectionUnknown {
			dir = DirectionLTR
		}
		if p.Direction == DirectionUnknown {
			p.Direction = dir
		} else if dir != p.Direction {
			p.Warnings = append(p.Warnings, fmt.Sprintf(
				"reference %d direction differs from earlier sheets; segmenting it in its own direction", i))
		}
		if ref.ClusterGlyphs {
			p.ClusterGlyphs = true
		}
		if ref.ColumnSlice {
			p.ColumnSlice = true
		}
		for r, w := range ref.Gloss {
			if p.Gloss == nil {
				p.Gloss = map[rune]string{}
			}
			p.Gloss[r] = w
		}
		glyphs := segmentGlyphs(ref.Image, ref.Image.Bounds(), dir, ref.ClusterGlyphs)
		if len(glyphs) != len(runes) {
			return nil, fmt.Errorf(
				"reference %d (%s): segmented %d glyphs but sheet names %d runes; refusing to misalign",
				i, ref.Kind, len(glyphs), len(runes))
		}
		for j, g := range glyphs {
			sys := ref.Language
			if sys == "" {
				sys = p.Language
			}
			bm := normalise(g)
			if ref.ColumnSlice {
				bm = normaliseBox(g.ink, g.box)
			}
			p.templates = append(p.templates, glyphTemplate{
				Rune:   runes[j],
				Bitmap: bm,
				Aspect: aspect(g.box),
				System: sys,
				Gloss:  ref.Gloss[runes[j]],
			})
		}
	}
	if p.Direction == DirectionUnknown {
		p.Direction = DirectionLTR
	}
	if missing := p.Missing(); len(missing) > 0 {
		p.Warnings = append(p.Warnings, fmt.Sprintf(
			"charset runes with no glyph on any sheet: %s", string(missing)))
	}
	return p, nil
}

// UnionProfiles merges profiles into one recogniser over all
// their systems at once: the split between related scripts is
// a suggestion, not a wall. Each template keeps its system tag
// (its source profile's Language) and gloss; a match returns
// word plus system, mixed-system pages read per glyph, and
// line/page language is attributed by vote of confident
// glyphs (see readProfile). Adding a system later is just
// adding its profile here. Directions must agree; clustering
// is on if any member needs it.
func UnionProfiles(profiles ...*Profile) (*Profile, error) {
	if len(profiles) == 0 {
		return nil, fmt.Errorf("%w: no profiles to union", ErrInvalidOptions)
	}
	u := &Profile{Union: true}
	seenRune := map[rune]bool{}
	for _, p := range profiles {
		if p == nil {
			return nil, fmt.Errorf("%w: nil profile in union", ErrInvalidOptions)
		}
		if u.Direction == DirectionUnknown {
			u.Direction = p.Direction
		} else if p.Direction != DirectionUnknown && p.Direction != u.Direction {
			return nil, fmt.Errorf("%w: union profiles disagree on direction", ErrInvalidOptions)
		}
		if p.ClusterGlyphs {
			u.ClusterGlyphs = true
		}
		if p.Language != "" {
			u.Systems = append(u.Systems, p.Language)
		}
		for _, r := range p.Charset {
			if !seenRune[r] {
				seenRune[r] = true
				u.Charset = append(u.Charset, r)
			}
		}
		for r, w := range p.Gloss {
			if u.Gloss == nil {
				u.Gloss = map[rune]string{}
			}
			if cur, ok := u.Gloss[r]; !ok || cur == w {
				u.Gloss[r] = w
			}
			// Conflicting gloss for a shared rune: templates
			// carry their own gloss, the map keeps the first.
		}
		for _, t := range p.templates {
			if t.System == "" {
				t.System = p.Language
			}
			if t.Gloss == "" {
				t.Gloss = p.Gloss[t.Rune]
			}
			u.templates = append(u.templates, t)
		}
		u.Warnings = append(u.Warnings, p.Warnings...)
	}
	if u.Direction == DirectionUnknown {
		u.Direction = DirectionLTR
	}
	return u, nil
}

func joinComma(parts []string) string { return strings.Join(parts, ", ") }

func nonSpaceRunes(s string) []rune {
	var out []rune
	for _, r := range s {
		if !unicode.IsSpace(r) {
			out = append(out, r)
		}
	}
	return out
}

func aspect(b image.Rectangle) float64 {
	if b.Dy() == 0 {
		return 1
	}
	return float64(b.Dx()) / float64(b.Dy())
}

// glyph is one segmented connected component.
type glyph struct {
	box  image.Rectangle
	ink  map[image.Point]bool
	line int // reading-order line/column index, set by grouping
}

// segmentGlyphs finds connected ink components in area and
// returns them in reading order for dir, grouped into lines
// (rows, or columns when vertical).
func segmentGlyphs(img image.Image, area image.Rectangle, dir Direction, cluster bool) []glyph {
	area = area.Intersect(img.Bounds())
	ink := map[image.Point]bool{}
	for y := area.Min.Y; y < area.Max.Y; y++ {
		for x := area.Min.X; x < area.Max.X; x++ {
			if inkAt(img, x, y) {
				ink[image.Pt(x, y)] = true
			}
		}
	}
	var glyphs []glyph
	for len(ink) > 0 {
		var seed image.Point
		for pt := range ink {
			seed = pt
			break
		}
		g := glyph{box: image.Rect(seed.X, seed.Y, seed.X+1, seed.Y+1), ink: map[image.Point]bool{}}
		stack := []image.Point{seed}
		delete(ink, seed)
		for len(stack) > 0 {
			pt := stack[len(stack)-1]
			stack = stack[:len(stack)-1]
			g.ink[pt] = true
			g.box = g.box.Union(image.Rect(pt.X, pt.Y, pt.X+1, pt.Y+1))
			for dy := -1; dy <= 1; dy++ {
				for dx := -1; dx <= 1; dx++ {
					n := image.Pt(pt.X+dx, pt.Y+dy)
					if ink[n] {
						delete(ink, n)
						stack = append(stack, n)
					}
				}
			}
		}
		// Single stray pixels are noise, not glyphs; a real
		// one-pixel glyph (a dot) joins its letter's component
		// or is lost — documented bound of component matching.
		if len(g.ink) >= 2 {
			glyphs = append(glyphs, g)
		}
	}
	if cluster {
		glyphs = clusterGlyphs(glyphs)
	}
	return orderGlyphs(glyphs, dir)
}

// clusterGlyphs merges connected components that belong to one
// glyph: boxes expanded by a fraction of the typical glyph
// size overlap. The scale is the 90th-percentile component
// height (full-size strokes dominate a logograph chart; dots
// are the minority), and expansion is 17% of it per side, so
// internal gaps up to ~34% of glyph height merge while glyphs
// spaced wider than that stay separate.
func clusterGlyphs(glyphs []glyph) []glyph {
	if len(glyphs) < 2 {
		return glyphs
	}
	heights := make([]int, len(glyphs))
	for i, g := range glyphs {
		heights[i] = g.box.Dy()
	}
	sort.Ints(heights)
	scale := float64(heights[len(heights)*9/10])
	pad := int(scale * 0.17)
	if pad < 1 {
		pad = 1
	}
	merged := true
	for merged {
		merged = false
	outer:
		for i := range glyphs {
			for j := i + 1; j < len(glyphs); j++ {
				a := glyphs[i].box.Inset(-pad)
				if a.Overlaps(glyphs[j].box.Inset(-pad)) {
					glyphs[i].box = glyphs[i].box.Union(glyphs[j].box)
					for pt := range glyphs[j].ink {
						glyphs[i].ink[pt] = true
					}
					glyphs = append(glyphs[:j], glyphs[j+1:]...)
					merged = true
					break outer
				}
			}
		}
	}
	return glyphs
}

// orderGlyphs groups glyphs into lines/columns and sorts each
// group in reading order, stamping glyph.line.
func orderGlyphs(glyphs []glyph, dir Direction) []glyph {
	vertical := dir == DirectionVertical || dir == DirectionVerticalRTL
	// Cluster by overlap on the cross axis (y for rows, x for
	// columns): glyphs whose cross spans overlap by at least
	// half the smaller span share a line.
	sort.Slice(glyphs, func(i, j int) bool {
		if vertical {
			return glyphs[i].box.Min.X < glyphs[j].box.Min.X
		}
		return glyphs[i].box.Min.Y < glyphs[j].box.Min.Y
	})
	var lines [][]glyph
	for _, g := range glyphs {
		placed := false
		for li := range lines {
			// Compare against the line's span so far.
			span := lines[li][0].box
			for _, o := range lines[li][1:] {
				span = span.Union(o.box)
			}
			if crossOverlap(g.box, span, vertical) {
				lines[li] = append(lines[li], g)
				placed = true
				break
			}
		}
		if !placed {
			lines = append(lines, []glyph{g})
		}
	}
	// Order lines: rows top-to-bottom; columns left-to-right,
	// or right-to-left for vertical RTL (Japanese).
	sort.SliceStable(lines, func(i, j int) bool {
		a, b := lines[i][0].box, lines[j][0].box
		if vertical {
			if dir == DirectionVerticalRTL {
				return a.Min.X > b.Min.X
			}
			return a.Min.X < b.Min.X
		}
		return a.Min.Y < b.Min.Y
	})
	var out []glyph
	for li, line := range lines {
		sort.SliceStable(line, func(i, j int) bool {
			a, b := line[i].box, line[j].box
			switch dir {
			case DirectionRTL:
				return a.Min.X > b.Min.X
			case DirectionVertical, DirectionVerticalRTL:
				return a.Min.Y < b.Min.Y
			default:
				return a.Min.X < b.Min.X
			}
		})
		for _, g := range line {
			g.line = li
			out = append(out, g)
		}
	}
	return out
}

func crossOverlap(a, b image.Rectangle, vertical bool) bool {
	var lo, hi, small int
	if vertical {
		lo = max(a.Min.X, b.Min.X)
		hi = min(a.Max.X, b.Max.X)
		small = min(a.Dx(), b.Dx())
	} else {
		lo = max(a.Min.Y, b.Min.Y)
		hi = min(a.Max.Y, b.Max.Y)
		small = min(a.Dy(), b.Dy())
	}
	return hi-lo > 0 && (hi-lo)*2 >= small
}

// normalise scales a glyph's ink into a fixed bitmap.
func normalise(g glyph) [templateSize][templateSize]bool {
	var bm [templateSize][templateSize]bool
	w, h := g.box.Dx(), g.box.Dy()
	if w == 0 || h == 0 {
		return bm
	}
	for pt := range g.ink {
		cx := (pt.X - g.box.Min.X) * templateSize / w
		cy := (pt.Y - g.box.Min.Y) * templateSize / h
		bm[cy][cx] = true
	}
	return bm
}

// distance is normalised template distance 0..1: bitmap
// disagreement over the ink union (Jaccard distance — plain
// Hamming over the whole bitmap would call a solid block close
// to every sparse letter), plus an aspect-ratio penalty
// normalisation hid.
func distance(bm [templateSize][templateSize]bool, asp float64, t glyphTemplate) float64 {
	diff, union := 0, 0
	for y := 0; y < templateSize; y++ {
		for x := 0; x < templateSize; x++ {
			if bm[y][x] || t.Bitmap[y][x] {
				union++
			}
			if bm[y][x] != t.Bitmap[y][x] {
				diff++
			}
		}
	}
	d := 0.0
	if union > 0 {
		d = float64(diff) / float64(union)
	}
	if t.Aspect > 0 && asp > 0 {
		ratio := asp / t.Aspect
		if ratio < 1 {
			ratio = 1 / ratio
		}
		d += min(0.2, (ratio-1)*0.1)
	}
	return min(1, d)
}

// candidate is one (rune, system)'s best match for a glyph:
// in a union profile the same rune in two systems is two
// candidates, and the winner names its system.
type candidate struct {
	r      rune
	dist   float64
	system string
	gloss  string
	// script overrides scriptText when the slice reads as
	// more than its first rune (Mongolian ligatures).
	script string
}

// text is the candidate's word: its template gloss, else the
// profile gloss, else the rune.
func (c candidate) text(p *Profile) string {
	if c.gloss != "" {
		return c.gloss
	}
	return p.gloss(c.r)
}

// scriptText is the candidate's own encoding: the glyph rune
// itself (sitelen pona UCSUR codepoint), distinct from its
// gloss transcription when the profile glosses.
func (c candidate) scriptText() string {
	if c.script != "" {
		return c.script
	}
	return string(c.r)
}

func (p *Profile) match(g glyph, allowed map[rune]bool) []candidate {
	bm := normalise(g)
	asp := aspect(g.box)
	type key struct {
		r      rune
		system string
	}
	best := map[key]candidate{}
	for _, t := range p.templates {
		if allowed != nil && !allowed[t.Rune] {
			continue
		}
		d := distance(bm, asp, t)
		k := key{t.Rune, t.System}
		if cur, ok := best[k]; !ok || d < cur.dist {
			best[k] = candidate{r: t.Rune, dist: d, system: t.System, gloss: t.Gloss}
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
		if out[i].r != out[j].r {
			return out[i].r < out[j].r
		}
		return out[i].system < out[j].system
	})
	return out
}

// readProfile is Read with a reference profile: segment, match,
// group into lines and words by gaps.
func (o *OCR) readProfile(img image.Image, opts *Options, p *Profile, area image.Rectangle) *Page {
	dir := p.Direction
	if dir == DirectionUnknown {
		dir = DirectionLTR
	}
	vertical := dir == DirectionVertical || dir == DirectionVerticalRTL
	if p.ColumnSlice && vertical {
		return o.readColumnSlice(img, opts, p, area)
	}
	glyphs := segmentGlyphs(img, area, dir, p.ClusterGlyphs)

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

	// Median glyph size along the reading axis sets the word gap.
	var sizes []int
	for _, g := range glyphs {
		if vertical {
			sizes = append(sizes, g.box.Dy())
		} else {
			sizes = append(sizes, g.box.Dx())
		}
	}
	median := 0
	if len(sizes) > 0 {
		sort.Ints(sizes)
		median = sizes[len(sizes)/2]
	}

	matched, unknown := 0, 0
	// System votes (union profiles): confident glyphs vote for
	// their template's system, weighted by confidence; line and
	// page language follow the vote, per-word Lang is exact.
	pageVotes := map[string]float64{}
	lineVotes := map[string]float64{}
	voteWinner := func(votes map[string]float64) string {
		best, bestW := "", 0.0
		for _, sys := range p.Systems { // union order breaks ties
			if votes[sys] > bestW {
				best, bestW = sys, votes[sys]
			}
		}
		for sys, w := range votes {
			if w > bestW {
				best, bestW = sys, w
			}
		}
		return best
	}
	var lines []Line
	var cur *Line
	var word *Word
	flushWord := func() {
		if word != nil && cur != nil {
			cur.Words = append(cur.Words, *word)
		}
		word = nil
	}
	flushLine := func() {
		flushWord()
		if cur != nil {
			if p.Union {
				if w := voteWinner(lineVotes); w != "" {
					cur.Lang = w
				}
			}
			lineVotes = map[string]float64{}
			// Word confidence: mean of its chars.
			for i := range cur.Words {
				if n := len(cur.Words[i].Chars); n > 0 {
					sum := 0.0
					for _, c := range cur.Words[i].Chars {
						sum += c.Confidence
					}
					cur.Words[i].Confidence = sum / float64(n)
				}
			}
			lines = append(lines, *cur)
		}
		cur = nil
	}
	var prev *glyph
	for i := range glyphs {
		g := glyphs[i]
		if cur == nil || g.line != prev.line {
			flushLine()
			cur = &Line{Direction: dir, Lang: p.Language, Block: -1, Column: -1}
		}
		// A glossed glyph is a whole word (logograph): break
		// before every glyph after the first in the line.
		if len(p.Gloss) > 0 && word != nil {
			flushWord()
		}
		// Word break on a wide gap along the reading axis.
		if word != nil && prev != nil && g.line == prev.line && median > 0 {
			var gap int
			switch dir {
			case DirectionRTL:
				gap = prev.box.Min.X - g.box.Max.X
			case DirectionVertical, DirectionVerticalRTL:
				gap = g.box.Min.Y - prev.box.Max.Y
			default:
				gap = g.box.Min.X - prev.box.Max.X
			}
			if float64(gap) > float64(median)*0.9 {
				flushWord()
			}
		}
		cands := p.match(g, allowed)
		ch := Char{Box: g.box, Alternatives: []Alternative{}}
		// Both forms are evidence; OutputForm picks primary.
		primary := func(transcription, script string) string {
			if opts != nil && opts.OutputForm == OutputScript && script != "" {
				return script
			}
			return transcription
		}
		alt := func(c candidate) Alternative {
			return Alternative{
				Text:          primary(c.text(p), c.scriptText()),
				Transcription: c.text(p),
				ScriptText:    c.scriptText(),
				Score:         -c.dist, Confidence: 1 - c.dist,
			}
		}
		if len(cands) == 0 || cands[0].dist > unknownDistance {
			ch.Text = "□"
			ch.Transcription = "□"
			ch.ScriptText = "□"
			unknown++
			if len(cands) > 0 {
				ch.Confidence = (1 - cands[0].dist) * 0.5
			}
			for _, c := range cands[:min(nAlt, len(cands))] {
				ch.Alternatives = append(ch.Alternatives, alt(c))
			}
		} else {
			ch.Transcription = cands[0].text(p)
			ch.ScriptText = cands[0].scriptText()
			ch.Text = primary(ch.Transcription, ch.ScriptText)
			ch.Confidence = 1 - cands[0].dist
			matched++
			if cands[0].system != "" {
				pageVotes[cands[0].system] += ch.Confidence
				lineVotes[cands[0].system] += ch.Confidence
			}
			rest := cands[1:]
			for _, c := range rest[:min(nAlt, len(rest))] {
				ch.Alternatives = append(ch.Alternatives, alt(c))
			}
		}
		if word == nil {
			lang := p.Language
			if len(cands) > 0 && cands[0].dist <= unknownDistance && cands[0].system != "" {
				lang = cands[0].system
			}
			word = &Word{Box: g.box, Lang: lang}
		}
		word.Text += ch.Text
		word.Transcription += ch.Transcription
		word.ScriptText += ch.ScriptText
		word.Box = word.Box.Union(g.box)
		word.Chars = append(word.Chars, ch)
		cur.Box = cur.Box.Union(g.box)
		if vertical {
			cur.Size = max(cur.Size, float64(g.box.Dx()))
		} else {
			cur.Size = max(cur.Size, float64(g.box.Dy()))
		}
		gg := g
		prev = &gg
	}
	flushLine()

	warnings := []string{fmt.Sprintf(
		"read by reference-sheet template matching (%s %s profile, %d templates): few-shot identification, not a trained model",
		p.Language, p.Script, len(p.templates))}
	if len(glyphs) == 0 {
		warnings = append(warnings, "no glyphs segmented on the page")
	} else {
		warnings = append(warnings, fmt.Sprintf(
			"glyph coverage %d/%d matched, %d unknown (□)", matched, len(glyphs), unknown))
	}
	pageLang := p.Language
	if p.Union {
		if w := voteWinner(pageVotes); w != "" {
			pageLang = w
		}
		// Attribution as text: which systems the confident
		// glyphs voted for, mixed or not.
		var parts []string
		for _, sys := range p.Systems {
			if pageVotes[sys] > 0 {
				parts = append(parts, fmt.Sprintf("%s %.1f", sys, pageVotes[sys]))
			}
		}
		if len(parts) > 0 {
			warnings = append(warnings, fmt.Sprintf(
				"union recogniser over %v: system attribution by confident-glyph vote (%s), detected %s; per-word Lang carries each glyph's system",
				p.Systems, joinComma(parts), pageLang))
		} else {
			warnings = append(warnings, fmt.Sprintf(
				"union recogniser over %v: no glyph matched confidently, system undetected", p.Systems))
		}
	}
	warnings = append(warnings, p.Warnings...)

	page := &Page{
		Bounds:   img.Bounds(),
		DPI:      opts.dpi(),
		Language: pageLang,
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
			Lang: pageLang, Order: 0,
		}}
	}
	return page
}

// profileJSON is the versioned on-disk profile format.
type profileJSON struct {
	Version   int               `json:"version"`
	Language  string            `json:"language,omitempty"`
	Script    string            `json:"script,omitempty"`
	Direction int               `json:"direction"`
	Cluster   bool              `json:"clusterGlyphs,omitempty"`
	Column    bool              `json:"columnSlice,omitempty"`
	Union     bool              `json:"union,omitempty"`
	Systems   []string          `json:"systems,omitempty"`
	Gloss     map[string]string `json:"gloss,omitempty"`
	Charset   string            `json:"charset"`
	Warnings  []string          `json:"warnings,omitempty"`
	Templates []struct {
		Rune   string   `json:"rune"`
		Aspect float64  `json:"aspect"`
		System string   `json:"system,omitempty"`
		Gloss  string   `json:"gloss,omitempty"`
		Pos    string   `json:"position,omitempty"`
		Bitmap []string `json:"bitmap"` // templateSize rows of '0'/'1'
	} `json:"templates"`
}

const profileFormatVersion = 1

// MarshalJSON serialises the profile, templates included.
func (p *Profile) MarshalJSON() ([]byte, error) {
	j := profileJSON{
		Version:   profileFormatVersion,
		Language:  p.Language,
		Script:    p.Script,
		Direction: int(p.Direction),
		Cluster:   p.ClusterGlyphs,
		Column:    p.ColumnSlice,
		Union:     p.Union,
		Systems:   p.Systems,
		Charset:   string(p.Charset),
		Warnings:  p.Warnings,
	}
	if len(p.Gloss) > 0 {
		j.Gloss = map[string]string{}
		for r, w := range p.Gloss {
			j.Gloss[string(r)] = w
		}
	}
	for _, t := range p.templates {
		var entry struct {
			Rune   string   `json:"rune"`
			Aspect float64  `json:"aspect"`
			System string   `json:"system,omitempty"`
			Gloss  string   `json:"gloss,omitempty"`
			Pos    string   `json:"position,omitempty"`
			Bitmap []string `json:"bitmap"`
		}
		entry.Rune = string(t.Rune)
		entry.Aspect = t.Aspect
		entry.System = t.System
		entry.Gloss = t.Gloss
		entry.Pos = t.Position
		for y := 0; y < templateSize; y++ {
			row := make([]byte, templateSize)
			for x := 0; x < templateSize; x++ {
				if t.Bitmap[y][x] {
					row[x] = '1'
				} else {
					row[x] = '0'
				}
			}
			entry.Bitmap = append(entry.Bitmap, string(row))
		}
		j.Templates = append(j.Templates, entry)
	}
	return json.Marshal(j)
}

// UnmarshalJSON loads a profile written by MarshalJSON/Save.
func (p *Profile) UnmarshalJSON(data []byte) error {
	var j profileJSON
	if err := json.Unmarshal(data, &j); err != nil {
		return err
	}
	if j.Version != profileFormatVersion {
		return fmt.Errorf("tompouce: profile format version %d, want %d", j.Version, profileFormatVersion)
	}
	p.Language, p.Script = j.Language, j.Script
	p.Direction = Direction(j.Direction)
	p.ClusterGlyphs = j.Cluster
	p.ColumnSlice = j.Column
	p.Union, p.Systems = j.Union, j.Systems
	p.Gloss = nil
	for rs, w := range j.Gloss {
		if r := []rune(rs); len(r) == 1 {
			if p.Gloss == nil {
				p.Gloss = map[rune]string{}
			}
			p.Gloss[r[0]] = w
		}
	}
	p.Charset = []rune(j.Charset)
	p.Warnings = j.Warnings
	p.templates = nil
	for _, e := range j.Templates {
		rs := []rune(e.Rune)
		if len(rs) != 1 || len(e.Bitmap) != templateSize {
			return fmt.Errorf("tompouce: malformed profile template for %q", e.Rune)
		}
		t := glyphTemplate{Rune: rs[0], Aspect: e.Aspect, System: e.System, Gloss: e.Gloss, Position: e.Pos}
		for y, row := range e.Bitmap {
			if len(row) != templateSize {
				return fmt.Errorf("tompouce: malformed profile bitmap for %q", e.Rune)
			}
			for x := 0; x < templateSize; x++ {
				t.Bitmap[y][x] = row[x] == '1'
			}
		}
		p.templates = append(p.templates, t)
	}
	return nil
}

// Save writes the profile as versioned JSON.
func (p *Profile) Save(w io.Writer) error {
	data, err := p.MarshalJSON()
	if err != nil {
		return err
	}
	_, err = w.Write(append(data, '\n'))
	return err
}

// LoadProfile reads a profile written by Save.
func LoadProfile(r io.Reader) (*Profile, error) {
	data, err := io.ReadAll(r)
	if err != nil {
		return nil, err
	}
	p := &Profile{}
	if err := p.UnmarshalJSON(data); err != nil {
		return nil, err
	}
	return p, nil
}
