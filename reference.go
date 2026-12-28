package tompouce

import (
	"context"
	"encoding/json"
	"fmt"
	"image"
	"io"
	"sort"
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
// components, so connected or cursive scripts — traditional
// Mongolian letters join along the stem — segment poorly;
// column slicing for those is designed-for, not built. A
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
}

// glyphTemplate is one learned glyph: a normalised bitmap plus
// the aspect ratio normalisation threw away.
type glyphTemplate struct {
	Rune   rune
	Bitmap [templateSize][templateSize]bool
	Aspect float64 // width / height of the source glyph box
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
	// Charset is every rune the sheets named, in first-seen order.
	Charset []rune
	// Warnings are caveats from learning, as text.
	Warnings []string

	templates []glyphTemplate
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
		glyphs := segmentGlyphs(ref.Image, ref.Image.Bounds(), dir)
		if len(glyphs) != len(runes) {
			return nil, fmt.Errorf(
				"reference %d (%s): segmented %d glyphs but sheet names %d runes; refusing to misalign",
				i, ref.Kind, len(glyphs), len(runes))
		}
		for j, g := range glyphs {
			p.templates = append(p.templates, glyphTemplate{
				Rune:   runes[j],
				Bitmap: normalise(g),
				Aspect: aspect(g.box),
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
func segmentGlyphs(img image.Image, area image.Rectangle, dir Direction) []glyph {
	area = area.Intersect(img.Bounds())
	ink := map[image.Point]bool{}
	for y := area.Min.Y; y < area.Max.Y; y++ {
		for x := area.Min.X; x < area.Max.X; x++ {
			if isInk(img.At(x, y)) {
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
	return orderGlyphs(glyphs, dir)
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

// candidate is one rune's best match for a glyph.
type candidate struct {
	r    rune
	dist float64
}

func (p *Profile) match(g glyph, allowed map[rune]bool) []candidate {
	bm := normalise(g)
	asp := aspect(g.box)
	best := map[rune]float64{}
	for _, t := range p.templates {
		if allowed != nil && !allowed[t.Rune] {
			continue
		}
		d := distance(bm, asp, t)
		if cur, ok := best[t.Rune]; !ok || d < cur {
			best[t.Rune] = d
		}
	}
	out := make([]candidate, 0, len(best))
	for r, d := range best {
		out = append(out, candidate{r, d})
	}
	sort.Slice(out, func(i, j int) bool {
		if out[i].dist != out[j].dist {
			return out[i].dist < out[j].dist
		}
		return out[i].r < out[j].r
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
	glyphs := segmentGlyphs(img, area, dir)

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
			cur = &Line{Direction: dir, Lang: p.Language}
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
		if len(cands) == 0 || cands[0].dist > unknownDistance {
			ch.Text = "□"
			unknown++
			if len(cands) > 0 {
				ch.Confidence = (1 - cands[0].dist) * 0.5
			}
			for _, c := range cands[:min(nAlt, len(cands))] {
				ch.Alternatives = append(ch.Alternatives, Alternative{
					Text: string(c.r), Score: -c.dist, Confidence: 1 - c.dist,
				})
			}
		} else {
			ch.Text = string(cands[0].r)
			ch.Confidence = 1 - cands[0].dist
			matched++
			rest := cands[1:]
			for _, c := range rest[:min(nAlt, len(rest))] {
				ch.Alternatives = append(ch.Alternatives, Alternative{
					Text: string(c.r), Score: -c.dist, Confidence: 1 - c.dist,
				})
			}
		}
		if word == nil {
			word = &Word{Box: g.box, Lang: p.Language}
		}
		word.Text += ch.Text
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
	warnings = append(warnings, p.Warnings...)

	page := &Page{
		Bounds:   img.Bounds(),
		DPI:      opts.dpi(),
		Language: p.Language,
		Warnings: warnings,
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

// profileJSON is the versioned on-disk profile format.
type profileJSON struct {
	Version   int      `json:"version"`
	Language  string   `json:"language,omitempty"`
	Script    string   `json:"script,omitempty"`
	Direction int      `json:"direction"`
	Charset   string   `json:"charset"`
	Warnings  []string `json:"warnings,omitempty"`
	Templates []struct {
		Rune   string   `json:"rune"`
		Aspect float64  `json:"aspect"`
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
		Charset:   string(p.Charset),
		Warnings:  p.Warnings,
	}
	for _, t := range p.templates {
		var entry struct {
			Rune   string   `json:"rune"`
			Aspect float64  `json:"aspect"`
			Bitmap []string `json:"bitmap"`
		}
		entry.Rune = string(t.Rune)
		entry.Aspect = t.Aspect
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
	p.Charset = []rune(j.Charset)
	p.Warnings = j.Warnings
	p.templates = nil
	for _, e := range j.Templates {
		rs := []rune(e.Rune)
		if len(rs) != 1 || len(e.Bitmap) != templateSize {
			return fmt.Errorf("tompouce: malformed profile template for %q", e.Rune)
		}
		t := glyphTemplate{Rune: rs[0], Aspect: e.Aspect}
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
