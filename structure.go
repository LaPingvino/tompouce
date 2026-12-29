package tompouce

// Structure-first pipeline (Joop, 2026-12-29): proper
// structure recognition, usable independently, before an
// OCR pass in that context — "that structure based work is
// what InQuire really needs". Structure() runs deskew +
// ink-projection layout + classification and claims no
// text: regions/blocks, columns, heading candidates,
// dialogue-shaped blocks, header/footer/caption/table/
// figure/music evidence, line roles, and spot-vs-text
// classification of ink components ("some are garbage
// being seen as characters, so correct spot prediction can
// do some work"). Read runs the same analysis first and
// recognises in its context: Page.Regions/Line carry the
// roles, Page.Structure carries the whole evidence, and
// Options.RegionHints lets the caller tune decoding per
// block (charset/lexicon/bias/dictionary/skip) — heading
// caps handling, dialogue measure, table cells and
// header/footer junk are then caller policy on measured
// structure, not guesses inside the decoder.
//
// Everything here is evidence with confidence and reasons
// as text, never a document-structure verdict: InQuire
// still guesses the document model. Formula regions are
// not detected (no honest signal yet) and say so in
// Warnings; music is detected only as a staff system
// (five-plus evenly spaced rules), notation reading stays
// milfolhas's.

import (
	"context"
	"fmt"
	"image"
	"math"
	"sort"
)

// BlockRole is a structure block's measured shape. It is
// evidence, not a document verdict: BlockDialogue means
// "narrow indented measure", which screenplay dialogue
// and block quotes share; the consumer decides.
type BlockRole int

const (
	BlockBody BlockRole = iota
	BlockHeading
	BlockDialogue
	BlockHeader
	BlockFooter
	BlockCaption
	BlockTable
	BlockFigure
	BlockMusic
)

func (r BlockRole) String() string {
	switch r {
	case BlockBody:
		return "body"
	case BlockHeading:
		return "heading"
	case BlockDialogue:
		return "dialogue"
	case BlockHeader:
		return "header"
	case BlockFooter:
		return "footer"
	case BlockCaption:
		return "caption"
	case BlockTable:
		return "table"
	case BlockFigure:
		return "figure"
	case BlockMusic:
		return "music"
	}
	return fmt.Sprintf("block(%d)", int(r))
}

// regionKind maps a block role onto the Region kind
// vocabulary Page already speaks. Heading and dialogue
// stay RegionText; their Role carries the distinction.
func (r BlockRole) regionKind() RegionKind {
	switch r {
	case BlockHeader:
		return RegionHeader
	case BlockFooter:
		return RegionFooter
	case BlockCaption:
		return RegionCaption
	case BlockTable:
		return RegionTable
	case BlockFigure:
		return RegionFigure
	case BlockMusic:
		return RegionMusic
	}
	return RegionText
}

// LineRole is a line's measured shape within the page.
type LineRole int

const (
	LineBody LineRole = iota
	LineHeading
	LineDialogue
	LineHeader
	LineFooter
	LineCaption
	LineTableCell
	// LineFigure is a segment that is picture ink, not a
	// text line: tall and dense. Read does not recognise
	// it by default (counted in Warnings); RegionHints
	// returning non-nil without Skip re-enables it.
	LineFigure
)

func (r LineRole) String() string {
	switch r {
	case LineBody:
		return "body"
	case LineHeading:
		return "heading"
	case LineDialogue:
		return "dialogue"
	case LineHeader:
		return "header"
	case LineFooter:
		return "footer"
	case LineCaption:
		return "caption"
	case LineTableCell:
		return "table-cell"
	case LineFigure:
		return "figure"
	}
	return fmt.Sprintf("line(%d)", int(r))
}

// InkClass is what a connected ink component (or a
// rejected band/segment) is predicted to be. Spot is
// garbage that must not be seen as characters: dirty-paper
// spots, scanner dust, dirt bands. Rule is a horizontal
// rule/staff line; Graphic is picture-like ink.
type InkClass int

const (
	InkText InkClass = iota
	InkSpot
	InkRule
	InkGraphic
	InkUnknown
)

func (c InkClass) String() string {
	switch c {
	case InkText:
		return "text"
	case InkSpot:
		return "spot"
	case InkRule:
		return "rule"
	case InkGraphic:
		return "graphic"
	case InkUnknown:
		return "unknown"
	}
	return fmt.Sprintf("ink(%d)", int(c))
}

// ClassifiedInk is one ink component or rejected piece of
// ink with its predicted class. Reason is text, always:
// uncertainty is never colour-only or silent.
type ClassifiedInk struct {
	Box        image.Rectangle
	Pixels     int
	Class      InkClass
	Confidence float64 // 0..1
	Reason     string
}

// StructureColumn is a vertical column of lines: x-range
// evidence for reading-order regrouping. LineIndexes
// index Structure.Lines.
type StructureColumn struct {
	Index       int
	Box         image.Rectangle
	LineIndexes []int
}

// StructureBlock is a grouped block: a paragraph, heading,
// dialogue measure, table, figure, header/footer strip.
// LineIndexes index Structure.Lines and may be
// non-consecutive (column-major grouping); Order is the
// suggested reading order (column-major when columns are
// detected, else top-to-bottom). Page.Regions keep
// found-order grouping so Read's text order is stable;
// Structure is where a consumer regroups.
type StructureBlock struct {
	Kind        RegionKind
	Role        BlockRole
	Box         image.Rectangle
	Column      int // Structure.Columns index, -1 spanning/unknown
	Order       int
	LineIndexes []int
	// Cells is a table block's grid (row/column per cell,
	// cell Lines empty: text is Read's, cell line indexes
	// are in CellLineIndexes parallel to Cells).
	Cells           []Cell
	CellLineIndexes [][]int
	Confidence      float64 // 0..1 in the role call
	Evidence        []string
}

// StructureLine is one found line segment with its role
// and evidence. No text is claimed.
type StructureLine struct {
	Box    image.Rectangle // ink box
	Band   image.Rectangle // row band it came from
	Role   LineRole
	Block  int // Structure.Blocks index, -1 ungrouped
	Column int // Structure.Columns index, -1 spanning/unknown
	// Size is the band height in pixels (font-size proxy).
	Size float64
	// Weight is ink density relative to the page's median
	// line density: ~1 body text, higher bold/heading
	// strokes. 0 when unmeasured.
	Weight     float64
	GapBefore  int // px from previous band's bottom
	Indent     int // px from text-box left edge
	Confidence float64
	Evidence   []string
	Skew       float64
	SkewKnown  bool
}

// Structure is the structure stage's result: geometry,
// grouping and classification evidence, no text. Boxes
// are original page pixels. It is usable without OCR —
// InQuire triage (is this page text, table, figure,
// dialogue?) at layout cost, not recognition cost.
type Structure struct {
	Bounds    image.Rectangle
	DPI       float64
	Skew      float64
	SkewKnown bool
	Quality   Quality
	Warnings  []string
	// TypicalLineHeight is the measured typical text-band
	// height in pixels, 0 when no text bands were found.
	TypicalLineHeight float64
	// TextBox is the union of line ink boxes.
	TextBox  image.Rectangle
	Columns  []StructureColumn
	Blocks   []StructureBlock
	Lines    []StructureLine
	Graphics []Graphic
	// Ink is every classified ink component and rejected
	// piece: text glyphs, spots, rules, graphics, with
	// confidence and reason. Spot prediction is the
	// garbage-vs-character evidence.
	Ink []ClassifiedInk
}

// RegionOptions tunes decoding for one structure block,
// returned by Options.RegionHints. Zero fields mean "page
// defaults". Charset replaces the page charset for the
// block; Blacklist unions with the page blacklist;
// Lexicon appends to the page lexicon; Bias adds to the
// page bias; Dictionary replaces the effective dictionary
// for the block; NoDictionary disables dictionary decoding
// for the block (greedy unless another hook engages beam);
// Skip does not recognise the block at all (header/footer
// junk policy) — its lines are excluded from Page.Regions
// and counted in Page.Warnings, never silently dropped.
type RegionOptions struct {
	Charset      string
	Blacklist    string
	Lexicon      []string
	Bias         Bias
	Dictionary   *Dictionary
	NoDictionary bool
	Skip         bool
}

// Structure runs the structure stage alone: deskew, layout,
// classification — no recognition, no text claimed, no
// model needed. It is the same analysis Read runs before
// recognising in context, so a consumer can triage pages,
// choose per-region models/charsets, or hand blocks to
// InQuire's guesser before paying for OCR.
func (o *OCR) Structure(ctx context.Context, img image.Image, opts *Options) (*Structure, error) {
	o.mu.Lock()
	defer o.mu.Unlock()
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if err := checkImage(img); err != nil {
		return nil, err
	}
	if err := opts.validate(img.Bounds()); err != nil {
		return nil, err
	}
	opts.progress(StagePreprocess)
	area := img.Bounds()
	if opts != nil && !opts.Region.Empty() {
		area = opts.Region
	}
	deskew := planDeskew(img, area, o.noDeskew(opts))
	workImg, workArea := img, area
	if deskew.applied {
		workImg, workArea = deskew.shear(img)
	}
	found, layoutDiag, inkDiag, ink := findLinesFull(workImg, workArea)
	opts.progress(StageLayout)
	st := analyzeStructure(workArea, found, layoutDiag, inkDiag, ink)
	st.Bounds = img.Bounds()
	st.DPI = opts.dpi()
	st.Quality = qualityFromInk(inkDiag)
	if deskew.known {
		st.Skew, st.SkewKnown = deskew.deg, true
	}
	mapStructure(st, deskew)
	return st, nil
}

// mapStructure maps work-image boxes back to original
// page coordinates and stamps per-line local skew.
func mapStructure(st *Structure, deskew deskewPlan) {
	st.TextBox = deskew.mapBox(st.TextBox)
	for i := range st.Lines {
		st.Lines[i].Box = deskew.mapBox(st.Lines[i].Box)
		st.Lines[i].Band = deskew.mapBox(st.Lines[i].Band)
		if deskew.known {
			cy := float64(st.Lines[i].Box.Min.Y+st.Lines[i].Box.Max.Y) / 2
			st.Lines[i].Skew, st.Lines[i].SkewKnown = deskew.degAt(cy), true
		}
	}
	for i := range st.Blocks {
		st.Blocks[i].Box = deskew.mapBox(st.Blocks[i].Box)
		for j := range st.Blocks[i].Cells {
			st.Blocks[i].Cells[j].Box = deskew.mapBox(st.Blocks[i].Cells[j].Box)
		}
	}
	for i := range st.Columns {
		st.Columns[i].Box = deskew.mapBox(st.Columns[i].Box)
	}
	for i := range st.Graphics {
		st.Graphics[i].Box = deskew.mapBox(st.Graphics[i].Box)
	}
	for i := range st.Ink {
		st.Ink[i].Box = deskew.mapBox(st.Ink[i].Box)
	}
}

// analyzeStructure classifies found line segments and ink
// into columns, blocks, roles and spot/text ink. All
// boxes are in the work image's coordinates (area is the
// read area); callers map back. found order is reading
// order as layout found it (bands top-to-bottom, segments
// left-to-right) and Structure.Lines keeps that order.
func analyzeStructure(area image.Rectangle, found []layoutLine, layoutDiag LayoutDiagnostics, inkDiag InkDiagnostics, ink []bool) *Structure {
	st := &Structure{Bounds: area}
	typical := float64(layoutDiag.TypicalBandHeight)
	if len(found) > 0 {
		hs := make([]int, len(found))
		for i, fl := range found {
			hs[i] = fl.Band.Dy()
		}
		sort.Ints(hs)
		median := float64(hs[len(hs)/2])
		// Layout's typical is pixel-weighted; a solid
		// figure carries more ink than all the text and
		// poisons it. Structure's typical is text height:
		// trust the segment median when they disagree
		// wildly.
		if typical == 0 || typical > 2*median {
			typical = median
		}
	}
	st.TypicalLineHeight = typical
	if len(found) == 0 {
		st.Warnings = append(st.Warnings, "structure: no text lines found (blank page, or ink too faint for the layout threshold); formula regions are not detected")
		st.Ink = classifyInk(area, ink, nil, layoutDiag, inkDiag, typical)
		st.Graphics = graphicsFromInk(st.Ink, typical)
		return st
	}
	for _, fl := range found {
		if st.TextBox.Empty() {
			st.TextBox = fl.Box
		} else {
			st.TextBox = st.TextBox.Union(fl.Box)
		}
	}
	textW := float64(st.TextBox.Dx())
	// Per-line density/weight evidence.
	densities := make([]float64, len(found))
	for i, fl := range found {
		densities[i] = inkDensityIn(ink, area, fl.Box)
	}
	medianDensity := medianFloat(densities)
	st.Lines = make([]StructureLine, len(found))
	for i, fl := range found {
		weight := 0.0
		if medianDensity > 0 {
			weight = densities[i] / medianDensity
		}
		st.Lines[i] = StructureLine{
			Box: fl.Box, Band: fl.Band, Role: LineBody,
			Block: -1, Column: -1,
			Size: float64(fl.Band.Dy()), Weight: weight,
			GapBefore:  fl.GapBefore,
			Indent:     fl.Box.Min.X - st.TextBox.Min.X,
			Confidence: 0.7,
		}
	}
	// Table bands first: their segments must not become
	// columns, and their role outranks heading/dialogue.
	tableRuns := detectTables(found, typical)
	inTable := make([]bool, len(found))
	for _, run := range tableRuns {
		for _, li := range run.lines {
			inTable[li] = true
			st.Lines[li].Role = LineTableCell
			st.Lines[li].Confidence = 0.8
			st.Lines[li].Evidence = append(st.Lines[li].Evidence,
				"aligned segment columns across >=3 bands with row gaps: table cell")
		}
	}
	classifyHeaderFooter(st, area, found, typical)
	classifyHeadings(st, found, typical, textW)
	for i, fl := range found {
		if typical > 0 && float64(fl.Box.Dy()) > 3*typical &&
			inkDensityIn(ink, area, fl.Box) > 0.85 {
			st.Lines[i].Role = LineFigure
			st.Lines[i].Confidence = 0.75
			st.Lines[i].Evidence = append(st.Lines[i].Evidence,
				"tall dense segment: figure ink, not a text line")
		}
	}
	st.Columns = detectColumns(st, found, inTable, textW)
	for ci, col := range st.Columns {
		for _, li := range col.LineIndexes {
			st.Lines[li].Column = ci
		}
	}
	st.Ink = classifyInk(area, ink, found, layoutDiag, inkDiag, typical)
	st.Graphics = graphicsFromInk(st.Ink, typical)
	st.Blocks = buildBlocks(st, found, tableRuns, typical, textW)
	// Caption: a small-type block next to a figure/table/
	// graphic. Checked after blocks exist.
	classifyCaptions(st, typical)
	for bi := range st.Blocks {
		st.Blocks[bi].Kind = st.Blocks[bi].Role.regionKind()
		for _, li := range st.Blocks[bi].LineIndexes {
			st.Lines[li].Block = bi
		}
	}
	st.Warnings = append(st.Warnings, structureWarnings(st)...)
	return st
}

func structureWarnings(st *Structure) []string {
	var w []string
	spots := 0
	for _, ci := range st.Ink {
		if ci.Class == InkSpot {
			spots++
		}
	}
	w = append(w, fmt.Sprintf("structure: %d block(s), %d column(s), %d line(s), %d spot ink piece(s) predicted garbage, not characters; formula regions are not detected",
		len(st.Blocks), len(st.Columns), len(st.Lines), spots))
	return w
}

// inkDensityIn is ink fraction of box in the ink map over
// area (ink indexed row-major over area).
func inkDensityIn(ink []bool, area image.Rectangle, box image.Rectangle) float64 {
	if ink == nil {
		return 0
	}
	b := box.Intersect(area)
	if b.Empty() {
		return 0
	}
	w := area.Dx()
	n := 0
	for y := b.Min.Y; y < b.Max.Y; y++ {
		for x := b.Min.X; x < b.Max.X; x++ {
			if ink[(y-area.Min.Y)*w+(x-area.Min.X)] {
				n++
			}
		}
	}
	return float64(n) / float64(b.Dx()*b.Dy())
}

func medianFloat(v []float64) float64 {
	if len(v) == 0 {
		return 0
	}
	s := append([]float64(nil), v...)
	sort.Float64s(s)
	return s[len(s)/2]
}

// tableRun is one detected table: bands of segment line
// indexes, row-major.
type tableRun struct {
	rows  [][]int // per band, line indexes left-to-right
	lines []int
}

// detectTables finds runs of >=3 consecutive bands each
// with >=2 segments whose left edges align across bands,
// with row gaps at least 0.7x typical height (article
// columns align too, but their line pitch is tight and
// their segments fill the column; table rows breathe).
// Each cell segment must be narrower than 45% of the text
// width. Dual dialogue (2 bands, tight pitch) is not a
// table by either rule.
func detectTables(found []layoutLine, typical float64) []tableRun {
	if typical <= 0 {
		return nil
	}
	// Group line indexes by band, in found order.
	type bandSegs struct {
		band  image.Rectangle
		lines []int
	}
	var bands []bandSegs
	for i, fl := range found {
		if n := len(bands); n > 0 && bands[n-1].band == fl.Band {
			bands[n-1].lines = append(bands[n-1].lines, i)
		} else {
			bands = append(bands, bandSegs{fl.Band, []int{i}})
		}
	}
	textW := 0
	for _, fl := range found {
		textW = max(textW, fl.Box.Max.X)
	}
	minX := found[0].Box.Min.X
	for _, fl := range found {
		minX = min(minX, fl.Box.Min.X)
	}
	textW -= minX
	aligns := func(a, b bandSegs) bool {
		if len(a.lines) < 2 || len(b.lines) < 2 {
			return false
		}
		matched := 0
		for _, li := range b.lines {
			for _, lj := range a.lines {
				if math.Abs(float64(found[li].Box.Min.X-found[lj].Box.Min.X)) <= math.Max(typical/2, 10) {
					matched++
					break
				}
			}
		}
		return matched >= 2
	}
	cellOK := func(bs bandSegs) bool {
		if len(bs.lines) < 2 {
			return false
		}
		for _, li := range bs.lines {
			if float64(found[li].Box.Dx()) > 0.45*float64(textW) {
				return false
			}
		}
		return true
	}
	var runs []tableRun
	for start := 0; start < len(bands); {
		if !cellOK(bands[start]) {
			start++
			continue
		}
		end := start + 1
		for end < len(bands) && cellOK(bands[end]) && aligns(bands[end-1], bands[end]) {
			gap := bands[end].band.Min.Y - bands[end-1].band.Max.Y
			if float64(gap) < 0.7*typical {
				break
			}
			end++
		}
		if end-start >= 3 {
			run := tableRun{}
			for _, bs := range bands[start:end] {
				row := append([]int(nil), bs.lines...)
				sort.Slice(row, func(a, b int) bool {
					return found[row[a]].Box.Min.X < found[row[b]].Box.Min.X
				})
				run.rows = append(run.rows, row)
				run.lines = append(run.lines, row...)
			}
			runs = append(runs, run)
			start = end
		} else {
			start++
		}
	}
	return runs
}

// classifyHeaderFooter marks first/last-band lines in the
// page's top/bottom margin strips, separated from the body
// by a gap, as header/footer candidates. Narrow (page
// number, running head) or clearly separated; a full-width
// first line near the top with body pitch is body (the
// fixture slugline must not become a header).
func classifyHeaderFooter(st *Structure, area image.Rectangle, found []layoutLine, typical float64) {
	if typical <= 0 || len(found) < 3 {
		return
	}
	textW := float64(st.TextBox.Dx())
	// Header: lines in the first band(s) above 10% of area
	// height, with a paragraph-plus gap to what follows, or
	// narrow in the top 7%.
	firstBand := found[0].Band
	for i, fl := range found {
		if fl.Band != firstBand {
			break
		}
		topFrac := float64(fl.Box.Min.Y-area.Min.Y) / float64(max(1, area.Dy()))
		if topFrac > 0.10 {
			break
		}
		narrow := float64(fl.Box.Dx()) < 0.4*textW
		gapAfter := 0
		for j := i + 1; j < len(found); j++ {
			if found[j].Band.Min.Y > fl.Band.Max.Y {
				gapAfter = found[j].Band.Min.Y - fl.Band.Max.Y
				break
			}
		}
		if (narrow && topFrac < 0.07) || float64(gapAfter) > 1.8*typical {
			st.Lines[i].Role = LineHeader
			st.Lines[i].Confidence = 0.65
			st.Lines[i].Evidence = append(st.Lines[i].Evidence,
				"top margin strip, separated from body: header candidate")
		}
	}
	lastBand := found[len(found)-1].Band
	for i := len(found) - 1; i >= 0; i-- {
		fl := found[i]
		if fl.Band != lastBand {
			break
		}
		botFrac := float64(area.Max.Y-fl.Box.Max.Y) / float64(max(1, area.Dy()))
		if botFrac > 0.10 {
			break
		}
		narrow := float64(fl.Box.Dx()) < 0.4*textW
		gapBefore := 0
		for j := i - 1; j >= 0; j-- {
			if found[j].Band.Max.Y < fl.Band.Min.Y {
				gapBefore = fl.Band.Min.Y - found[j].Band.Max.Y
				break
			}
		}
		if (narrow && botFrac < 0.07) || float64(gapBefore) > 1.8*typical {
			if st.Lines[i].Role == LineBody {
				st.Lines[i].Role = LineFooter
				st.Lines[i].Confidence = 0.65
				st.Lines[i].Evidence = append(st.Lines[i].Evidence,
					"bottom margin strip, separated from body: footer candidate")
			}
		}
	}
}

// classifyHeadings marks heading candidates: clearly
// larger type than typical, or heavy strokes (weight)
// on a short isolated line. Size is the strong signal;
// weight alone is weaker and says so.
func classifyHeadings(st *Structure, found []layoutLine, typical, textW float64) {
	if typical <= 0 {
		return
	}
	for i, fl := range found {
		if st.Lines[i].Role != LineBody {
			continue
		}
		h := float64(fl.Band.Dy())
		switch {
		case h >= 1.35*typical:
			st.Lines[i].Role = LineHeading
			st.Lines[i].Confidence = 0.85
			st.Lines[i].Evidence = append(st.Lines[i].Evidence,
				fmt.Sprintf("type %.2fx typical line height: heading candidate", h/typical))
		case st.Lines[i].Weight >= 1.6 && float64(fl.Box.Dx()) < 0.65*textW &&
			float64(fl.GapBefore) > 0.8*typical:
			st.Lines[i].Role = LineHeading
			st.Lines[i].Confidence = 0.6
			st.Lines[i].Evidence = append(st.Lines[i].Evidence,
				fmt.Sprintf("stroke weight %.2fx median on a short isolated line: heading candidate", st.Lines[i].Weight))
		}
	}
}

// detectColumns clusters non-spanning, non-table lines by
// horizontal overlap into columns. A line wider than 60%
// of the text width spans (action lines, headings over
// columns) and joins no column. Clusters need >=2 lines;
// a lone narrow measure (dialogue under action) is one
// cluster and is not reported as a column — dialogue
// shape is block evidence, not a column. Two or more
// clusters are columns, left to right.
func detectColumns(st *Structure, found []layoutLine, inTable []bool, textW float64) []StructureColumn {
	n := len(found)
	parent := make([]int, n)
	for i := range parent {
		parent[i] = i
	}
	var find func(int) int
	find = func(x int) int {
		if parent[x] != x {
			parent[x] = find(parent[x])
		}
		return parent[x]
	}
	eligible := func(i int) bool {
		if inTable[i] {
			return false
		}
		if st.Lines[i].Role == LineHeader || st.Lines[i].Role == LineFooter {
			return false
		}
		return float64(found[i].Box.Dx()) <= 0.6*textW
	}
	for i := 0; i < n; i++ {
		if !eligible(i) {
			continue
		}
		for j := i + 1; j < n; j++ {
			if !eligible(j) {
				continue
			}
			a, b := found[i].Box, found[j].Box
			overlap := min(a.Max.X, b.Max.X) - max(a.Min.X, b.Min.X)
			narrower := min(a.Dx(), b.Dx())
			if overlap > 0 && float64(overlap) > 0.3*float64(narrower) {
				parent[find(i)] = find(j)
			}
		}
	}
	clusters := map[int][]int{}
	for i := 0; i < n; i++ {
		if eligible(i) {
			r := find(i)
			clusters[r] = append(clusters[r], i)
		}
	}
	var cols []StructureColumn
	for _, lines := range clusters {
		// A column is a measure, not a margin artefact:
		// scene numbers cluster vertically at both edges
		// of a screenplay page and are not columns. Require
		// at least three lines of real measure width.
		if len(lines) < 3 {
			continue
		}
		widths := make([]float64, len(lines))
		for i, li := range lines {
			widths[i] = float64(found[li].Box.Dx())
		}
		if medianFloat(widths) < 0.18*textW {
			continue
		}
		box := found[lines[0]].Box
		for _, li := range lines[1:] {
			box = box.Union(found[li].Box)
		}
		cols = append(cols, StructureColumn{Box: box, LineIndexes: lines})
	}
	if len(cols) < 2 {
		return nil
	}
	sort.Slice(cols, func(a, b int) bool { return cols[a].Box.Min.X < cols[b].Box.Min.X })
	for i := range cols {
		cols[i].Index = i
		sort.Ints(cols[i].LineIndexes)
	}
	return cols
}

// classifyInk predicts text/spot/rule/graphic for every
// connected component of the cleaned ink map, plus the
// ink layout rejected (spots removed by inkMap, dirt and
// solid bands, spot segments) from diagnostics evidence.
func classifyInk(area image.Rectangle, ink []bool, found []layoutLine, layoutDiag LayoutDiagnostics, inkDiag InkDiagnostics, typical float64) []ClassifiedInk {
	var out []ClassifiedInk
	for _, sp := range inkDiag.Spots {
		out = append(out, ClassifiedInk{
			Box: sp.Box, Pixels: sp.Pixels, Class: InkSpot, Confidence: 0.9,
			Reason: "small isolated component removed as dirty-paper spot (" + sp.Reason + ")",
		})
	}
	for _, rj := range layoutDiag.Rejected {
		ci := ClassifiedInk{Box: rj.Box, Pixels: rj.Pixels}
		switch rj.Reason {
		case "solid-band":
			if rj.Box.Dx() > 8*max(1, rj.Box.Dy()) {
				ci.Class, ci.Confidence = InkRule, 0.85
				ci.Reason = "solid wide thin band: rule, not text"
			} else {
				ci.Class, ci.Confidence = InkGraphic, 0.7
				ci.Reason = "solid dense band: picture/paper-boundary ink, not text"
			}
		default:
			ci.Class, ci.Confidence = InkSpot, 0.85
			ci.Reason = "rejected by layout as " + rj.Reason + ": spot prediction, not a character"
		}
		out = append(out, ci)
	}
	if ink == nil {
		return out
	}
	w, h := area.Dx(), area.Dy()
	seen := make([]bool, w*h)
	var stack, comp []int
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
		box := image.Rect(area.Min.X+minX, area.Min.Y+minY, area.Min.X+maxX+1, area.Min.Y+maxY+1)
		// Ink layout already rejected (solid band, dirt)
		// is still in the ink map; don't classify it twice
		// (staff rules arrived duplicated and broke staff
		// spacing).
		dup := false
		for _, rj := range layoutDiag.Rejected {
			if box.Overlaps(rj.Box) {
				inter := box.Intersect(rj.Box)
				if inter.Dx()*inter.Dy()*2 >= box.Dx()*box.Dy() {
					dup = true
					break
				}
			}
		}
		if !dup {
			out = append(out, classifyComponent(box, len(comp), found, typical))
		}
	}
	sort.SliceStable(out, func(a, b int) bool {
		if out[a].Box.Min.Y != out[b].Box.Min.Y {
			return out[a].Box.Min.Y < out[b].Box.Min.Y
		}
		return out[a].Box.Min.X < out[b].Box.Min.X
	})
	return out
}

func classifyComponent(box image.Rectangle, pixels int, found []layoutLine, typical float64) ClassifiedInk {
	ci := ClassifiedInk{Box: box, Pixels: pixels}
	cx, cy := (box.Min.X+box.Max.X)/2, (box.Min.Y+box.Max.Y)/2
	inLine := false
	for _, fl := range found {
		if cx >= fl.Box.Min.X && cx < fl.Box.Max.X && cy >= fl.Band.Min.Y && cy < fl.Band.Max.Y {
			inLine = true
			break
		}
	}
	density := float64(pixels) / float64(max(1, box.Dx()*box.Dy()))
	switch {
	case typical > 0 && box.Dx() > 8*box.Dy() && float64(box.Dy()) <= typical/3 && box.Dx() > int(4*typical):
		ci.Class, ci.Confidence = InkRule, 0.9
		ci.Reason = "wide thin component: rule/staff line, not text"
	case typical > 0 && (float64(box.Dy()) > 4*typical || float64(box.Dx()) > 8*typical) && density > 0.3:
		ci.Class, ci.Confidence = InkGraphic, 0.7
		ci.Reason = "large dense component: picture-like ink, not glyphs"
	case inLine && (typical == 0 || float64(box.Dy()) <= 2.2*typical):
		ci.Class, ci.Confidence = InkText, 0.9
		ci.Reason = "glyph-sized component inside a text line band"
	case !inLine && typical > 0 && float64(box.Dy()) < typical/2 && float64(box.Dx()) < typical:
		ci.Class, ci.Confidence = InkSpot, 0.7
		ci.Reason = "small component outside every text line: spot prediction, not a character"
	case inLine:
		ci.Class, ci.Confidence = InkUnknown, 0.4
		ci.Reason = "component inside a line band but not glyph-shaped (joined glyphs, graphic in text?)"
	default:
		ci.Class, ci.Confidence = InkUnknown, 0.4
		ci.Reason = "component outside text lines, not clearly spot/rule/graphic"
	}
	return ci
}

// graphicsFromInk derives Graphic evidence: rules, table
// grids are not inferred here, picture boxes from graphic
// ink, and a staff system from five-plus evenly spaced
// rules of similar extent.
func graphicsFromInk(ink []ClassifiedInk, typical float64) []Graphic {
	var gs []Graphic
	var rules []ClassifiedInk
	for _, ci := range ink {
		switch ci.Class {
		case InkRule:
			rules = append(rules, ci)
			gs = append(gs, Graphic{Kind: GraphicRule, Box: ci.Box})
		case InkGraphic:
			gs = append(gs, Graphic{Kind: GraphicPicture, Box: ci.Box})
		}
	}
	if staff, ok := detectStaff(rules, typical); ok {
		gs = append(gs, Graphic{Kind: GraphicStaff, Box: staff})
	}
	return gs
}

// detectStaff finds five or more rules of similar x-extent
// with regular spacing: a music staff system.
func detectStaff(rules []ClassifiedInk, typical float64) (image.Rectangle, bool) {
	if len(rules) < 5 {
		return image.Rectangle{}, false
	}
	sort.Slice(rules, func(a, b int) bool { return rules[a].Box.Min.Y < rules[b].Box.Min.Y })
	for start := 0; start+5 <= len(rules); start++ {
		group := rules[start : start+5]
		spacing := group[1].Box.Min.Y - group[0].Box.Min.Y
		if spacing <= 0 || (typical > 0 && float64(spacing) > typical) {
			continue
		}
		ok := true
		box := group[0].Box
		for i := 1; i < len(group); i++ {
			d := group[i].Box.Min.Y - group[i-1].Box.Min.Y
			if math.Abs(float64(d-spacing)) > 0.35*float64(spacing) {
				ok = false
				break
			}
			if math.Abs(float64(group[i].Box.Min.X-group[0].Box.Min.X)) > float64(max(10, group[0].Box.Dx()/10)) {
				ok = false
				break
			}
			box = box.Union(group[i].Box)
		}
		if ok {
			// Extend over further evenly spaced rules.
			for i := start + 5; i < len(rules); i++ {
				d := rules[i].Box.Min.Y - rules[i-1].Box.Min.Y
				if math.Abs(float64(d-spacing)) > 0.35*float64(spacing) {
					break
				}
				box = box.Union(rules[i].Box)
			}
			return box, true
		}
	}
	return image.Rectangle{}, false
}

// buildBlocks groups lines into blocks in suggested
// reading order (column-major when columns exist), breaks
// at paragraph gaps/role/column changes, then calls
// dialogue shape on narrow indented blocks and adds
// figure/music blocks for graphic/staff evidence with no
// text lines.
func buildBlocks(st *Structure, found []layoutLine, tableRuns []tableRun, typical, textW float64) []StructureBlock {
	order := suggestedOrder(st, found)
	tableOf := map[int]int{} // line -> table run index
	for ri, run := range tableRuns {
		for _, li := range run.lines {
			tableOf[li] = ri
		}
	}
	var blocks []StructureBlock
	var cur *StructureBlock
	var prevLine int = -1
	flush := func() {
		if cur != nil {
			blocks = append(blocks, *cur)
			cur = nil
		}
	}
	for _, li := range order {
		ln := st.Lines[li]
		role := blockRoleOf(ln.Role)
		breakHere := cur == nil
		if cur != nil {
			gap := found[li].Band.Min.Y - found[prevLine].Band.Max.Y
			switch {
			case role != cur.Role:
				breakHere = true
			case ln.Column != cur.Column && ln.Column >= 0 && cur.Column >= 0:
				breakHere = true
			case typical > 0 && float64(gap) > 1.2*float64(found[prevLine].Band.Dy()) &&
				role != BlockTable:
				breakHere = true
			case role == BlockTable && tableOf[li] != tableOf[prevLine]:
				breakHere = true
			}
		}
		if breakHere {
			flush()
			cur = &StructureBlock{
				Role: role, Box: ln.Box, Column: ln.Column,
				Confidence: ln.Confidence,
			}
			if role == BlockTable {
				cur.Confidence = 0.8
				cur.Evidence = append(cur.Evidence, "aligned cells across >=3 rows: table")
			}
		}
		cur.Box = cur.Box.Union(ln.Box)
		cur.LineIndexes = append(cur.LineIndexes, li)
		if cur.Column < 0 {
			cur.Column = ln.Column
		}
		prevLine = li
	}
	flush()
	// Table cells.
	for bi := range blocks {
		if blocks[bi].Role != BlockTable {
			continue
		}
		// Find the run(s) covering this block's lines.
		seenRun := map[int]bool{}
		for _, li := range blocks[bi].LineIndexes {
			ri, ok := tableOf[li]
			if !ok || seenRun[ri] {
				continue
			}
			seenRun[ri] = true
			for r, row := range tableRuns[ri].rows {
				for c, li2 := range row {
					blocks[bi].Cells = append(blocks[bi].Cells, Cell{
						Box: found[li2].Box, Row: r, Column: c,
					})
					blocks[bi].CellLineIndexes = append(blocks[bi].CellLineIndexes, []int{li2})
				}
			}
		}
	}
	// Dialogue shape: narrow indented measure.
	for bi := range blocks {
		b := &blocks[bi]
		if b.Role != BlockBody || textW <= 0 {
			continue
		}
		if len(st.Columns) >= 2 && b.Column >= 0 {
			continue // a column measure is not dialogue
		}
		width := float64(b.Box.Dx())
		indent := float64(b.Box.Min.X - st.TextBox.Min.X)
		if width >= 0.2*textW && width <= 0.58*textW && indent >= 0.13*textW {
			b.Role = BlockDialogue
			b.Confidence = 0.7
			b.Evidence = append(b.Evidence, fmt.Sprintf(
				"narrow indented measure (%.0f%% of text width, indent %.0f%%): dialogue/block-quote shape",
				100*width/textW, 100*indent/textW))
			for _, li := range b.LineIndexes {
				if st.Lines[li].Role == LineBody {
					st.Lines[li].Role = LineDialogue
				}
			}
		}
	}
	// Figure/music blocks from graphics with no text lines
	// of their own.
	for _, g := range st.Graphics {
		switch g.Kind {
		case GraphicStaff:
			blocks = append(blocks, StructureBlock{
				Kind: RegionMusic, Role: BlockMusic, Box: g.Box, Column: -1,
				Confidence: 0.8,
				Evidence:   []string{"five-plus evenly spaced rules: staff system, notation for milfolhas"},
			})
		case GraphicPicture:
			covered := false
			for _, b := range blocks {
				if b.Role == BlockFigure && b.Box.Overlaps(g.Box) {
					covered = true
				}
			}
			if !covered && typical > 0 && float64(g.Box.Dy()) > 3*typical && float64(g.Box.Dx()) > 0.25*textW {
				blocks = append(blocks, StructureBlock{
					Kind: RegionFigure, Role: BlockFigure, Box: g.Box, Column: -1,
					Confidence: 0.65,
					Evidence:   []string{"large dense ink area: figure candidate"},
				})
			}
		}
	}
	// Suggested order: blocks as built are in suggested
	// line order; figure/music inserted by vertical place.
	sort.SliceStable(blocks, func(a, b int) bool {
		// Header first, footer last, else by first line's
		// suggested position; line-less blocks by top.
		ka, kb := blockOrderKey(blocks[a], st), blockOrderKey(blocks[b], st)
		return ka < kb
	})
	for i := range blocks {
		blocks[i].Order = i
		blocks[i].Kind = blocks[i].Role.regionKind()
	}
	return blocks
}

func blockOrderKey(b StructureBlock, st *Structure) float64 {
	switch b.Role {
	case BlockHeader:
		return -1e9 + float64(b.Box.Min.Y)
	case BlockFooter:
		return 1e9 + float64(b.Box.Min.Y)
	}
	if len(st.Columns) >= 2 && b.Column >= 0 {
		return float64(b.Column)*1e6 + float64(b.Box.Min.Y)
	}
	return float64(b.Box.Min.Y)
}

func blockRoleOf(r LineRole) BlockRole {
	switch r {
	case LineHeading:
		return BlockHeading
	case LineHeader:
		return BlockHeader
	case LineFooter:
		return BlockFooter
	case LineCaption:
		return BlockCaption
	case LineTableCell:
		return BlockTable
	case LineDialogue:
		return BlockDialogue
	case LineFigure:
		return BlockFigure
	}
	return BlockBody
}

// suggestedOrder is the line order blocks group in:
// found order normally; column-major when columns were
// detected (header lines first, footer last, spanning
// lines above the columns first, other spanning lines
// with the column their centre falls in).
func suggestedOrder(st *Structure, found []layoutLine) []int {
	order := make([]int, len(found))
	for i := range order {
		order[i] = i
	}
	if len(st.Columns) < 2 {
		return order
	}
	colTop := st.Columns[0].Box.Min.Y
	for _, c := range st.Columns {
		colTop = min(colTop, c.Box.Min.Y)
	}
	key := func(li int) (int, int, int) {
		ln := st.Lines[li]
		switch ln.Role {
		case LineHeader:
			return 0, 0, ln.Box.Min.Y
		case LineFooter:
			return 3, 0, ln.Box.Min.Y
		}
		if ln.Column >= 0 {
			return 2, ln.Column, ln.Box.Min.Y
		}
		if ln.Box.Max.Y <= colTop {
			return 1, 0, ln.Box.Min.Y // spanning heading above columns
		}
		// Spanning line among columns: nearest column by centre.
		cx := (ln.Box.Min.X + ln.Box.Max.X) / 2
		best, bestD := 0, math.MaxInt
		for ci, c := range st.Columns {
			d := cx - (c.Box.Min.X+c.Box.Max.X)/2
			if d < 0 {
				d = -d
			}
			if d < bestD {
				best, bestD = ci, d
			}
		}
		return 2, best, ln.Box.Min.Y
	}
	sort.SliceStable(order, func(a, b int) bool {
		ga, ca, ya := key(order[a])
		gb, cb, yb := key(order[b])
		if ga != gb {
			return ga < gb
		}
		if ca != cb {
			return ca < cb
		}
		if ya != yb {
			return ya < yb
		}
		return found[order[a]].Box.Min.X < found[order[b]].Box.Min.X
	})
	return order
}

// classifyCaptions marks small-type body blocks directly
// beside a figure/table/music block as caption candidates.
func classifyCaptions(st *Structure, typical float64) {
	if typical <= 0 {
		return
	}
	for bi := range st.Blocks {
		b := &st.Blocks[bi]
		if b.Role != BlockBody || len(b.LineIndexes) == 0 {
			continue
		}
		small := true
		for _, li := range b.LineIndexes {
			if st.Lines[li].Size > 0.85*typical {
				small = false
			}
		}
		if !small {
			continue
		}
		for _, other := range st.Blocks {
			if other.Role != BlockFigure && other.Role != BlockTable && other.Role != BlockMusic {
				continue
			}
			gap := max(b.Box.Min.Y-other.Box.Max.Y, other.Box.Min.Y-b.Box.Max.Y)
			if float64(gap) <= 2*typical {
				b.Role = BlockCaption
				b.Confidence = 0.6
				b.Evidence = append(b.Evidence, "small type beside a figure/table/music block: caption candidate")
				for _, li := range b.LineIndexes {
					if st.Lines[li].Role == LineBody {
						st.Lines[li].Role = LineCaption
					}
				}
				break
			}
		}
	}
}

// regionsFromStructure groups recognised lines (keptIdx
// indexes Structure.Lines, parallel to found/lines) into
// Page regions in found order — text order stays stable
// regardless of column regrouping — breaking at paragraph
// gaps and role-kind changes, carrying role/confidence/
// evidence and table cells from structure.
func regionsFromStructure(keptIdx []int, found []layoutLine, lines []Line, lang string, st *Structure) []Region {
	var regions []Region
	for pos, ln := range lines {
		role := blockRoleOf(ln.Role)
		// Dialogue lines keep their block's role even when
		// the line role was body before block calling.
		if ln.Block >= 0 && ln.Block < len(st.Blocks) {
			role = st.Blocks[ln.Block].Role
		}
		breakHere := pos == 0
		if pos > 0 {
			prev := lines[pos-1]
			prevRole := blockRoleOf(prev.Role)
			if prev.Block >= 0 && prev.Block < len(st.Blocks) {
				prevRole = st.Blocks[prev.Block].Role
			}
			gap := found[pos].Band.Min.Y - found[pos-1].Band.Max.Y
			switch {
			case role != prevRole:
				breakHere = true
			case ln.Block >= 0 && ln.Block == prev.Block:
				// Same structure block (a table's rows
				// breathe): paragraph gap does not split it.
			case gap > max(4, found[pos-1].Band.Dy()*6/5):
				breakHere = true
			}
		}
		if breakHere {
			r := Region{
				Kind: role.regionKind(), Role: role,
				Box: ln.Box, Lang: lang, Order: len(regions),
				Confidence: 0.7,
			}
			if ln.Block >= 0 && ln.Block < len(st.Blocks) {
				r.Confidence = st.Blocks[ln.Block].Confidence
				r.Evidence = st.Blocks[ln.Block].Evidence
			}
			regions = append(regions, r)
		}
		r := &regions[len(regions)-1]
		r.Box = r.Box.Union(ln.Box)
		r.Lines = append(r.Lines, ln)
		_ = keptIdx
	}
	// Table cells: fill from structure blocks whose cell
	// lines survived, with recognised lines attached.
	lineByStructIdx := map[int]Line{}
	for pos, idx := range keptIdx {
		lineByStructIdx[idx] = lines[pos]
	}
	for ri := range regions {
		if regions[ri].Role != BlockTable {
			continue
		}
		regionBlocks := map[int]bool{}
		for _, ln := range regions[ri].Lines {
			regionBlocks[ln.Block] = true
		}
		for bi, block := range st.Blocks {
			if block.Role != BlockTable || !regionBlocks[bi] {
				continue
			}
			for ci, cell := range block.Cells {
				var cellLines []Line
				for _, li := range block.CellLineIndexes[ci] {
					if ln, ok := lineByStructIdx[li]; ok {
						cellLines = append(cellLines, ln)
					}
				}
				if len(cellLines) > 0 {
					c := cell
					c.Lines = cellLines
					regions[ri].Cells = append(regions[ri].Cells, c)
				}
			}
		}
	}
	return regions
}
