package tompouce

import (
	"context"
	"image"
	"image/color"
	"strings"
	"testing"
)

// Synthetic structure pages: glyph-bar lines (vertical bars
// with gaps, like letter strokes) so density/weight
// evidence is text-like, not solid rectangles.

type structPage struct {
	img *image.Gray
}

func newStructPage(w, h int) *structPage {
	img := image.NewGray(image.Rect(0, 0, w, h))
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			img.SetGray(x, y, color.Gray{255})
		}
	}
	return &structPage{img}
}

func (p *structPage) rect(x0, y0, x1, y1 int) {
	for y := y0; y < y1; y++ {
		for x := x0; x < x1; x++ {
			p.img.SetGray(x, y, color.Gray{0})
		}
	}
}

// line draws a text line of glyph bars: bar width ~h/3,
// gaps ~h/4, word gaps every fifth bar.
func (p *structPage) line(x, y, w, h int) {
	bar := max(2, h/3)
	gap := max(2, h/4)
	for cx, n := x, 0; cx+bar <= x+w; n++ {
		p.rect(cx, y, cx+bar, y+h)
		cx += bar + gap
		if n%5 == 4 {
			cx += gap * 2
		}
	}
}

func (p *structPage) structure(t *testing.T) *Structure {
	t.Helper()
	st, err := New().Structure(context.Background(), p.img, &Options{DPI: 300})
	if err != nil {
		t.Fatal(err)
	}
	return st
}

func blocksOfRole(st *Structure, role BlockRole) []StructureBlock {
	var out []StructureBlock
	for _, b := range st.Blocks {
		if b.Role == role {
			out = append(out, b)
		}
	}
	return out
}

// Two columns under a heading, header/footer strips, spots
// in the margins vs punctuation inside a line.
func TestStructureColumnsHeadingHeaderFooterSpots(t *testing.T) {
	p := newStructPage(1000, 1400)
	p.line(820, 30, 90, 14)  // header: narrow, top strip
	p.line(80, 90, 560, 30)  // heading: big type, spanning
	for i := 0; i < 8; i++ { // two body columns
		y := 190 + i*27
		p.line(80, y, 380, 18)
		p.line(540, y, 380, 18)
	}
	p.rect(95, 190+14, 100, 190+19) // punctuation dot inside first line's band
	p.line(460, 1340, 80, 14)       // footer page number
	// Spots: margin dirt, small isolated components.
	p.rect(18, 300, 23, 305)
	p.rect(18, 700, 22, 704)
	p.rect(495, 500, 500, 505) // in the column gutter
	st := p.structure(t)
	if len(st.Columns) != 2 {
		t.Fatalf("columns %d, want 2: %+v", len(st.Columns), st.Columns)
	}
	if st.Columns[0].Box.Min.X > st.Columns[1].Box.Min.X {
		t.Errorf("columns not left-to-right: %+v", st.Columns)
	}
	if got := blocksOfRole(st, BlockHeading); len(got) != 1 {
		t.Errorf("heading blocks %d, want 1: %+v", len(got), st.Blocks)
	}
	if got := blocksOfRole(st, BlockHeader); len(got) != 1 {
		t.Errorf("header blocks %d, want 1", len(got))
	}
	if got := blocksOfRole(st, BlockFooter); len(got) != 1 {
		t.Errorf("footer blocks %d, want 1", len(got))
	}
	// Column-major suggested order: a left-column body
	// block orders before the right-column body block.
	var leftOrder, rightOrder = -1, -1
	for _, b := range st.Blocks {
		if b.Role == BlockBody && b.Column == 0 && leftOrder < 0 {
			leftOrder = b.Order
		}
		if b.Role == BlockBody && b.Column == 1 && rightOrder < 0 {
			rightOrder = b.Order
		}
	}
	if leftOrder < 0 || rightOrder < 0 || leftOrder > rightOrder {
		t.Errorf("column order left %d right %d", leftOrder, rightOrder)
	}
	// Spot prediction: margin dirt is spot, glyph bars and
	// the punctuation dot are text.
	spots, text := 0, 0
	for _, ci := range st.Ink {
		switch ci.Class {
		case InkSpot:
			spots++
			if ci.Reason == "" || ci.Confidence <= 0 {
				t.Errorf("spot without reason/confidence: %+v", ci)
			}
		case InkText:
			text++
		}
	}
	if spots < 3 {
		t.Errorf("spot ink %d, want >=3 (margin dirt + gutter spot)", spots)
	}
	if text < 50 {
		t.Errorf("text ink %d, want glyph bars classified text", text)
	}
	if len(st.Warnings) == 0 || !strings.Contains(st.Warnings[0], "spot") {
		t.Errorf("warnings do not name spot prediction: %v", st.Warnings)
	}
}

// A table grid with a caption under it.
func TestStructureTableAndCaption(t *testing.T) {
	p := newStructPage(900, 900)
	p.line(80, 60, 700, 18)
	p.line(80, 92, 700, 18)
	for r := 0; r < 4; r++ {
		y := 180 + r*48
		for _, x := range []int{80, 340, 600} {
			p.line(x, y, 150, 18)
		}
	}
	p.line(80, 180+4*48, 420, 12) // caption, small type
	p.line(80, 520, 700, 18)
	p.line(80, 552, 700, 18)
	st := p.structure(t)
	tables := blocksOfRole(st, BlockTable)
	if len(tables) != 1 {
		t.Fatalf("table blocks %d, want 1: %+v", len(tables), st.Blocks)
	}
	if len(tables[0].Cells) != 12 {
		t.Errorf("table cells %d, want 12", len(tables[0].Cells))
	}
	rows, cols := map[int]bool{}, map[int]bool{}
	for _, c := range tables[0].Cells {
		rows[c.Row], cols[c.Column] = true, true
	}
	if len(rows) != 4 || len(cols) != 3 {
		t.Errorf("table grid rows %d cols %d, want 4x3", len(rows), len(cols))
	}
	if got := blocksOfRole(st, BlockCaption); len(got) != 1 {
		t.Errorf("caption blocks %d, want 1: %+v", len(got), st.Blocks)
	}
	for _, ln := range st.Lines {
		if ln.Role == LineTableCell && ln.Block < 0 {
			t.Errorf("table-cell line without block: %+v", ln)
		}
	}
}

// Screenplay shape without screenplay assumptions: action
// measure, narrow indented dialogue measure.
func TestStructureDialogueBlock(t *testing.T) {
	p := newStructPage(900, 800)
	p.line(80, 60, 700, 18)
	p.line(80, 92, 700, 18)
	p.line(380, 160, 110, 18) // speaker
	p.line(300, 192, 260, 18) // dialogue
	p.line(300, 224, 240, 18)
	p.line(80, 300, 700, 18)
	p.line(80, 332, 640, 18)
	st := p.structure(t)
	dlg := blocksOfRole(st, BlockDialogue)
	if len(dlg) == 0 {
		t.Fatalf("no dialogue block: %+v", st.Blocks)
	}
	found := false
	for _, b := range dlg {
		if len(b.LineIndexes) >= 2 && len(b.Evidence) > 0 {
			found = true
		}
	}
	if !found {
		t.Errorf("dialogue blocks lack multi-line evidence block: %+v", dlg)
	}
}

// Staff system and a solid figure.
func TestStructureMusicAndFigure(t *testing.T) {
	p := newStructPage(900, 900)
	p.line(80, 50, 700, 18)
	for i := 0; i < 5; i++ {
		p.rect(100, 120+i*14, 760, 123+i*14) // staff rules
	}
	p.line(80, 240, 700, 18)
	p.rect(120, 320, 760, 500) // solid figure
	p.line(120, 560, 400, 12)  // caption
	st := p.structure(t)
	if got := blocksOfRole(st, BlockMusic); len(got) != 1 {
		t.Errorf("music blocks %d, want 1: %+v", len(got), st.Blocks)
	}
	if got := blocksOfRole(st, BlockFigure); len(got) != 1 {
		t.Errorf("figure blocks %d, want 1: %+v", len(got), st.Blocks)
	}
	staff := false
	for _, g := range st.Graphics {
		if g.Kind == GraphicStaff {
			staff = true
		}
	}
	if !staff {
		t.Errorf("no GraphicStaff in %+v", st.Graphics)
	}
}

// Structure on the fixture: dialogue blocks found, no
// spurious columns from scene numbers, lines carry roles.
func TestStructureFixture(t *testing.T) {
	_, img := engOCR(t)
	st, err := New().Structure(context.Background(), img, nil)
	if err != nil {
		t.Fatal(err)
	}
	if len(st.Lines) != 17 {
		t.Fatalf("structure lines %d, want 17", len(st.Lines))
	}
	if len(st.Columns) != 0 {
		t.Errorf("fixture columns %d, want 0 (scene numbers are not columns)", len(st.Columns))
	}
	if len(blocksOfRole(st, BlockDialogue)) == 0 {
		t.Errorf("no dialogue block on screenplay fixture: %+v", st.Blocks)
	}
	for i, ln := range st.Lines {
		if ln.Block < 0 || ln.Block >= len(st.Blocks) {
			t.Errorf("line %d block %d out of range", i, ln.Block)
		}
	}
}

// OCR in context: RegionHints sees blocks, Skip excludes a
// dialogue block from the reading and counts it; default
// read carries Structure and roles with unchanged text.
func TestReadRegionHintsSkipDialogue(t *testing.T) {
	o, img := engOCR(t)
	base, err := o.Read(context.Background(), img, nil)
	if err != nil {
		t.Fatal(err)
	}
	if base.Structure == nil {
		t.Fatal("model page read has no Page.Structure")
	}
	if !strings.Contains(base.Text(), "Just one left.") {
		t.Fatalf("baseline text missing dialogue: %q", base.Text())
	}
	roleSeen := false
	for _, r := range base.Regions {
		if r.Role == BlockDialogue {
			roleSeen = true
		}
	}
	if !roleSeen {
		t.Errorf("no dialogue region in %+v", base.Regions)
	}
	seen := 0
	page, err := o.Read(context.Background(), img, &Options{
		RegionHints: func(b StructureBlock) *RegionOptions {
			seen++
			if b.Role == BlockDialogue {
				return &RegionOptions{Skip: true}
			}
			return nil
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	if seen == 0 {
		t.Error("RegionHints never called")
	}
	if strings.Contains(page.Text(), "Just one left.") {
		t.Errorf("skipped dialogue still read: %q", page.Text())
	}
	if !strings.Contains(page.Text(), "biscuit tin") {
		t.Errorf("non-skipped text lost: %q", page.Text())
	}
	joined := strings.Join(page.Warnings, "\n")
	if !strings.Contains(joined, "RegionHints") || !strings.Contains(joined, "skipped") {
		t.Errorf("warnings do not count hint skip: %v", page.Warnings)
	}
}

// RegionHints charset actually restricts a block's decode:
// heading blocks read with a caps-only charset still read,
// and a block restricted to digits cannot emit letters.
func TestReadRegionHintsCharset(t *testing.T) {
	o, img := engOCR(t)
	page, err := o.Read(context.Background(), img, &Options{
		RegionHints: func(b StructureBlock) *RegionOptions {
			if b.Role == BlockHeading {
				return &RegionOptions{Charset: "0123456789"}
			}
			return nil
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	for _, ln := range page.Lines() {
		if ln.Role != LineHeading {
			continue
		}
		for _, w := range ln.Words {
			for _, r := range w.Text {
				if r < '0' || r > '9' {
					t.Errorf("heading word %q emitted outside digit charset", w.Text)
				}
			}
		}
	}
	if !strings.Contains(page.Text(), "KITCHEN") {
		t.Errorf("body text lost under heading charset hint: %q", page.Text())
	}
}
