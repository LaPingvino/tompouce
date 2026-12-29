package tompouce

import (
	"image"
	"image/color"
	"testing"
)

// Synthetic typographic evidence: glyphs as bars, so stroke
// width, shear, height and colour are exact by construction.
func TestFillEvidenceSynthetic(t *testing.T) {
	img := image.NewRGBA(image.Rect(0, 0, 600, 400))
	for y := 0; y < 400; y++ {
		for x := 0; x < 600; x++ {
			img.Set(x, y, color.White)
		}
	}
	black := color.RGBA{0, 0, 0, 255}
	blue := color.RGBA{0, 0, 200, 255}
	// word draws n bars of stroke width sw, height h, top y,
	// starting x; shear shifts top rows right.
	word := func(x, y, n, sw, h, shear int, c color.Color) image.Rectangle {
		for i := 0; i < n; i++ {
			bx := x + i*(sw+4)
			for yy := 0; yy < h; yy++ {
				shift := 0
				if shear > 0 {
					shift = shear * (h - yy) / h
				}
				for xx := 0; xx < sw; xx++ {
					img.Set(bx+shift+xx, y+yy, c)
				}
			}
		}
		return image.Rect(x, y, x+n*(sw+4)+shear, y+h)
	}
	mk := func(text string, box image.Rectangle) Word {
		return Word{Text: text, Box: box}
	}
	lines := []Line{
		{Box: image.Rect(10, 10, 400, 34), Words: []Word{
			mk("body", word(10, 10, 4, 2, 24, 0, black)),
			mk("text", word(60, 10, 4, 2, 24, 0, black)),
			mk("here", word(110, 10, 4, 2, 24, 0, black)),
			mk("more", word(160, 10, 4, 2, 24, 0, black)),
		}},
		{Box: image.Rect(10, 60, 200, 96), Words: []Word{
			mk("Heading", word(10, 60, 7, 5, 36, 0, black)),
		}},
		{Box: image.Rect(10, 120, 200, 144), Words: []Word{
			mk("italic", word(10, 120, 6, 2, 24, 7, black)),
			mk("plain", word(80, 120, 5, 2, 24, 0, black)),
		}},
		{Box: image.Rect(10, 170, 200, 194), Words: []Word{
			mk("note", word(10, 170, 4, 2, 24, 0, black)),
			mk("1", word(55, 170, 1, 2, 12, 0, black)), // superscript: bottom raised
		}},
		{Box: image.Rect(10, 220, 300, 244), Words: []Word{
			mk("blue", word(10, 220, 4, 2, 24, 0, blue)),
			mk("black", word(60, 220, 5, 2, 24, 0, black)),
		}},
		{Box: image.Rect(10, 270, 300, 294), Words: []Word{
			mk("Title", word(10, 270, 5, 2, 24, 0, black)),
			mk("ONE", word(70, 277, 3, 2, 17, 0, black)), // small caps height
		}},
	}
	ink := inkMap(img, img.Bounds())
	fillEvidence(img, ink, img.Bounds(), lines)

	body := lines[0].Words[0]
	if body.Style.Bold || body.Style.Italic || body.Style.Confidence == 0 {
		t.Errorf("body style = %+v, want measured regular", body.Style)
	}
	// Baseline = mode of ink bottoms; Size x-height-derived
	// ("more" is x-height-only, ink 24 => em 48), not band.
	if lines[0].Baseline != 34 || lines[0].XHeight != 24 || lines[0].Size != 48 {
		t.Errorf("baseline/xheight/size = %v/%v/%v, want 34/24/48",
			lines[0].Baseline, lines[0].XHeight, lines[0].Size)
	}
	if body.Weight < 0.8 || body.Weight > 1.25 {
		t.Errorf("body weight = %v, want ~1 evidence", body.Weight)
	}
	head := lines[1].Words[0]
	if head.Weight < 1.35 {
		t.Errorf("heading weight = %v, want >=1.35 evidence", head.Weight)
	}
	if !head.Style.Bold {
		t.Errorf("heading style = %+v, want bold (stroke vs page median)", head.Style)
	}
	if lines[1].Size <= lines[0].Size {
		t.Errorf("heading size %v not > body %v", lines[1].Size, lines[0].Size)
	}
	if lines[2].Words[0].Shear < 0.12 {
		t.Errorf("italic shear = %v, want >=0.12 evidence", lines[2].Words[0].Shear)
	}
	if !lines[2].Words[0].Style.Italic {
		t.Errorf("italic style = %+v, want italic", lines[2].Words[0].Style)
	}
	if lines[2].Words[1].Style.Italic {
		t.Errorf("plain style = %+v, want not italic", lines[2].Words[1].Style)
	}
	if rise := lines[3].Words[1].Rise; rise < 8 {
		t.Errorf("superscript rise = %v, want >=8 (footnote marker evidence)", rise)
	}
	if lines[3].Words[0].Rise != 0 {
		t.Errorf("body rise = %v, want 0", lines[3].Words[0].Rise)
	}
	if ink := lines[4].Words[0].Ink; ink == "" {
		t.Errorf("blue ink = %q, want #rrggbb", ink)
	}
	if lines[4].Ink == "" {
		t.Errorf("line ink empty, want mean chromatic ink")
	}
	if ink := lines[4].Words[1].Ink; ink != "" {
		t.Errorf("black ink = %q, want \"\" (black/unknown)", ink)
	}
	if !lines[5].Words[1].Style.SmallCaps {
		t.Errorf("smallcaps style = %+v, want small-caps", lines[5].Words[1].Style)
	}
}

func TestCellWidthMonospace(t *testing.T) {
	mkLine := func(advances []int) Line {
		var chars []Char
		x := 0
		for _, a := range advances {
			chars = append(chars, Char{Text: "x", Box: image.Rect(x, 0, x+6, 20)})
			x += a
		}
		return Line{Words: []Word{{Text: "x", Chars: chars}}}
	}
	mono := mkLine([]int{10, 10, 10, 20, 10, 10, 10, 10, 10, 10})
	if got := cellWidth(&mono); got != 10 {
		t.Errorf("mono cell width = %v, want 10", got)
	}
	prop := mkLine([]int{6, 14, 8, 18, 7, 15, 9, 17, 6, 13})
	if got := cellWidth(&prop); got != 0 {
		t.Errorf("proportional cell width = %v, want 0 unknown", got)
	}
}

func TestWarningDetailsStructured(t *testing.T) {
	p := &Page{Warnings: []string{
		"real LSTM engine, CTC beam decode; structure-first layout",
		"structure: 3 block(s), 1 column(s)",
		"5 junk line(s) suppressed (empty)",
		"2 line segment(s) could not be recognised and carry no words",
		"language not detected (auto): baseline does not detect",
	}}
	p.syncWarningDetails()
	if len(p.WarningDetails) != len(p.Warnings) {
		t.Fatalf("details %d != warnings %d", len(p.WarningDetails), len(p.Warnings))
	}
	for i, d := range p.WarningDetails {
		if d.Text != p.Warnings[i] {
			t.Errorf("detail %d text mismatch", i)
		}
	}
	if p.WarningDetails[0].Kind != "info" || p.WarningDetails[0].Severity != SeverityInfo {
		t.Errorf("engine warning = %+v, want kind info severity info", p.WarningDetails[0])
	}
	// Consumer filter: drop info, keep caveats, no text matching.
	var kept []Warning
	for _, d := range p.WarningDetails {
		if d.Kind != "info" {
			kept = append(kept, d)
		}
	}
	if len(kept) != 3 || kept[1].Severity != SeverityError {
		t.Errorf("kept = %+v, want 3 caveats with failure as error", kept)
	}
}

// Region Kind/Cells from structure roles (header/footer/
// caption/table), the Page-level shape InQuire consumes.
func TestRegionsFromStructureKinds(t *testing.T) {
	roles := []LineRole{LineHeader, LineBody, LineCaption, LineTableCell, LineTableCell, LineFooter}
	var found []layoutLine
	var lines []Line
	var kept []int
	for i, r := range roles {
		box := image.Rect(10, i*50, 200, i*50+20)
		found = append(found, layoutLine{Box: box, Band: box})
		lines = append(lines, Line{Box: box, Role: r, Block: i, Words: []Word{{Text: "x", Box: box}}})
		kept = append(kept, i)
	}
	st := &Structure{}
	for i, r := range roles {
		b := StructureBlock{Role: blockRoleOf(r), Box: lines[i].Box, LineIndexes: []int{i}, Confidence: 0.8}
		st.Blocks = append(st.Blocks, b)
	}
	// One table block covering both cell lines, as
	// buildBlocks produces.
	lines[4].Block = 3
	st.Blocks[3].LineIndexes = []int{3, 4}
	st.Blocks[3].Cells = []Cell{
		{Box: lines[3].Box, Row: 0, Column: 0},
		{Box: lines[4].Box, Row: 1, Column: 0},
	}
	st.Blocks[3].CellLineIndexes = [][]int{{3}, {4}}
	regions := regionsFromStructure(kept, found, lines, "en", st)
	want := []RegionKind{RegionHeader, RegionText, RegionCaption, RegionTable, RegionFooter}
	// Two table lines group into one table region.
	if len(regions) != len(want) {
		t.Fatalf("regions = %d %+v, want %d", len(regions), regions, len(want))
	}
	for i, k := range want {
		if regions[i].Kind != k {
			t.Errorf("region %d kind = %v, want %v", i, regions[i].Kind, k)
		}
	}
	if len(regions[3].Cells) != 2 || regions[3].Cells[0].Lines[0].Words[0].Text != "x" {
		t.Errorf("table cells = %+v, want 2 cells with recognised lines", regions[3].Cells)
	}
}

func TestFillLumEquivalence(t *testing.T) {
	// Deterministic pseudo-random pixels incl. alpha edges.
	next := uint32(12345)
	rnd := func() uint8 { next = next*1664525 + 1013904223; return uint8(next >> 24) }
	b := image.Rect(3, 2, 40, 30)
	imgs := []image.Image{
		image.NewGray(image.Rect(0, 0, 50, 40)),
		image.NewRGBA(image.Rect(0, 0, 50, 40)),
		image.NewNRGBA(image.Rect(0, 0, 50, 40)),
	}
	for _, img := range imgs {
		for y := 0; y < 40; y++ {
			for x := 0; x < 50; x++ {
				switch im := img.(type) {
				case *image.Gray:
					im.Pix[im.PixOffset(x, y)] = rnd()
				case *image.RGBA:
					i := im.PixOffset(x, y)
					im.Pix[i], im.Pix[i+1], im.Pix[i+2], im.Pix[i+3] = rnd(), rnd(), rnd(), rnd()
				case *image.NRGBA:
					i := im.PixOffset(x, y)
					a := rnd()
					if (x+y)%3 == 0 {
						a = 0xff
					}
					im.Pix[i], im.Pix[i+1], im.Pix[i+2], im.Pix[i+3] = rnd(), rnd(), rnd(), a
				}
			}
		}
		lum := make([]uint8, b.Dx()*b.Dy())
		var hist [256]int
		fillLum(img, b, lum, &hist)
		n := 0
		for y := b.Min.Y; y < b.Max.Y; y++ {
			for x := b.Min.X; x < b.Max.X; x++ {
				if want := lumAt(img, x, y); lum[(y-b.Min.Y)*b.Dx()+(x-b.Min.X)] != want {
					t.Fatalf("%T at %d,%d: fillLum != lumAt %d", img, x, y, want)
				}
				n++
			}
		}
		total := 0
		for _, c := range hist {
			total += c
		}
		if total != n {
			t.Fatalf("%T hist total %d != %d", img, total, n)
		}
	}
}
