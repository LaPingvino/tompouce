package lstm

import (
	"os"
	"strings"
	"testing"
)

// The CTC blank is the network header's nullChar, not
// codeRange-1: eng agrees with both (110), fas does not
// (identity recoder, blank 2 = Broken's code, codeRange 95).
// A codeRange-1 blank made fas emit |Broken|0|1 between every
// character and treated a real character as blank.
func TestBlankFromNullChar(t *testing.T) {
	eng := loadEng(t)
	if eng.Blank != 110 || eng.CodeRange != 111 || eng.RTL {
		t.Errorf("eng blank %d range %d rtl %v, want 110/111/false",
			eng.Blank, eng.CodeRange, eng.RTL)
	}
	data, err := os.ReadFile("../../testdata/fas.traineddata")
	if err != nil {
		t.Fatal(err)
	}
	fas, err := LoadModel(data)
	if err != nil {
		t.Fatal(err)
	}
	if fas.Blank != 2 || fas.CodeRange != 95 || !fas.RTL {
		t.Errorf("fas blank %d range %d rtl %v, want 2/95/true",
			fas.Blank, fas.CodeRange, fas.RTL)
	}
	// Broken's recoder code is the blank; Joined (1) is a
	// distinct special decode must drop, never emit.
	if got := fas.Recoder[2].Codes; len(got) != 1 || int(got[0]) != fas.Blank {
		t.Errorf("fas Broken codes %v, want [%d]", got, fas.Blank)
	}
	if fas.Unichars[1].Text != "Joined" || fas.Recoder[1].Codes[0] != 1 {
		t.Errorf("fas unichar 1 %q codes %v, want Joined/[1]",
			fas.Unichars[1].Text, fas.Recoder[1].Codes)
	}
}

// Visual-to-logical reversal: RTL words reverse, embedded
// digit/Latin runs keep internal order, separators land on the
// logical side. Synthetic scan-order chars: "ایند 123 abc مالس"
// is the visual form of "سلام abc 123 دنیا" (segments reversed,
// LTR runs intact).
func TestVisualToLogical(t *testing.T) {
	visual := "ایند 123 abc مالس"
	var chars []Char
	space := false
	for _, r := range visual {
		if r == ' ' {
			space = true
			continue
		}
		chars = append(chars, Char{Text: string(r), SpaceBefore: space})
		space = false
	}
	out := visualToLogical(chars)
	var b strings.Builder
	for i, c := range out {
		if i > 0 && c.SpaceBefore {
			b.WriteByte(' ')
		}
		b.WriteString(c.Text)
	}
	if got, want := b.String(), "سلام abc 123 دنیا"; got != want {
		t.Errorf("visualToLogical %q, want %q", got, want)
	}
	// Arabic-Indic digit run likewise stays in order.
	visual = "ایند ۱۲۳ مالس"
	chars, space = nil, false
	for _, r := range visual {
		if r == ' ' {
			space = true
			continue
		}
		chars = append(chars, Char{Text: string(r), SpaceBefore: space})
		space = false
	}
	out = visualToLogical(chars)
	b.Reset()
	for i, c := range out {
		if i > 0 && c.SpaceBefore {
			b.WriteByte(' ')
		}
		b.WriteString(c.Text)
	}
	if got, want := b.String(), "سلام ۱۲۳ دنیا"; got != want {
		t.Errorf("visualToLogical digits %q, want %q", got, want)
	}
}
