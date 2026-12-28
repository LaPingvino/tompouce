package traineddata_test

import (
	"strings"
	"testing"

	"github.com/LaPingvino/tompouce/internal/traineddata"
)

func TestEngDawgs(t *testing.T) {
	f, err := traineddata.Parse(eng(t))
	if err != nil {
		t.Fatal(err)
	}
	cases := []struct {
		typ      traineddata.Type
		edges    int
		words    int
		mustHave []string
		mustNot  []string
	}{
		{traineddata.LSTMSystemDawg, 461848, 338080,
			[]string{"the", "The", "hello", "screenplay", "dictionary", "zebra", "Cat", "cat", "internet"},
			[]string{"tompouce", "xyzzy", "COVID"}},
		{traineddata.LSTMPuncDawg, 539, 561, nil, nil},
		{traineddata.LSTMNumberDawg, 591, 442, nil, nil},
	}
	for _, c := range cases {
		d, err := f.Dawg(c.typ)
		if err != nil {
			t.Fatalf("%s: %v", c.typ, err)
		}
		if d.Edges() != c.edges || d.UnicharsetSize != 112 {
			t.Errorf("%s: %d edges, unicharset %d; want %d edges, 112",
				c.typ, d.Edges(), d.UnicharsetSize, c.edges)
		}
		words, err := f.DawgWords(c.typ)
		if err != nil {
			t.Fatalf("%s words: %v", c.typ, err)
		}
		if len(words) != c.words {
			t.Errorf("%s: %d words extracted, want %d", c.typ, len(words), c.words)
		}
		set := make(map[string]bool, len(words))
		for _, w := range words {
			set[w] = true
		}
		for _, w := range c.mustHave {
			if !set[w] {
				t.Errorf("%s: known word %q missing from extraction", c.typ, w)
			}
		}
		for _, w := range c.mustNot {
			if set[w] {
				t.Errorf("%s: nonsense %q present in extraction", c.typ, w)
			}
		}
		t.Logf("%s: %d edges, %d words, first %q", c.typ, d.Edges(), len(words), words[0])
	}
	// Punc/number dawgs are patterns: NULL is the wildcard.
	punc, err := f.DawgWords(traineddata.LSTMPuncDawg)
	if err != nil {
		t.Fatal(err)
	}
	foundPattern := false
	for _, w := range punc {
		if strings.Contains(w, "NULL") {
			foundPattern = true
			break
		}
	}
	if !foundPattern {
		t.Errorf("punc dawg patterns should contain the NULL wildcard")
	}
}

func TestDawgCorrupt(t *testing.T) {
	f, err := traineddata.Parse(eng(t))
	if err != nil {
		t.Fatal(err)
	}
	good := f.Bytes(traineddata.LSTMSystemDawg)
	mutate := func(fn func([]byte)) []byte {
		b := make([]byte, len(good))
		copy(b, good)
		fn(b)
		return b
	}
	cases := map[string][]byte{
		"empty":           {},
		"truncated":       good[:100],
		"bad magic":       mutate(func(b []byte) { b[0] = 0 }),
		"huge edge count": mutate(func(b []byte) { b[9] = 0x7f }),
		"letter out of range": mutate(func(b []byte) {
			// First edge: letter id 127, beyond the 112 unichars.
			b[10] = 0x7f
		}),
		"next node out of range": mutate(func(b []byte) {
			// First edge: next-node index far past the array.
			b[15] = 0xff
			b[16] = 0xff
		}),
		"unterminated root run": mutate(func(b []byte) {
			// Clear the last-edge flag on every root-run edge
			// (the first 67 edges) and the run never ends
			// inside the array... it ends at the next marked
			// edge, so instead truncate the array mid-run by
			// declaring fewer edges than the header size.
			b[6] = 10
			b[7], b[8], b[9] = 0, 0, 0
		}),
	}
	for name, b := range cases {
		if _, err := traineddata.ParseDawg(b); err == nil {
			t.Errorf("%s: ParseDawg succeeded, want error", name)
		}
	}
}
