package traineddata

import (
	"encoding/binary"
	"fmt"
	"math/bits"
)

// Squished DAWG parsing: Tesseract's dictionary components
// (lstm-system-dawg, lstm-punc-dawg, lstm-number-dawg, and the
// legacy equivalents).
//
// Format sources (read 2026-12-28, no code copied): Tesseract
// src/dict/dawg.h and dawg.cpp — SquishedDawg::
// read_squished_dawg reads an int16 magic (kDawgMagicNumber 42),
// int32 unicharset size, int32 edge count, then that many
// 64-bit EDGE_RECORDs; Dawg::init derives the edge bit masks
// from the unicharset size (NUM_FLAG_BITS 3 flag bits above the
// letter id, next-node index above the flags); write_squished_
// dawg writes forward edges only, each node's edges a run ending
// in a last-edge marker. The flag order and walk below were
// verified against the eng fixture: root edges are plausible
// start letters, single-letter words (I, a) carry the
// end-of-word flag, and the walk yields 338,080 English words.
//
// Edge record layout, low to high bits:
//   - letter: unichar id, letterBits wide (bits to hold
//     unicharsetSize-1; 7 for eng's 112)
//   - flags, 3 bits: bit0 last edge of the node's run,
//     bit1 backward edge (absent in squished dawgs),
//     bit2 end of word
//   - next node: index into the edge array where the child
//     node's run starts; 0 means no continuation (a word may
//     still end here via the end-of-word flag)
//
// The punc and number dawgs are patterns, not word lists: the
// NULL unichar (id 0) is their wildcard placeholder, so their
// extracted strings contain the literal text "NULL" where a
// word or digit run belongs.

// Dawg is a parsed squished DAWG component.
type Dawg struct {
	UnicharsetSize int
	edges          []uint64
	letterBits     int
}

const (
	dawgFlagLast     = 1
	dawgFlagBackward = 2
	dawgFlagWordEnd  = 4
)

// ParseDawg parses and validates one squished DAWG component.
// Validation is strict — magic, exact size, letter ids and
// next-node indexes in range, every node's edge run terminated —
// because a malformed edge table must error here, not walk off
// the array later.
func ParseDawg(b []byte) (*Dawg, error) {
	if len(b) < 10 {
		return nil, fmt.Errorf("traineddata: dawg %d bytes, too small for a header", len(b))
	}
	le := binary.LittleEndian
	if magic := int16(le.Uint16(b)); magic != 42 {
		return nil, fmt.Errorf("traineddata: dawg magic %d, want 42", magic)
	}
	ucsSize := int(int32(le.Uint32(b[2:])))
	numEdges := int(int32(le.Uint32(b[6:])))
	if ucsSize <= 0 || ucsSize > 1<<20 {
		return nil, fmt.Errorf("traineddata: dawg unicharset size %d implausible", ucsSize)
	}
	if numEdges <= 0 || numEdges > 1<<28 {
		return nil, fmt.Errorf("traineddata: dawg edge count %d implausible", numEdges)
	}
	if want := 10 + 8*numEdges; len(b) != want {
		return nil, fmt.Errorf("traineddata: dawg %d bytes, header declares %d edges (%d bytes)",
			len(b), numEdges, want)
	}
	d := &Dawg{UnicharsetSize: ucsSize, letterBits: bits.Len(uint(ucsSize - 1))}
	if d.letterBits == 0 {
		d.letterBits = 1
	}
	d.edges = make([]uint64, numEdges)
	for i := range d.edges {
		d.edges[i] = le.Uint64(b[10+8*i:])
		letter, flags, next := d.decode(d.edges[i])
		if letter >= ucsSize {
			return nil, fmt.Errorf("traineddata: dawg edge %d letter id %d outside unicharset of %d",
				i, letter, ucsSize)
		}
		if flags&dawgFlagBackward != 0 {
			return nil, fmt.Errorf("traineddata: dawg edge %d is a backward edge; squished dawgs hold forward edges only", i)
		}
		if next >= numEdges {
			return nil, fmt.Errorf("traineddata: dawg edge %d next node %d outside %d edges",
				i, next, numEdges)
		}
	}
	// Every node run reachable as a next-node target (and the
	// root run at 0) must terminate with a last-edge marker
	// before the array ends.
	seen := make([]bool, numEdges)
	seen[0] = true
	for i := range d.edges {
		if _, _, next := d.decode(d.edges[i]); next != 0 {
			seen[next] = true
		}
	}
	for node, isNode := range seen {
		if !isNode {
			continue
		}
		for i := node; ; i++ {
			if i >= numEdges {
				return nil, fmt.Errorf("traineddata: dawg node run at %d is unterminated", node)
			}
			if _, flags, _ := d.decode(d.edges[i]); flags&dawgFlagLast != 0 {
				break
			}
		}
	}
	return d, nil
}

func (d *Dawg) decode(edge uint64) (letter, flags, next int) {
	letter = int(edge & uint64(1<<d.letterBits-1))
	flags = int(edge>>d.letterBits) & 7
	next = int(edge >> (d.letterBits + 3))
	return letter, flags, next
}

// Edges is the edge record count.
func (d *Dawg) Edges() int { return len(d.edges) }

// Words extracts every word (or pattern, for punc/number dawgs)
// the dawg holds, in dawg walk order, by joining unichar texts.
// The unicharset must be the one the dawg was built against.
// A depth and total cap guard against pathological graphs: a
// real dictionary word is short, and extraction must terminate.
func (d *Dawg) Words(unichars []Unichar) ([]string, error) {
	if len(unichars) != d.UnicharsetSize {
		return nil, fmt.Errorf("traineddata: dawg built for unicharset of %d, given %d",
			d.UnicharsetSize, len(unichars))
	}
	const maxDepth = 128
	const maxWords = 4 << 20
	// DFS over a shared byte buffer, copying to a string only
	// at word ends: the auto-dictionary walks eng's whole
	// system DAWG on first read, and prefix-string
	// concatenation per edge was most of its cost. Words come
	// out in depth-first edge order.
	out := make([]string, 0, min(len(d.edges), maxWords))
	var buf []byte
	var walkErr error
	var walk func(node, depth int)
	walk = func(node, depth int) {
		if walkErr != nil {
			return
		}
		if depth > maxDepth {
			walkErr = fmt.Errorf("traineddata: dawg word deeper than %d unichars", maxDepth)
			return
		}
		for i := node; ; i++ {
			letter, flags, next := d.decode(d.edges[i])
			text := unichars[letter].Text
			buf = append(buf, text...)
			if flags&dawgFlagWordEnd != 0 {
				out = append(out, string(buf))
				if len(out) > maxWords {
					walkErr = fmt.Errorf("traineddata: dawg holds more than %d words", maxWords)
					return
				}
			}
			if next != 0 {
				walk(next, depth+1)
				if walkErr != nil {
					return
				}
			}
			buf = buf[:len(buf)-len(text)]
			if flags&dawgFlagLast != 0 {
				break
			}
		}
	}
	walk(0, 0)
	if walkErr != nil {
		return nil, walkErr
	}
	return out, nil
}

// Dawg parses one DAWG component of the file by type
// (LSTMSystemDawg, LSTMPuncDawg, LSTMNumberDawg, or the legacy
// SystemDawg/PuncDawg/NumberDawg).
func (f *File) Dawg(t Type) (*Dawg, error) {
	b := f.Bytes(t)
	if b == nil {
		return nil, fmt.Errorf("traineddata: no %s component", t)
	}
	return ParseDawg(b)
}

// DawgWords extracts the word list of one DAWG component,
// using the file's own unicharset.
func (f *File) DawgWords(t Type) ([]string, error) {
	d, err := f.Dawg(t)
	if err != nil {
		return nil, err
	}
	ucs, err := f.Unicharset()
	if err != nil {
		return nil, err
	}
	return d.Words(ucs)
}
