package tompouce

import (
	"bytes"
	_ "embed"
	"fmt"
	"sort"
	"strconv"
	"strings"
)

// Sitelen Pona support: Toki Pona's logographic script, one
// glyph per word, read by reference-sheet template matching
// against a bundled profile. There is no ISO 15924 script code
// and no Tesseract model for it; the tag is tok-Qabp, our
// provisional private-use code (Qaaa-Qabx range, CLDR-excluded
// subrange, p for pona). Aliases tok-Qaap, tok-Qpon, tok-Spon,
// tok-x-sitelen-pona and the heuristic tok-notLatn all resolve
// to the same plan (see tagAliases), except tok-notLatn,
// which is the union recogniser over all three sitelen
// systems (SitelenUnionPack): sitelen pona tok-Qabp, sitelen
// sitelen tok-Qabs (Jonathan Gabel's system) and sitelen nimi
// tok-Qabn (sitelen pona pi jan Mimoku). Only sitelen pona
// has a bundled profile yet; the other two join the union
// when a chart/font is available, and explicit Qabs/Qabn
// reads restrict to that system (table and recipe for now).
//
// The bundled profile was Learn()ed from a chart rendered in
// nasin-nanpa 4.0.2 UCSUR (jan Itan, MIT licence), glyphs at
// their UCSUR private-use codepoints U+F1900..; each glyph rune
// is glossed to its word, so Read returns Latin transcription
// by default and UCSUR PUA under OutputScript (dual output,
// below). Provenance and regeneration:
// profiles/README.md. The dictionary is the profile's 148
// gloss words at uniform weight — the pu core is public domain
// (Sonja Lang), and usage weights (sona Linku, CC BY-SA) are
// deliberately not bundled; callers can layer them.
//
// Honest bounds: same-font spaced print is what the templates
// know. Cartouches (proper names), long pi, stacked/scaled
// compounds and glyph variants are not handled; handwriting is
// unproven; tightly-set text can cluster glyphs together,
// because several glyphs are detached strokes whose internal
// gaps approach the gap between glyphs.

//go:embed profiles/tok-qabp.json
var sitelenPonaProfileJSON []byte

// SitelenPonaProfile is the bundled sitelen pona reference
// profile: 148 word glyphs, clustered, glossed to words.
func SitelenPonaProfile() (*Profile, error) {
	p, err := LoadProfile(bytes.NewReader(sitelenPonaProfileJSON))
	if err != nil {
		return nil, fmt.Errorf("tompouce: bundled sitelen pona profile: %w", err)
	}
	return p, nil
}

// SitelenUnionPack is the tok-notLatn recogniser: anything
// that should be Toki Pona and is not Latin letters, read
// against all sitelen systems at once — the split into
// sitelen pona (tok-Qabp), sitelen sitelen (tok-Qabs) and
// sitelen nimi (tok-Qabn) is a suggestion, not a wall. The
// bundled profile covers sitelen pona today; extra profiles
// (a sitelen sitelen chart, jan Mimoku's sitelen nimi sheet)
// join by passing them here, and matches then attribute each
// glyph to its system with line/page language by vote.
// Explicit tok-Qabp/Qabs/Qabn reads restrict to one system.
func SitelenUnionPack(extra ...*Profile) (LanguagePack, error) {
	pona, err := SitelenPonaProfile()
	if err != nil {
		return LanguagePack{}, err
	}
	profiles := append([]*Profile{pona}, extra...)
	union, err := UnionProfiles(profiles...)
	if err != nil {
		return LanguagePack{}, err
	}
	union.Language = "tok-notLatn"
	union.Script = "Sitelen_Pona+Sitelen_Sitelen+Sitelen_Nimi"
	words := map[string]bool{}
	for _, prof := range profiles {
		for _, w := range prof.Gloss {
			words[w] = true
		}
	}
	sorted := make([]string, 0, len(words))
	for w := range words {
		sorted = append(sorted, w)
	}
	sort.Strings(sorted)
	entries := make([]DictEntry, 0, len(sorted))
	for _, w := range sorted {
		entries = append(entries, DictEntry{Word: w, Lang: "tok", Weight: 1})
	}
	f, _ := LanguageFallback("tok-notLatn")
	return LanguagePack{
		Language:   "tok-notLatn",
		Script:     union.Script,
		Dictionary: BuildWeightedDictionary(entries),
		Profile:    union,
		Fallback:   f,
	}, nil
}

// SitelenPonaPack is the bundled language pack for tok-Qabp:
// reference profile plus dictionary, ready for Read via
// pack.Options(). PackFor returns it for every sitelen pona
// alias tag.
func SitelenPonaPack() (LanguagePack, error) {
	profile, err := SitelenPonaProfile()
	if err != nil {
		return LanguagePack{}, err
	}
	words := make([]string, 0, len(profile.Gloss))
	for _, w := range profile.Gloss {
		words = append(words, w)
	}
	sort.Strings(words)
	entries := make([]DictEntry, 0, len(words))
	for _, w := range words {
		entries = append(entries, DictEntry{Word: w, Lang: "tok", Weight: 1})
	}
	f, _ := LanguageFallback("tok-Qabp")
	return LanguagePack{
		Language:   "tok-Qabp",
		Script:     "Sitelen_Pona",
		Dictionary: BuildWeightedDictionary(entries),
		Profile:    profile,
		Fallback:   f,
	}, nil
}

// Dual output: sitelen pona reads return Latin transcription
// by default, UCSUR private-use codepoints under
// Options.OutputForm=OutputScript, and both as structured
// evidence always (Word.Transcription + Word.ScriptText,
// Page.ScriptText). PUA is what sitelen fonts render and
// sitelen corpora search; Latin is for everyone else. UCSUR
// (Under-ConScript Unicode Registry, kreativekorp.com/ucsur)
// assigns sitelen pona U+F1900-U+F19FF. The bundled profile
// covers 148 word glyphs; UCSUR also assigns format controls
// and punctuation the profile does not read (no templates):
// cartouche start/end, long-glyph start/end, stacking and
// scaling joiners, middle dot and colon, plus later word
// glyphs and variants beyond the font's 148. Those
// codepoints are named here so PUA text round-trips through
// the conversion helpers even where OCR cannot produce them
// yet. Cartouches and long pi remain unhandled in reading.

// UCSUR sitelen pona format-control and punctuation
// codepoints (not in the bundled profile).
const (
	SitelenCartoucheStart     = '\U000F1990'
	SitelenCartoucheEnd       = '\U000F1991'
	SitelenCartoucheExtension = '\U000F1992' // deprecated combining
	SitelenLongPiStart        = '\U000F1993' // deprecated
	SitelenLongPiExtension    = '\U000F1994' // deprecated combining
	SitelenStackingJoiner     = '\U000F1995'
	SitelenScalingJoiner      = '\U000F1996'
	SitelenLongGlyphStart     = '\U000F1997'
	SitelenLongGlyphEnd       = '\U000F1998'
	SitelenLongGlyphExtension = '\U000F1999' // deprecated combining
	SitelenReverseLongStart   = '\U000F199A'
	SitelenReverseLongEnd     = '\U000F199B'
	SitelenMiddleDot          = '\U000F199C'
	SitelenColon              = '\U000F199D'
)

//go:embed profiles/tok-qabp-words.tsv
var sitelenPonaWordsTSV string

var sitelenCodepoints, sitelenWords = parseSitelenWords(sitelenPonaWordsTSV)

func parseSitelenWords(tsv string) (map[string]rune, map[rune]string) {
	byWord := map[string]rune{}
	byRune := map[rune]string{}
	for _, line := range strings.Split(strings.TrimSpace(tsv), "\n") {
		word, code, ok := strings.Cut(line, "\t")
		if !ok {
			continue
		}
		n, err := strconv.ParseInt(strings.TrimPrefix(code, "U+"), 16, 32)
		if err != nil {
			continue
		}
		byWord[word] = rune(n)
		byRune[rune(n)] = word
	}
	return byWord, byRune
}

// SitelenPonaCodepoints is the word -> UCSUR codepoint table
// for the 148 glyphs the bundled profile reads, copied so
// callers cannot mutate the original.
func SitelenPonaCodepoints() map[string]rune {
	out := make(map[string]rune, len(sitelenCodepoints))
	for w, r := range sitelenCodepoints {
		out[w] = r
	}
	return out
}

// SitelenPonaWords is the UCSUR codepoint -> word table,
// inverse of SitelenPonaCodepoints.
func SitelenPonaWords() map[rune]string {
	out := make(map[rune]string, len(sitelenWords))
	for r, w := range sitelenWords {
		out[r] = w
	}
	return out
}

// sitelenControls render as their ASCII input equivalents in
// transcription, matching font ligature conventions.
var sitelenControls = map[rune]string{
	SitelenCartoucheStart:     "[",
	SitelenCartoucheEnd:       "]",
	SitelenCartoucheExtension: "=",
	SitelenStackingJoiner:     "-",
	SitelenScalingJoiner:      "+",
	SitelenLongGlyphStart:     "(",
	SitelenLongGlyphEnd:       ")",
	SitelenReverseLongStart:   "{",
	SitelenReverseLongEnd:     "}",
	SitelenMiddleDot:          ".",
	SitelenColon:              ":",
}

// SitelenPonaToLatin converts UCSUR PUA sitelen pona text to
// Latin transcription: word glyphs become words separated by
// single spaces, format controls become their ASCII
// equivalents ([ ] ( ) { } - + . :), existing whitespace and
// line breaks are preserved (collapsed around converted
// words), and unknown runes — including unassigned or
// unprofiled PUA — are preserved as-is, never dropped.
func SitelenPonaToLatin(s string) string {
	var b strings.Builder
	needSpace := false
	for _, r := range s {
		if w, ok := sitelenWords[r]; ok {
			if needSpace {
				b.WriteByte(' ')
			}
			b.WriteString(w)
			needSpace = true
			continue
		}
		if c, ok := sitelenControls[r]; ok {
			b.WriteString(c)
			// Closing/punctuation controls separate words;
			// opening/joiner controls bind to what follows.
			needSpace = c == "]" || c == ")" || c == "}" || c == ":" || c == "."
			continue
		}
		if r == ' ' || r == '\t' {
			if needSpace {
				b.WriteByte(' ')
				needSpace = false
			}
			continue
		}
		if r == '\n' {
			b.WriteByte('\n')
			needSpace = false
			continue
		}
		if needSpace {
			b.WriteByte(' ')
			needSpace = false
		}
		b.WriteRune(r)
	}
	return b.String()
}

// LatinToSitelenPona converts Latin Toki Pona transcription
// to UCSUR PUA text: known words become their glyph
// codepoints, ASCII control equivalents ([ ] ( ) { } - + . :)
// become format controls, whitespace and line breaks are
// preserved, and unknown words are preserved as-is (a proper
// name stays Latin until cartouche spelling is built).
func LatinToSitelenPona(s string) string {
	controls := map[rune]rune{}
	for r, c := range sitelenControls {
		controls[[]rune(c)[0]] = r
	}
	var b strings.Builder
	word := strings.Builder{}
	flush := func() {
		if word.Len() == 0 {
			return
		}
		w := word.String()
		if r, ok := sitelenCodepoints[w]; ok {
			b.WriteRune(r)
		} else {
			b.WriteString(w)
		}
		word.Reset()
	}
	for _, r := range s {
		switch {
		case r >= 'a' && r <= 'z':
			word.WriteRune(r)
		case controls[r] != 0:
			flush()
			b.WriteRune(controls[r])
		default:
			flush()
			b.WriteRune(r)
		}
	}
	flush()
	return b.String()
}
