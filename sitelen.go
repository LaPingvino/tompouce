package tompouce

import (
	"bytes"
	_ "embed"
	"fmt"
	"sort"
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
// is glossed to its word, so Read returns Latin transcription,
// never PUA runes. Provenance and regeneration:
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
