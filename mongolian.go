package tompouce

import (
	"bytes"
	_ "embed"
)

// Traditional Mongolian (mn-Mong): vertical script, columns
// left-to-right, letters joined along a stem and changing
// shape by position (initial/medial/final/isolate) and
// context. Tesseract has no Mongolian model and no Mongolian
// script model, so this is the reference-sheet route made
// real: a bundled column-slice profile (columnslice.go)
// whose templates were sliced from shaped renderings in
// Noto Sans Mongolian (SIL Open Font License 1.1, checked at
// source: github.com/notofonts/mongolian). The font is not
// redistributed; templates only, credited in NOTICE.
// Regenerate with profiles/generate_mongolian.py.
//
// Coverage: basic Hudum letters U+1820–U+1838 in positional
// and contextual variants (174 templates, ligatures like
// ba+vowel included). Not covered: galig/foreign letters
// (U+1839–U+1842), FVS/MVS variant selectors, suffixes after
// narrow space, Todo/Sibe/Manchu, handwriting. Same-font
// print is the proven case; other fonts are best effort.
//
// Encoding honesty: Mongolian Unicode is logical order, and
// some letters share one glyph per position (o/u, ö/ü,
// medial a/e, final a/e/n, q/γ, final ya/i), so exact
// codepoint recovery is impossible from glyphs alone.
// Vowel harmony and context resolve what they mechanically
// can (resolveMongolian); the rest reads as the canonical
// letter with the alternative on the char, named in
// Page.Warnings. A dictionary would settle more; none is
// bundled (no licence-clean word list chosen yet).

//go:embed profiles/mn-mong.json
var mongolianProfileJSON []byte

// MongolianProfile is the bundled mn-Mong column-slice
// profile, freshly loaded on each call.
func MongolianProfile() (*Profile, error) {
	return LoadProfile(bytes.NewReader(mongolianProfileJSON))
}

// MongolianPack is the bundled language pack for mn-Mong:
// column-slice profile plus charset, ready for Read via
// pack.Options(). PackFor returns it for mn-Mong. Bare "mn"
// is not routed here: it usually means Cyrillic.
func MongolianPack() (LanguagePack, error) {
	profile, err := MongolianProfile()
	if err != nil {
		return LanguagePack{}, err
	}
	f, _ := LanguageFallback("mn-Mong")
	return LanguagePack{
		Language: "mn-Mong",
		Script:   "Mongolian",
		Charset:  string(profile.Charset),
		Profile:  profile,
		Fallback: f,
	}, nil
}

// mongolianPackFor routes an explicit mn-Mong read (no
// profile supplied) to the bundled pack.
func (o *OCR) mongolianPackFor(opts *Options) (LanguagePack, bool) {
	if opts == nil {
		return LanguagePack{}, false
	}
	for _, lang := range opts.Languages {
		if canonicalTag(lang) == "mn-mong" {
			pack, err := MongolianPack()
			if err == nil {
				return pack, true
			}
		}
	}
	return LanguagePack{}, false
}
