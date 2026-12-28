package tompouce

import "strings"

// ModelCode resolves a BCP 47 language tag (what InQuire and
// Accolade speak: "pt-BR", "zh-Hans", "he", "eo") to the Tesseract
// traineddata code for that language ("por", "chi_sim", "heb",
// "epo"). The second result is false when no traineddata is known
// for the tag: callers must not silently fall back to English —
// a page read with the wrong model is worse than an honest error.
// Tesseract codes themselves ("eng", "chi_sim") resolve to
// themselves, so border callers used to ocrwasm's codes keep working.
//
// The table covers Accolade's app languages. Tetum ("tet") and
// Toki Pona ("tok") have no Tesseract traineddata that we know of
// and report not-ok.
func ModelCode(tag string) (string, bool) {
	// Tesseract codes pass through as written ("chi_sim" keeps
	// its underscore).
	if raw := strings.ToLower(strings.TrimSpace(tag)); knownModelCodes[raw] {
		return raw, true
	}
	key := strings.ToLower(strings.ReplaceAll(strings.TrimSpace(tag), "_", "-"))
	if code, ok := modelCodes[key]; ok {
		return code, true
	}
	// A bare language subtag of a known tag: "pt" as "pt-BR",
	// "zh" as "zh-Hans". Only where the table has one obvious
	// reading; script variants above win first.
	if i := strings.IndexByte(key, '-'); i > 0 {
		if code, ok := bareLanguage[key[:i]]; ok {
			return code, true
		}
	} else if code, ok := bareLanguage[key]; ok {
		return code, true
	}
	return "", false
}

var modelCodes = map[string]string{
	"en":      "eng",
	"ar":      "ara",
	"de":      "deu",
	"eo":      "epo",
	"es":      "spa",
	"fr":      "fra",
	"he":      "heb",
	"hi":      "hin",
	"id":      "ind",
	"it":      "ita",
	"ja":      "jpn",
	"ko":      "kor",
	"nl":      "nld",
	"pt-br":   "por",
	"pt-pt":   "por",
	"ru":      "rus",
	"zh-hans": "chi_sim",
	"zh-hant": "chi_tra",
	"af":      "afr",
	"fa":      "fas",
	// "tet" and "tok": no traineddata known, deliberately absent.
}

// bareLanguage resolves tags whose region/script was not specified.
var bareLanguage = map[string]string{
	"pt": "por",
	"zh": "chi_sim",
}

var knownModelCodes = func() map[string]bool {
	m := make(map[string]bool, len(modelCodes))
	for _, code := range modelCodes {
		m[code] = true
	}
	return m
}()

// ScriptModelCode resolves a script name ("Latin", "Cyrillic",
// "Arabic", "Devanagari", "Hebrew", "HanS", "HanT", ...) to the
// Tesseract script traineddata for it ("script/Latin", ...).
// Script models are the best-effort fallback when a page's language
// is unknown or has no language model: read the script, surface the
// caveat in Page.Warnings, never error and never silently pretend
// it was English.
//
// The code spellings follow tessdata's script/ naming as best we
// know; they are not verified against a local tessdata checkout
// yet, so treat the table as provisional until a script model is
// actually loaded in a tracing slice.
func ScriptModelCode(script string) (string, bool) {
	code, ok := scriptModelCodes[strings.ToLower(strings.TrimSpace(script))]
	return code, ok
}

var scriptModelCodes = map[string]string{
	"latin":      "script/Latin",
	"cyrillic":   "script/Cyrillic",
	"arabic":     "script/Arabic",
	"devanagari": "script/Devanagari",
	"hebrew":     "script/Hebrew",
	"hans":       "script/HanS",
	"hant":       "script/HanT",
	"greek":      "script/Greek",
	"armenian":   "script/Armenian",
	"georgian":   "script/Georgian",
	"bengali":    "script/Bengali",
	"tamil":      "script/Tamil",
	"thai":       "script/Thai",
	"japanese":   "script/Japanese",
	"korean":     "script/Korean",
}

// ResolveModel picks the model for a language tag and/or detected
// script: the language model when one exists, else the script
// model, else not-ok. This is the best-effort ladder behind
// Language "auto": "tet" with Latin script resolves to
// script/Latin; "tet" with no script known resolves to nothing,
// honestly.
func ResolveModel(tag, script string) (string, bool) {
	if code, ok := ModelCode(tag); ok {
		return code, true
	}
	return ScriptModelCode(script)
}
