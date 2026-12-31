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
	// reading; script variants above win first, and a script
	// subtag the table does not know ("zh-Latn" pinyin) must not
	// bare-resolve to the usual script's model.
	if i := strings.IndexByte(key, '-'); i > 0 {
		if isScriptSubtag(key[i+1:]) {
			return "", false
		}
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
	// Beyond Accolade's languages, codes verified against the
	// tessdata_fast language list (tesseract(1)).
	"am": "amh", "as": "asm", "az": "aze", "az-cyrl": "aze_cyrl",
	"be": "bel", "bn": "ben", "bo": "bod", "bs": "bos", "ca": "cat",
	"ceb": "ceb", "cs": "ces", "cy": "cym", "da": "dan",
	"fil": "fil", "is": "isl", "km": "khm", "ky": "kir",
	"la": "lat", "lb": "ltz", "lo": "lao", "lt": "lit", "lv": "lav",
	"mi": "mri", "mk": "mkd", "ml": "mal", "mn": "mon", "mr": "mar",
	"ms": "msa", "mt": "mlt", "my": "mya", "ne": "nep", "oc": "oci",
	"or": "ori", "pa": "pan", "pl": "pol", "ps": "pus", "qu": "que",
	"ro": "ron", "sa": "san", "sd": "snd", "si": "sin", "sk": "slk",
	"sl": "slv", "sq": "sqi", "sr": "srp", "sr-latn": "srp_latn",
	"su": "sun", "te": "tel", "ti": "tir", "tr": "tur", "uz-cyrl": "uzb_cyrl",
	// Rest of the tessdata_fast language list (verified against
	// tesseract(1) language codes): a language tompouce knows a
	// model exists for must resolve even when no Accolade
	// language needed it — sv->swe was the measured gap
	// (installed swe.traineddata, ForLanguage("sv") not-found).
	"bg": "bul", "br": "bre", "chr": "chr", "dv": "div", "dz": "dzo",
	"el": "ell", "enm": "enm", "et": "est", "eu": "eus", "fi": "fin",
	"fo": "fao", "fy": "fry", "ga": "gle", "gd": "gla", "gl": "glg",
	"grc": "grc", "gu": "guj", "ht": "hat", "hr": "hrv", "hu": "hun",
	"hy": "hye", "iu": "iku", "jv": "jav", "ka": "kat", "kk": "kaz",
	"kn": "kan", "ku": "kmr", "nb": "nor", "nn": "nor", "no": "nor",
	"nob": "nor", "nno": "nor", "sv": "swe", "sw": "swa", "syr": "syr",
	"ta": "tam", "tg": "tgk", "th": "tha", "tt": "tat", "ug": "uig",
	"uk": "ukr", "ur": "urd", "uz": "uzb", "vi": "vie", "yi": "yid",
	"yo": "yor",
	// Legacy BCP 47 primary subtags still seen in the wild.
	"iw": "heb", "in": "ind", "ji": "yid",
	// "tet" and "tok": no traineddata known, deliberately absent;
	// see the fallback table below.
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

// LanguageForModelCode is ModelCode reversed: the BCP 47 tag
// a traineddata code serves ("swe" -> "sv", "por" -> "pt",
// "chi_sim" -> "zh-Hans"). Discovery uses it to match an
// installed model to a requested tag whose own table entry is
// missing or spelled differently; callers listing installed
// models use it to name them in BCP 47. Script models and
// unknown/custom codes report not-ok: their language is not
// known from the code alone.
func LanguageForModelCode(code string) (string, bool) {
	tag, ok := modelCodeLanguages[strings.ToLower(strings.TrimSpace(code))]
	return tag, ok
}

// modelCodeLanguages inverts modelCodes, preferring the
// shortest (bare-language) tag per code, then bareLanguage.
var modelCodeLanguages = func() map[string]string {
	m := map[string]string{}
	for tag, code := range modelCodes {
		if cur, ok := m[code]; !ok || len(tag) < len(cur) ||
			(len(tag) == len(cur) && tag < cur) {
			m[code] = tag
		}
	}
	for tag, code := range bareLanguage {
		m[code] = tag
	}
	// Canonical spellings where the shortest tag is a legacy or
	// region form: por serves pt, chi_sim zh-Hans (not bare zh,
	// which would claim the traditional-script reader too).
	m["por"] = "pt"
	m["chi_sim"] = "zh-Hans"
	m["chi_tra"] = "zh-Hant"
	m["nor"] = "no"
	m["heb"] = "he"
	m["ind"] = "id"
	m["yid"] = "yi"
	return m
}()

// ScriptModelCode resolves a script name ("Latin", "Cyrillic",
// "Arabic", "Devanagari", "Hebrew", "HanS", "HanT", ...) to the
// Tesseract script traineddata for it ("script/Latin", ...).
// Script models are the best-effort fallback when a page's
// language is unknown or has no language model: read the script,
// surface the caveat in Page.Warnings, never error and never
// silently pretend it was English.
//
// The table is tessdata_fast's full script list (tesseract(1),
// verified 2026-12-28), plus common aliases: Korean is Hangul,
// Odia is Oriya, Ge'ez is Ethiopic. Note there is no Mongolian
// (traditional), Coptic or Gothic script model.
func ScriptModelCode(script string) (string, bool) {
	key := strings.ToLower(strings.TrimSpace(script))
	key = strings.ReplaceAll(key, " ", "_")
	code, ok := scriptModelCodes[key]
	return code, ok
}

var scriptModelCodes = map[string]string{
	"arabic":              "script/Arabic",
	"armenian":            "script/Armenian",
	"bengali":             "script/Bengali",
	"canadian_aboriginal": "script/Canadian_Aboriginal",
	"cherokee":            "script/Cherokee",
	"cyrillic":            "script/Cyrillic",
	"devanagari":          "script/Devanagari",
	"ethiopic":            "script/Ethiopic",
	"fraktur":             "script/Fraktur",
	"georgian":            "script/Georgian",
	"greek":               "script/Greek",
	"gujarati":            "script/Gujarati",
	"gurmukhi":            "script/Gurmukhi",
	"hans":                "script/HanS",
	"hans_vert":           "script/HanS_vert",
	"hant":                "script/HanT",
	"hant_vert":           "script/HanT_vert",
	"hangul":              "script/Hangul",
	"hangul_vert":         "script/Hangul_vert",
	"hebrew":              "script/Hebrew",
	"japanese":            "script/Japanese",
	"japanese_vert":       "script/Japanese_vert",
	"kannada":             "script/Kannada",
	"khmer":               "script/Khmer",
	"lao":                 "script/Lao",
	"latin":               "script/Latin",
	"malayalam":           "script/Malayalam",
	"myanmar":             "script/Myanmar",
	"oriya":               "script/Oriya",
	"sinhala":             "script/Sinhala",
	"syriac":              "script/Syriac",
	"tamil":               "script/Tamil",
	"telugu":              "script/Telugu",
	"thaana":              "script/Thaana",
	"thai":                "script/Thai",
	"tibetan":             "script/Tibetan",
	"vietnamese":          "script/Vietnamese",
	// Aliases.
	"korean": "script/Hangul",
	"odia":   "script/Oriya",
	"geez":   "script/Ethiopic",
	"ge'ez":  "script/Ethiopic",
}

// Fallback is the best-effort plan for a language with no
// traineddata of its own: the script it is written in, the models
// to try in order (closest language and/or script model), an
// optional charset restriction that does more than any model
// choice, and why. Reading with a fallback is always surfaced in
// Page.Warnings; it is never presented as reading the language
// itself.
type Fallback struct {
	Tag     string   // BCP 47 tag, lower-case ("tet", "hi-latn")
	Script  string   // its usual script ("Latin")
	Models  []string // traineddata codes, best first; empty: no reader known
	Charset string   // suggested Options.Charset, "" none
	Note    string   // why these, in one line
}

// tagAliases maps alias tags to their canonical fallback-table
// tag. Sitelen Pona has no ISO 15924 script code, so it collects
// spellings: tok-Qabp is canonical here (Qaaa-Qabx private use,
// CLDR-excluded/safe subrange, p for pona); tok-Qaap is the
// prettier private-use form (CLDR-reserved), tok-Qpon a readable
// coinage and tok-Spon the would-be assigned form — both
// script-subtag-shaped but unregistered; tok-x-sitelen-pona and
// tok-x-qpon are valid BCP 47 private use, the form seen in the
// wild; tok-notLatn is Joop's joke as a real heuristic — Toki
// Pona not in Latin letters is sitelen pona until proven
// otherwise (variant-shaped, unregistered, not strict BCP 47).
// It is ambiguous between the sitelen systems, so it is the
// union recogniser over all three (SitelenUnionPack); the
// split tok-Qabp/Qabs/Qabn is a suggestion, explicit tags
// restrict to one system.
var tagAliases = map[string]string{
	"tok-qaap":           "tok-qabp",
	"tok-qpon":           "tok-qabp",
	"tok-spon":           "tok-qabp",
	"tok-x-sitelen-pona": "tok-qabp",
	"tok-x-qpon":         "tok-qabp",
	"tok-x-spon":         "tok-qabp",
	"tok-notlatn":        "tok-qabp",
	"tok-not-latn":       "tok-qabp",
}

// canonicalTag normalises a tag for table lookup: lower-case,
// underscores to hyphens, aliases to their canonical tag.
func canonicalTag(tag string) string {
	key := strings.ToLower(strings.ReplaceAll(strings.TrimSpace(tag), "_", "-"))
	if canon, ok := tagAliases[key]; ok {
		return canon
	}
	return key
}

// LanguageFallback is the fallback plan for a tag with no model
// of its own (ModelCode not-ok), if the table knows one. Alias
// tags (tok-notLatn, tok-Qaap, ...) return the canonical plan.
func LanguageFallback(tag string) (Fallback, bool) {
	f, ok := fallbacks[canonicalTag(tag)]
	return f, ok
}

// Fallbacks is the whole fallback table, in table order, for
// callers that show what best-effort reading will do before it
// does it.
func Fallbacks() []Fallback {
	out := make([]Fallback, 0, len(fallbackOrder))
	for _, tag := range fallbackOrder {
		out = append(out, fallbacks[tag])
	}
	return out
}

var fallbackOrder []string

var fallbacks = func() map[string]Fallback {
	table := []Fallback{
		// Accolade's two unsupported languages first.
		{"tet", "Latin", []string{"script/Latin", "ind", "por"}, "",
			"Tetum: Latin orthography, Malay and Portuguese loanwords; script model first so no dictionary pulls it to Indonesian — add a Tetum Dictionary (ParseWordList) for real support"},
		{"tok", "Latin", []string{"script/Latin", "ind"}, "aeijklmnopstuw",
			"Toki Pona: 14 letters, no capitals or diacritics; charset restriction plus a Dictionary of its ~140 words is most of a language model"},
		// Constructed and creole languages.
		{"io", "Latin", []string{"epo", "script/Latin"}, "",
			"Ido: Esperanto's sibling, same letters, diacritic-free spelling"},
		{"ia", "Latin", []string{"spa", "ita", "script/Latin"}, "",
			"Interlingua: Romance vocabulary and orthography"},
		{"ie", "Latin", []string{"script/Latin", "deu"}, "",
			"Interlingue (Occidental): Latin letters, some diacritics"},
		{"vo", "Latin", []string{"script/Latin", "deu"}, "",
			"Volapük: ä ö ü among Latin letters"},
		{"tlh", "Latin", []string{"script/Latin"}, "",
			"Klingon: Latin letters, apostrophes, meaningful capitals"},
		{"tpi", "Latin", []string{"eng", "script/Latin"}, "",
			"Tok Pisin: English-based creole, phonetic spelling"},
		{"pcm", "Latin", []string{"eng", "script/Latin"}, "",
			"Nigerian Pidgin: English-based, Latin letters"},
		// Haitian Creole (ht/hat) and Inuktitut (iu/iku) had
		// fallback entries here until 0.17.0 completed the
		// tessdata_fast table: both have own models, and a
		// fallback entry must not shadow a real model.
		{"pap", "Latin", []string{"spa", "nld", "script/Latin"}, "",
			"Papiamento: Spanish/Portuguese/Dutch layers, Latin letters"},
		{"ch", "Latin", []string{"spa", "script/Latin"}, "",
			"Chamorro: Spanish loans, Latin letters with å"},
		{"haw", "Latin", []string{"script/Latin"}, "aehiklmnopuwāēīōūʻ",
			"Hawaiian: tiny alphabet plus kahakō and ʻokina"},
		{"sm", "Latin", []string{"script/Latin"}, "",
			"Samoan: Latin letters, macrons"},
		{"to", "Latin", []string{"script/Latin"}, "",
			"Tongan: Latin letters, macrons, fakauʻa"},
		// Latin-script variants of languages whose model is
		// another script: romanisation is its own reading task.
		{"hi-latn", "Latin", []string{"script/Latin", "eng"}, "",
			"Hindi in Latin letters (Hinglish), not Devanagari"},
		{"ur-latn", "Latin", []string{"script/Latin", "eng"}, "",
			"Urdu in Latin letters (Roman Urdu)"},
		{"fa-latn", "Latin", []string{"script/Latin", "eng"}, "",
			"Persian in Latin letters (Finglish)"},
		{"ar-latn", "Latin", []string{"script/Latin", "eng"}, "",
			"Arabic in Latin letters (Arabizi, digits for letters)"},
		{"ru-latn", "Latin", []string{"script/Latin", "eng"}, "",
			"Russian transliterated to Latin letters"},
		{"el-latn", "Latin", []string{"script/Latin", "eng"}, "",
			"Greek transliterated (Greeklish)"},
		{"zh-latn", "Latin", []string{"script/Vietnamese", "script/Latin"}, "",
			"Pinyin: tone marks are the hard part; the Vietnamese script model knows stacked diacritics"},
		{"ja-latn", "Latin", []string{"script/Latin", "eng"}, "",
			"Rōmaji: Latin letters, macrons for long vowels"},
		{"ko-latn", "Latin", []string{"script/Latin", "eng"}, "",
			"Korean romanised to Latin letters"},
		{"kk-latn", "Latin", []string{"script/Latin", "tur"}, "",
			"Kazakh in its Latin orthography, not the Cyrillic model"},
		// Other scripts with no language model.
		{"arc", "Syriac", []string{"script/Syriac"}, "",
			"Aramaic in Syriac script"},
		{"lad", "Hebrew", []string{"heb", "script/Hebrew"}, "",
			"Ladino: Hebrew letters (Latin Ladino reads as spa)"},
		{"cop", "Greek", []string{"script/Greek"}, "",
			"Coptic: no script model; Greek is the closest letterforms, several letters will miss — or provide a reference sheet (Learn)"},
		{"mn-mong", "Mongolian", []string{}, "",
			"Traditional Mongolian: no Tesseract or script model exists; bundled column-slice reference profile reads vertical text best-effort (MongolianPack), or provide your own reference sheet (Learn)"},
		{"tok-qabp", "Sitelen_Pona", []string{}, "",
			"Sitelen Pona logographs: no ISO 15924 code exists; Qabp is our provisional private-use code (in Qaaa-Qabx and CLDR-excluded/safe Qaaq-Qabx, p for pona; Qaap/Qpon/Spon accepted as aliases) — bundled reference profile plus the Toki Pona dictionary (SitelenPonaPack), one glyph per word"},
		{"tok-qabs", "Sitelen_Sitelen", []string{}, "",
			"Sitelen Sitelen (Jonathan Gabel's logographic Toki Pona system): no ISO 15924 code exists; Qabs is our provisional private-use code (CLDR-excluded/safe Qaaq-Qabx, s for sitelen) — no bundled profile yet, provide a reference sheet (Learn) plus the Toki Pona dictionary; joins the tok-notLatn union recogniser when a profile exists"},
		{"tok-qabn", "Sitelen_Nimi", []string{}, "",
			"Sitelen Nimi (sitelen pona pi jan Mimoku, Joop's own system): no ISO 15924 code exists; Qabn is our provisional private-use code (CLDR-excluded/safe Qaaq-Qabx, n for nimi) — no bundled profile yet, the author can provide a reference sheet (Learn) plus the Toki Pona dictionary; joins the tok-notLatn union recogniser when a profile exists"},
	}
	m := make(map[string]Fallback, len(table))
	for _, f := range table {
		m[f.Tag] = f
		fallbackOrder = append(fallbackOrder, f.Tag)
	}
	return m
}()

// ResolveModel picks the model for a language tag and/or detected
// script, best-effort ladder: the language's own model, else its
// fallback table entry's first model, else the detected script's
// model, else not-ok. "tet" resolves to script/Latin with or
// without detection; an unknown tag with Latin detected resolves
// to script/Latin; an unknown tag with nothing detected resolves
// to nothing, honestly. A fallback with no models (mn-Mong)
// reports not-ok: best effort does not invent a reader.
func ResolveModel(tag, script string) (string, bool) {
	if code, ok := ModelCode(tag); ok {
		return code, true
	}
	if f, ok := LanguageFallback(tag); ok && len(f.Models) > 0 {
		return f.Models[0], true
	}
	if f, ok := HeuristicFallback(tag); ok && len(f.Models) > 0 {
		return f.Models[0], true
	}
	return ScriptModelCode(script)
}

// isScriptSubtag reports whether s starts with a BCP 47 script
// subtag: four letters ("latn", "cyrl", "hans").
func isScriptSubtag(s string) bool {
	if i := strings.IndexByte(s, '-'); i >= 0 {
		s = s[:i]
	}
	if len(s) != 4 {
		return false
	}
	for _, r := range s {
		if r < 'a' || r > 'z' {
			return false
		}
	}
	return true
}

// scriptNames maps BCP 47 / ISO 15924 script subtags to the
// script names ScriptModelCode knows. Mongolian and Coptic map
// to names with no script model, so heuristics can say so.
var scriptNames = map[string]string{
	"latn": "Latin", "cyrl": "Cyrillic", "arab": "Arabic",
	"deva": "Devanagari", "hebr": "Hebrew", "hans": "HanS",
	"hant": "HanT", "grek": "Greek", "armn": "Armenian",
	"geor": "Georgian", "beng": "Bengali", "taml": "Tamil",
	"thai": "Thai", "jpan": "Japanese", "kore": "Hangul",
	"hang": "Hangul", "ethi": "Ethiopic", "cher": "Cherokee",
	"cans": "Canadian_Aboriginal", "syrc": "Syriac",
	"mong": "Mongolian", "copt": "Coptic", "gujr": "Gujarati",
	"guru": "Gurmukhi", "knda": "Kannada", "khmr": "Khmer",
	"laoo": "Lao", "mlym": "Malayalam", "mymr": "Myanmar",
	"orya": "Oriya", "sinh": "Sinhala", "telu": "Telugu",
	"thaa": "Thaana", "tibt": "Tibetan",
	// Provisional private codes, no ISO 15924 assignment, for
	// Sitelen Pona: Qabp canonical here (Joop's pick, in the
	// Qaaa-Qabx private-use range and CLDR-excluded/safe
	// Qaaq-Qabx, p for pona), Qaap prettier but CLDR-reserved,
	// Qpon Joop's
	// readable coinage, Spon the would-be assigned form;
	// x-sitelen-pona is the form seen in the wild.
	"qaap": "Sitelen_Pona", "qabp": "Sitelen_Pona",
	"qpon": "Sitelen_Pona", "spon": "Sitelen_Pona",
	// The sitelen family: Qabp sitelen pona, Qabs sitelen
	// sitelen, Qabn sitelen nimi (jan Mimoku's system).
	"qabs": "Sitelen_Sitelen", "qabn": "Sitelen_Nimi",
}

// scriptNeighbours are close language models to try after a
// script model, by script: the languages a dictionary bias is
// least likely to hurt, or most likely to help.
var scriptNeighbours = map[string][]string{
	"Latin":      {"eng"},
	"Cyrillic":   {"rus"},
	"Arabic":     {"ara", "fas", "urd"},
	"Devanagari": {"hin", "mar", "nep"},
	"Hebrew":     {"heb"},
	"Greek":      {"script/Greek"},
	"Ethiopic":   {"amh"},
}

// HeuristicFallback derives a fallback plan from the tag itself
// when the table has no entry: a script subtag ("xx-Cyrl",
// "yy-Latn") names the script to rely on, so the plan is that
// script's model plus close language neighbours. A tag with no
// script subtag and no table entry gives heuristics nothing to
// work with and reports not-ok — detection (Detect) is the
// other route. Mongolian/Coptic script subtags report a plan
// with no models: known script, no reader.
func HeuristicFallback(tag string) (Fallback, bool) {
	key := strings.ToLower(strings.ReplaceAll(strings.TrimSpace(tag), "_", "-"))
	if canon, ok := tagAliases[key]; ok {
		// Alias tags (tok-notLatn above all) are heuristics
		// themselves; their plan is the canonical table entry.
		if f, ok := fallbacks[canon]; ok {
			return f, true
		}
	}
	parts := strings.Split(key, "-")
	for _, p := range parts[1:] {
		script, ok := scriptNames[p]
		if !ok {
			continue
		}
		f := Fallback{Tag: key, Script: script,
			Note: "heuristic: script subtag " + p + " names the script to rely on"}
		if code, ok := ScriptModelCode(script); ok {
			f.Models = append(f.Models, code)
			for _, n := range scriptNeighbours[script] {
				if n != code {
					f.Models = append(f.Models, n)
				}
			}
		} else {
			f.Note = "heuristic: " + script + " script has no script model; provide a reference sheet (Learn) for best-effort template matching"
		}
		return f, true
	}
	return Fallback{}, false
}

// FallbackFor is this reader's fallback plan for a tag, in
// precedence order: manually configured on the reader
// (OCR.Fallbacks), the built-in table, then heuristics from the
// tag. Manual configuration is how a caller who knows better —
// a house orthography, a local language, a model they trained —
// overrides every guess here.
func (o *OCR) FallbackFor(tag string) (Fallback, bool) {
	return o.fallbackFor(tag, nil)
}

// fallbackFor is FallbackFor with a read's manual configuration
// (Options.Fallbacks) ahead of the reader's.
func (o *OCR) fallbackFor(tag string, opts *Options) (Fallback, bool) {
	key := strings.ToLower(strings.ReplaceAll(strings.TrimSpace(tag), "_", "-"))
	for _, manual := range []map[string]Fallback{opts.fallbacks(), o.manualFallbacks()} {
		if f, ok := manual[key]; ok {
			if f.Tag == "" {
				f.Tag = key
			}
			return f, true
		}
	}
	if f, ok := LanguageFallback(tag); ok {
		return f, true
	}
	return HeuristicFallback(tag)
}

func (o *OCR) manualFallbacks() map[string]Fallback {
	if o == nil {
		return nil
	}
	return o.Fallbacks
}

func (opts *Options) fallbacks() map[string]Fallback {
	if opts == nil {
		return nil
	}
	return opts.Fallbacks
}

// ResolveModelFor is ResolveModel with this reader's manual
// fallback configuration in the ladder: own model, manual or
// table or heuristic fallback, detected script.
func (o *OCR) ResolveModelFor(tag, script string) (string, bool) {
	if code, ok := ModelCode(tag); ok {
		return code, true
	}
	if f, ok := o.FallbackFor(tag); ok && len(f.Models) > 0 {
		return f.Models[0], true
	}
	return ScriptModelCode(script)
}
