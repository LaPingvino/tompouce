package tompouce

import (
	"bufio"
	"bytes"
	"compress/flate"
	"encoding/binary"
	"fmt"
	"io"
	"math"
	"sort"
	"strconv"
	"strings"
	"unicode/utf8"

	"github.com/LaPingvino/tompouce/internal/traineddata"
)

// Dictionary is a flexible word list with weights: the piece
// that turns a script model plus a charset restriction into
// most of a language model. A language with no traineddata —
// Tetum, Toki Pona, the whole fallback table — needs a word
// list, not a training run: script/Latin reads the letters,
// Options.Charset narrows them, and a Dictionary biases beam
// decoding towards real words. The same type carries a
// document lexicon (names, glossary, screenplay vocabulary)
// layered over a base dictionary, and a dictionary extracted
// from a model's DAWG (DictionaryFromModel) that can then be
// pruned, extended and re-saved far smaller than the dawg it
// came from.
//
// A Dictionary is immutable: Add, Merge and Prune return new
// dictionaries, so one can be shared across concurrent reads.
// Entries are kept sorted by word; Contains, HasPrefix and
// Completions are binary searches over that order, which is
// what beam pruning needs (is this prefix still a word start?).
//
// One Dictionary can hold many languages in a single shared
// structure: a spelling shared by several languages (cognates,
// loanwords, names — "hotel", "radio") is stored once,
// carrying a weight per language. That merged form is the
// shipped form: one file, many languages, and an unsupported
// language is added by appending a word list (AddLanguage),
// not by training a model. Decoding a mixed-language page uses
// the one structure; per-region language only reweights it
// (BonusIn / WeightedBonus: word weight plus language prior).
type Dictionary struct {
	entries    []dictWord // sorted by word, unique spellings
	total      float64    // sum of all weights, all languages
	langTotals map[string]float64
	langCounts map[string]int
	langMin    map[string]float64
	languages  []string // sorted, "" (unlabelled) excluded
	minWeight  float64  // smallest per-word total weight
}

// dictWord is one spelling with its per-language weights.
// The "" language is the unlabelled bucket of a plain word
// list that never claimed a language.
type dictWord struct {
	word    string
	weights map[string]float64
	total   float64
}

// DictEntry is one word, in one language, with its weight.
// Weight is a frequency-like quantity: bigger means more
// expected. 1 is the neutral weight of an unweighted word
// list. A weight <= 0 in a build or merge input means 1.
// Lang is a BCP 47 tag, "" for an unlabelled word list.
type DictEntry struct {
	Word   string
	Lang   string
	Weight float64
}

// BuildDictionary is an unweighted dictionary from words.
// Duplicates and empty strings are dropped.
func BuildDictionary(words []string) *Dictionary {
	// Fast uniform build, not BuildWeightedDictionary: the
	// auto-dictionary extracts a model's whole system DAWG
	// (eng: 338,080 words) on first read, and the weighted
	// builder's per-word map cost ~2s and 200MB there. Sort,
	// dedupe, and share one weights map across entries —
	// entry weight maps are never mutated after a build
	// (Merge/Add/Prune build new dictionaries; mergeSmall
	// clones the maps it touches), so sharing is safe.
	clean := make([]string, 0, len(words))
	for _, w := range words {
		if w = strings.TrimSpace(w); w != "" {
			clean = append(clean, w)
		}
	}
	sort.Strings(clean)
	d := &Dictionary{
		langTotals: map[string]float64{},
		langCounts: map[string]int{},
		langMin:    map[string]float64{},
	}
	shared := map[string]float64{"": 1}
	for i, w := range clean {
		if i > 0 && w == clean[i-1] {
			continue
		}
		d.entries = append(d.entries, dictWord{word: w, weights: shared, total: 1})
	}
	if n := len(d.entries); n > 0 {
		d.total = float64(n)
		d.minWeight = 1
		d.langTotals[""] = float64(n)
		d.langCounts[""] = n
		d.langMin[""] = 1
	}
	return d
}

// BuildWeightedDictionary is a dictionary from weighted
// entries, possibly several languages merged: a spelling
// shared across languages is stored once with a weight per
// language. Duplicate word+language pairs merge by summing.
func BuildWeightedDictionary(entries []DictEntry) *Dictionary {
	byWord := make(map[string]*dictWord, len(entries))
	d := &Dictionary{
		langTotals: map[string]float64{},
		langCounts: map[string]int{},
		langMin:    map[string]float64{},
	}
	for _, e := range entries {
		w := strings.TrimSpace(e.Word)
		if w == "" {
			continue
		}
		weight := e.Weight
		if weight <= 0 || math.IsNaN(weight) || math.IsInf(weight, 0) {
			weight = 1
		}
		lang := strings.ToLower(strings.TrimSpace(e.Lang))
		dw, ok := byWord[w]
		if !ok {
			dw = &dictWord{word: w, weights: map[string]float64{}}
			byWord[w] = dw
		}
		if _, seen := dw.weights[lang]; !seen {
			d.langCounts[lang]++
		}
		dw.weights[lang] += weight
		dw.total += weight
		d.total += weight
		d.langTotals[lang] += weight
	}
	d.entries = make([]dictWord, 0, len(byWord))
	for _, dw := range byWord {
		d.entries = append(d.entries, *dw)
		if d.minWeight == 0 || dw.total < d.minWeight {
			d.minWeight = dw.total
		}
	}
	sort.Slice(d.entries, func(i, j int) bool { return d.entries[i].word < d.entries[j].word })
	for _, e := range d.entries {
		for lang, w := range e.weights {
			if cur, ok := d.langMin[lang]; !ok || w < cur {
				d.langMin[lang] = w
			}
		}
	}
	for lang := range d.langTotals {
		if lang != "" {
			d.languages = append(d.languages, lang)
		}
	}
	sort.Strings(d.languages)
	return d
}

// Languages is the sorted language tags this dictionary holds
// words for, excluding the unlabelled bucket.
func (d *Dictionary) Languages() []string {
	if d == nil {
		return nil
	}
	out := make([]string, len(d.languages))
	copy(out, d.languages)
	return out
}

// LenIn is the word count for one language ("" = unlabelled).
func (d *Dictionary) LenIn(lang string) int {
	if d == nil {
		return 0
	}
	return d.langCounts[strings.ToLower(strings.TrimSpace(lang))]
}

// Len is the word count. A nil Dictionary has length 0, so
// callers can ask without a nil check.
func (d *Dictionary) Len() int {
	if d == nil {
		return 0
	}
	return len(d.entries)
}

// Words is every distinct spelling, sorted. A spelling shared
// by three languages appears once.
func (d *Dictionary) Words() []string {
	if d == nil {
		return nil
	}
	out := make([]string, len(d.entries))
	for i, e := range d.entries {
		out[i] = e.word
	}
	return out
}

// Entries is every word+language entry, sorted by word then
// language. A shared spelling expands to one entry per
// language it carries.
func (d *Dictionary) Entries() []DictEntry {
	if d == nil {
		return nil
	}
	var out []DictEntry
	for _, e := range d.entries {
		langs := make([]string, 0, len(e.weights))
		for lang := range e.weights {
			langs = append(langs, lang)
		}
		sort.Strings(langs)
		for _, lang := range langs {
			out = append(out, DictEntry{Word: e.word, Lang: lang, Weight: e.weights[lang]})
		}
	}
	return out
}

func (d *Dictionary) find(word string) int {
	return sort.Search(len(d.entries), func(i int) bool { return d.entries[i].word >= word })
}

// Contains reports whether word is in the dictionary, exactly
// as cased. Case folding is the caller's choice: screenplays
// and Tetum care about case differently.
func (d *Dictionary) Contains(word string) bool {
	if d == nil {
		return false
	}
	i := d.find(word)
	return i < len(d.entries) && d.entries[i].word == word
}

// HasPrefix reports whether any word starts with prefix: the
// beam-pruning question. The empty prefix is true for a
// non-empty dictionary.
func (d *Dictionary) HasPrefix(prefix string) bool {
	if d == nil || len(d.entries) == 0 {
		return false
	}
	i := d.find(prefix)
	return i < len(d.entries) && strings.HasPrefix(d.entries[i].word, prefix)
}

// Completions is up to limit words starting with prefix, in
// sorted order. limit <= 0 means all of them.
func (d *Dictionary) Completions(prefix string, limit int) []string {
	if d == nil {
		return nil
	}
	var out []string
	for i := d.find(prefix); i < len(d.entries); i++ {
		if !strings.HasPrefix(d.entries[i].word, prefix) {
			break
		}
		out = append(out, d.entries[i].word)
		if limit > 0 && len(out) >= limit {
			break
		}
	}
	return out
}

// Score is the word's log probability under the dictionary,
// log(weight/total), and whether the word is present at all.
// It is always <= 0; frequent words score near 0.
func (d *Dictionary) Score(word string) (float64, bool) {
	if d == nil || d.total <= 0 {
		return 0, false
	}
	i := d.find(word)
	if i >= len(d.entries) || d.entries[i].word != word {
		return 0, false
	}
	return math.Log(d.entries[i].total / d.total), true
}

// Bonus is the log-space decode bonus for a word: its Score
// relative to a uniform dictionary of the same size, so an
// average word earns 0, a frequent word earns positive, a rare
// word negative, and an absent word earns a fixed penalty
// below the rarest present word. Composition during beam
// decoding: path score = image evidence + dictionary bonus
// (Bonus/BonusIn/WeightedBonus by language) at word
// completion + Bias(prefix, next) per rune. Lexicon words
// merged in carry a boosted weight (see dictionaryFor), so
// they earn a positive bonus without a special case.
func (d *Dictionary) Bonus(word string) float64 {
	if d == nil || len(d.entries) == 0 {
		return 0
	}
	uniform := -math.Log(float64(len(d.entries)))
	if score, ok := d.Score(word); ok {
		return score - uniform
	}
	// Absent: one nat below the rarest present word, so any
	// dictionary word beats a non-word of equal image
	// evidence, but strong image evidence can still win —
	// names and coinages must remain readable.
	return math.Log(d.minWeight/d.total) - uniform - 1
}

// ContainsIn reports whether word is in the dictionary for
// one language ("" = unlabelled bucket).
func (d *Dictionary) ContainsIn(word, lang string) bool {
	if d == nil {
		return false
	}
	i := d.find(word)
	if i >= len(d.entries) || d.entries[i].word != word {
		return false
	}
	_, ok := d.entries[i].weights[strings.ToLower(strings.TrimSpace(lang))]
	return ok
}

// CompletionsTagged is Completions with language tags: one
// entry per word+language, sorted by word then language.
func (d *Dictionary) CompletionsTagged(prefix string, limit int) []DictEntry {
	if d == nil {
		return nil
	}
	var out []DictEntry
	for i := d.find(prefix); i < len(d.entries); i++ {
		e := d.entries[i]
		if !strings.HasPrefix(e.word, prefix) {
			break
		}
		langs := make([]string, 0, len(e.weights))
		for lang := range e.weights {
			langs = append(langs, lang)
		}
		sort.Strings(langs)
		for _, lang := range langs {
			out = append(out, DictEntry{Word: e.word, Lang: lang, Weight: e.weights[lang]})
			if limit > 0 && len(out) >= limit {
				return out
			}
		}
	}
	return out
}

// ScoreIn is the word's log probability within one language,
// log(weight in lang / total weight in lang), and whether the
// word is present in that language.
func (d *Dictionary) ScoreIn(word, lang string) (float64, bool) {
	if d == nil {
		return 0, false
	}
	lang = strings.ToLower(strings.TrimSpace(lang))
	total := d.langTotals[lang]
	if total <= 0 {
		return 0, false
	}
	i := d.find(word)
	if i >= len(d.entries) || d.entries[i].word != word {
		return 0, false
	}
	w, ok := d.entries[i].weights[lang]
	if !ok {
		return 0, false
	}
	return math.Log(w / total), true
}

// BonusIn is Bonus within one language: relative to a uniform
// dictionary of that language's size. A word absent from the
// language — even if present in another — earns the absent
// penalty for that language; WeightedBonus is the soft
// version for mixed pages.
func (d *Dictionary) BonusIn(word, lang string) float64 {
	if d == nil {
		return 0
	}
	lang = strings.ToLower(strings.TrimSpace(lang))
	count := d.langCounts[lang]
	if count == 0 {
		return d.Bonus(word)
	}
	uniform := -math.Log(float64(count))
	if score, ok := d.ScoreIn(word, lang); ok {
		return score - uniform
	}
	return math.Log(d.langMin[lang]/d.langTotals[lang]) - uniform - 1
}

// WeightedBonus is the decode bonus under a language prior:
// log-sum-exp over languages of (log prior + BonusIn), where
// priors maps BCP 47 tags to probabilities (need not sum to
// 1; they are normalised). This is the mixed-language decode
// story: one merged structure, per-region language reweights
// it. A nil/empty prior is the plain Bonus.
func (d *Dictionary) WeightedBonus(word string, priors map[string]float64) float64 {
	if d == nil || len(priors) == 0 {
		return d.Bonus(word)
	}
	sum := 0.0
	for _, p := range priors {
		if p > 0 {
			sum += p
		}
	}
	if sum <= 0 {
		return d.Bonus(word)
	}
	maxTerm := math.Inf(-1)
	terms := make(map[string]float64, len(priors))
	for lang, p := range priors {
		if p <= 0 {
			continue
		}
		term := math.Log(p/sum) + d.BonusIn(word, lang)
		terms[lang] = term
		if term > maxTerm {
			maxTerm = term
		}
	}
	acc := 0.0
	for _, term := range terms {
		acc += math.Exp(term - maxTerm)
	}
	return maxTerm + math.Log(acc)
}

// Add is the dictionary extended with words (weight 1 each,
// summing into existing weights). The receiver is unchanged.
func (d *Dictionary) Add(words ...string) *Dictionary {
	entries := d.Entries()
	for _, w := range words {
		entries = append(entries, DictEntry{Word: w, Weight: 1})
	}
	return BuildWeightedDictionary(entries)
}

// AddLanguage appends a whole language's word list to the
// merged dictionary: spellings already present gain this
// language's weight instead of a second copy. This is how an
// unsupported language joins the shipped dictionary — append
// its word list, no model training.
func (d *Dictionary) AddLanguage(lang string, words []string) *Dictionary {
	entries := d.Entries()
	for _, w := range words {
		entries = append(entries, DictEntry{Word: w, Lang: lang, Weight: 1})
	}
	return BuildWeightedDictionary(entries)
}

// AddWeightedLanguage is AddLanguage with frequencies.
func (d *Dictionary) AddWeightedLanguage(lang string, weighted []DictEntry) *Dictionary {
	entries := d.Entries()
	for _, e := range weighted {
		e.Lang = lang
		entries = append(entries, e)
	}
	return BuildWeightedDictionary(entries)
}

// AsLanguage retags every entry with lang: a plain word list
// (ParseWordList) becomes that language's list, ready to
// Merge into a multi-language dictionary.
func (d *Dictionary) AsLanguage(lang string) *Dictionary {
	entries := d.Entries()
	for i := range entries {
		entries[i].Lang = lang
	}
	return BuildWeightedDictionary(entries)
}

// Merge layers other over d: weights of shared words sum, so a
// document lexicon merged over a base dictionary boosts its
// words and adds its names. Neither input is changed.
func (d *Dictionary) Merge(other *Dictionary) *Dictionary {
	if d == nil {
		return other
	}
	if other == nil {
		return d
	}
	// A document lexicon over the auto-dictionary is a handful
	// of words over 338k: rebuilding through Entries +
	// BuildWeightedDictionary would cost seconds per read.
	// Merge is symmetric (weights sum), so layer the small
	// side into a copy of the large side either way round.
	if len(other.entries) <= 1024 {
		return d.mergeSmall(other)
	}
	if len(d.entries) <= 1024 {
		return other.mergeSmall(d)
	}
	return BuildWeightedDictionary(append(d.Entries(), other.Entries()...))
}

// mergeSmall is Merge with a small other: copy d's entries,
// insert or boost other's words in place, clone only the
// weight maps touched (entries may share one map after
// BuildDictionary), recompute the aggregates. d is unchanged.
func (d *Dictionary) mergeSmall(other *Dictionary) *Dictionary {
	out := &Dictionary{
		entries:    make([]dictWord, len(d.entries), len(d.entries)+len(other.entries)),
		total:      d.total,
		langTotals: make(map[string]float64, len(d.langTotals)),
		langCounts: make(map[string]int, len(d.langCounts)),
		langMin:    map[string]float64{},
	}
	copy(out.entries, d.entries)
	for lang, v := range d.langTotals {
		out.langTotals[lang] = v
	}
	for lang, v := range d.langCounts {
		out.langCounts[lang] = v
	}
	for _, e := range other.entries {
		i := sort.Search(len(out.entries), func(i int) bool { return out.entries[i].word >= e.word })
		if i < len(out.entries) && out.entries[i].word == e.word {
			weights := make(map[string]float64, len(out.entries[i].weights)+len(e.weights))
			for lang, w := range out.entries[i].weights {
				weights[lang] = w
			}
			for lang, w := range e.weights {
				if _, seen := weights[lang]; !seen {
					out.langCounts[lang]++
				}
				weights[lang] += w
				out.langTotals[lang] += w
				out.total += w
			}
			out.entries[i].weights = weights
			out.entries[i].total += e.total
			continue
		}
		weights := make(map[string]float64, len(e.weights))
		for lang, w := range e.weights {
			weights[lang] = w
			out.langCounts[lang]++
			out.langTotals[lang] += w
			out.total += w
		}
		out.entries = append(out.entries, dictWord{})
		copy(out.entries[i+1:], out.entries[i:])
		out.entries[i] = dictWord{word: e.word, weights: weights, total: e.total}
	}
	for _, e := range out.entries {
		if out.minWeight == 0 || e.total < out.minWeight {
			out.minWeight = e.total
		}
		for lang, w := range e.weights {
			if cur, ok := out.langMin[lang]; !ok || w < cur {
				out.langMin[lang] = w
			}
		}
	}
	for lang := range out.langTotals {
		if lang != "" {
			out.languages = append(out.languages, lang)
		}
	}
	sort.Strings(out.languages)
	return out
}

// PruneOptions selects what Prune keeps. Zero values keep
// everything on that axis.
type PruneOptions struct {
	// MaxWords keeps only the heaviest MaxWords spellings by
	// total weight across languages (ties broken by word, so
	// the result is deterministic). Note a DAWG-extracted
	// dictionary has uniform weights — the dawg carries no
	// frequencies — so MaxWords on one is an alphabetical
	// subset, not a frequency cut. Prune those by
	// Charset/MaxLength, or merge real frequencies first.
	MaxWords int
	// MinWeight drops word+language weights lighter than this.
	MinWeight float64
	// Charset, if set, keeps only words written entirely with
	// these runes — the tok 14-letter cut, or ASCII-only.
	Charset string
	// MaxLength drops words longer than this many runes.
	MaxLength int
	// MinLength drops words shorter than this many runes.
	MinLength int
	// Languages, if set, keeps only these languages' weights
	// ("" keeps the unlabelled bucket).
	Languages []string
}

// Prune is the dictionary cut down by opts: smaller to ship,
// narrower to decode with. The receiver is unchanged.
func (d *Dictionary) Prune(opts PruneOptions) *Dictionary {
	if d == nil {
		return nil
	}
	var charset map[rune]bool
	if opts.Charset != "" {
		charset = make(map[rune]bool, len(opts.Charset))
		for _, r := range opts.Charset {
			charset[r] = true
		}
	}
	var langs map[string]bool
	if len(opts.Languages) > 0 {
		langs = make(map[string]bool, len(opts.Languages))
		for _, l := range opts.Languages {
			langs[strings.ToLower(strings.TrimSpace(l))] = true
		}
	}
	kept := make([]dictWord, 0, len(d.entries))
	for _, e := range d.entries {
		n := utf8.RuneCountInString(e.word)
		if opts.MaxLength > 0 && n > opts.MaxLength {
			continue
		}
		if n < opts.MinLength {
			continue
		}
		if charset != nil {
			ok := true
			for _, r := range e.word {
				if !charset[r] {
					ok = false
					break
				}
			}
			if !ok {
				continue
			}
		}
		weights := map[string]float64{}
		total := 0.0
		for lang, w := range e.weights {
			if w < opts.MinWeight {
				continue
			}
			if langs != nil && !langs[lang] {
				continue
			}
			weights[lang] = w
			total += w
		}
		if len(weights) == 0 {
			continue
		}
		kept = append(kept, dictWord{word: e.word, weights: weights, total: total})
	}
	if opts.MaxWords > 0 && len(kept) > opts.MaxWords {
		sort.Slice(kept, func(i, j int) bool {
			if kept[i].total != kept[j].total {
				return kept[i].total > kept[j].total
			}
			return kept[i].word < kept[j].word
		})
		kept = kept[:opts.MaxWords]
	}
	var entries []DictEntry
	for _, e := range kept {
		for lang, w := range e.weights {
			entries = append(entries, DictEntry{Word: e.word, Lang: lang, Weight: w})
		}
	}
	return BuildWeightedDictionary(entries)
}

// Dictionary serialisation: own format, versioned by magic.
// "TPD1" magic, then a flate stream of: uvarint spelling
// count, one mode byte, then front-coded sorted spellings
// (uvarint shared prefix bytes with the previous spelling,
// uvarint suffix length, suffix bytes). Modes:
//
//	0: one unlabelled bucket, uniform weight (uvarint
//	   thousandths once, before the spellings)
//	1: one language (tag follows as uvarint length + bytes,
//	   "" = unlabelled), per-word uvarint weight thousandths
//	2: merged multi-language: language table (uvarint count,
//	   then length+bytes per tag, "" first if present), then
//	   per spelling a uvarint language count and that many
//	   (uvarint language index, uvarint weight thousandths)
//	   pairs — a shared spelling is stored once, carrying
//	   every language's weight.
//
// Front-coding shares prefixes across the merged sorted list
// (cognates and loanwords cluster), and flate does the rest;
// see README for measured sizes against the DAWG form.
const dictionaryMagic = "TPD1"

// Save writes the dictionary in tompouce's compact format,
// choosing the smallest mode that fits its languages/weights.
func (d *Dictionary) Save(w io.Writer) error {
	if _, err := io.WriteString(w, dictionaryMagic); err != nil {
		return err
	}
	fw, err := flate.NewWriter(w, flate.BestCompression)
	if err != nil {
		return err
	}
	var payload bytes.Buffer
	writeUvarint(&payload, uint64(d.Len()))
	langs := []string{}
	if d != nil {
		for lang := range d.langTotals {
			langs = append(langs, lang)
		}
		sort.Strings(langs)
	}
	uniform := d.Len() > 0
	if d != nil {
		for _, e := range d.entries {
			if len(e.weights) != 1 || e.total != d.entries[0].total {
				uniform = false
				break
			}
		}
	}
	mode := byte(2)
	switch {
	case len(langs) <= 1 && uniform:
		mode = 0
	case len(langs) <= 1:
		mode = 1
	}
	if d.Len() == 0 {
		mode = 0
	}
	payload.WriteByte(mode)
	switch mode {
	case 0:
		if d.Len() > 0 {
			lang := langs[0]
			writeUvarint(&payload, uint64(len(lang)))
			payload.WriteString(lang)
			writeUvarint(&payload, uint64(math.Round(d.entries[0].total*1000)))
		}
	case 1:
		lang := ""
		if len(langs) == 1 {
			lang = langs[0]
		}
		writeUvarint(&payload, uint64(len(lang)))
		payload.WriteString(lang)
	case 2:
		writeUvarint(&payload, uint64(len(langs)))
		for _, lang := range langs {
			writeUvarint(&payload, uint64(len(lang)))
			payload.WriteString(lang)
		}
	}
	if d != nil {
		prev := ""
		for _, e := range d.entries {
			shared := 0
			for shared < len(prev) && shared < len(e.word) && prev[shared] == e.word[shared] {
				shared++
			}
			writeUvarint(&payload, uint64(shared))
			writeUvarint(&payload, uint64(len(e.word)-shared))
			payload.WriteString(e.word[shared:])
			if mode == 1 {
				writeUvarint(&payload, uint64(math.Round(e.total*1000)))
			}
			prev = e.word
		}
	}
	if mode == 2 && d != nil {
		// Per language: membership over the sorted spellings,
		// then weights. Encoding per language is whichever is
		// smaller raw: a bitmap (base language covering nearly
		// every spelling — flate crushes the ones) or a sparse
		// delta-index list (a small appended language, where a
		// 42KB bitmap for a dozen words would be the tax).
		for _, lang := range langs {
			var members []int
			uniformLang := true
			var firstWeight float64
			for i, e := range d.entries {
				w, ok := e.weights[lang]
				if !ok {
					continue
				}
				members = append(members, i)
				if firstWeight == 0 {
					firstWeight = w
				} else if w != firstWeight {
					uniformLang = false
				}
			}
			bitmapLen := (len(d.entries) + 7) / 8
			// Sparse cost estimate: ~2 bytes per delta varint.
			sparse := len(members)*2 < bitmapLen
			switch {
			case sparse && uniformLang:
				payload.WriteByte(2)
			case sparse:
				payload.WriteByte(3)
			case uniformLang:
				payload.WriteByte(0)
			default:
				payload.WriteByte(1)
			}
			if sparse {
				writeUvarint(&payload, uint64(len(members)))
				prevIdx := 0
				for _, idx := range members {
					writeUvarint(&payload, uint64(idx-prevIdx))
					prevIdx = idx
				}
			} else {
				bitmap := make([]byte, bitmapLen)
				for _, idx := range members {
					bitmap[idx/8] |= 1 << (idx % 8)
				}
				payload.Write(bitmap)
			}
			if uniformLang {
				writeUvarint(&payload, uint64(math.Round(firstWeight*1000)))
			} else {
				for _, idx := range members {
					writeUvarint(&payload, uint64(math.Round(d.entries[idx].weights[lang]*1000)))
				}
			}
		}
	}
	if _, err := fw.Write(payload.Bytes()); err != nil {
		return err
	}
	return fw.Close()
}

func writeUvarint(buf *bytes.Buffer, v uint64) {
	var tmp [binary.MaxVarintLen64]byte
	n := binary.PutUvarint(tmp[:], v)
	buf.Write(tmp[:n])
}

// LoadDictionary reads a dictionary written by Save, any mode.
func LoadDictionary(r io.Reader) (*Dictionary, error) {
	magic := make([]byte, len(dictionaryMagic))
	if _, err := io.ReadFull(r, magic); err != nil {
		return nil, fmt.Errorf("tompouce: dictionary: %w", err)
	}
	if string(magic) != dictionaryMagic {
		return nil, fmt.Errorf("tompouce: dictionary magic %q, want %q", magic, dictionaryMagic)
	}
	fr := flate.NewReader(r)
	defer fr.Close()
	payload, err := io.ReadAll(io.LimitReader(fr, 1<<30))
	if err != nil {
		return nil, fmt.Errorf("tompouce: dictionary: %w", err)
	}
	rest := payload
	readUvarint := func() (uint64, error) {
		v, n := binary.Uvarint(rest)
		if n <= 0 {
			return 0, fmt.Errorf("tompouce: dictionary truncated or corrupt")
		}
		rest = rest[n:]
		return v, nil
	}
	readString := func() (string, error) {
		n, err := readUvarint()
		if err != nil {
			return "", err
		}
		if n > uint64(len(rest)) {
			return "", fmt.Errorf("tompouce: dictionary truncated or corrupt")
		}
		s := string(rest[:n])
		rest = rest[n:]
		return s, nil
	}
	count, err := readUvarint()
	if err != nil {
		return nil, err
	}
	if count > 1<<24 {
		return nil, fmt.Errorf("tompouce: dictionary word count %d implausible", count)
	}
	if len(rest) < 1 {
		return nil, fmt.Errorf("tompouce: dictionary truncated")
	}
	mode := rest[0]
	rest = rest[1:]
	if mode > 2 {
		return nil, fmt.Errorf("tompouce: dictionary mode %d unknown", mode)
	}
	var langs []string
	uniformWeight := 1.0
	switch mode {
	case 0:
		if count > 0 {
			lang, err := readString()
			if err != nil {
				return nil, err
			}
			langs = []string{lang}
			w, err := readUvarint()
			if err != nil {
				return nil, err
			}
			uniformWeight = float64(w) / 1000
		}
	case 1:
		lang, err := readString()
		if err != nil {
			return nil, err
		}
		langs = []string{lang}
	case 2:
		n, err := readUvarint()
		if err != nil {
			return nil, err
		}
		if n == 0 || n > 4096 {
			return nil, fmt.Errorf("tompouce: dictionary language count %d implausible", n)
		}
		for i := uint64(0); i < n; i++ {
			lang, err := readString()
			if err != nil {
				return nil, err
			}
			langs = append(langs, lang)
		}
	}
	var entries []DictEntry
	var spellings []string
	prev := ""
	for i := uint64(0); i < count; i++ {
		shared, err := readUvarint()
		if err != nil {
			return nil, err
		}
		suffixLen, err := readUvarint()
		if err != nil {
			return nil, err
		}
		if shared > uint64(len(prev)) || suffixLen > uint64(len(rest)) {
			return nil, fmt.Errorf("tompouce: dictionary entry %d corrupt", i)
		}
		word := prev[:shared] + string(rest[:suffixLen])
		rest = rest[suffixLen:]
		switch mode {
		case 0:
			entries = append(entries, DictEntry{Word: word, Lang: langs[0], Weight: uniformWeight})
		case 1:
			w, err := readUvarint()
			if err != nil {
				return nil, err
			}
			entries = append(entries, DictEntry{Word: word, Lang: langs[0], Weight: float64(w) / 1000})
		case 2:
			spellings = append(spellings, word)
		}
		prev = word
	}
	if mode == 2 {
		bitmapLen := int((count + 7) / 8)
		for _, lang := range langs {
			if len(rest) < 1 {
				return nil, fmt.Errorf("tompouce: dictionary language %q truncated", lang)
			}
			enc := rest[0]
			rest = rest[1:]
			if enc > 3 {
				return nil, fmt.Errorf("tompouce: dictionary language %q encoding %d unknown", lang, enc)
			}
			sparse := enc >= 2
			uniformLang := enc%2 == 0
			var members []int
			if sparse {
				n, err := readUvarint()
				if err != nil {
					return nil, err
				}
				if n > count {
					return nil, fmt.Errorf("tompouce: dictionary language %q member count %d corrupt", lang, n)
				}
				idx := 0
				for j := uint64(0); j < n; j++ {
					delta, err := readUvarint()
					if err != nil {
						return nil, err
					}
					idx += int(delta)
					if idx >= len(spellings) {
						return nil, fmt.Errorf("tompouce: dictionary language %q member index %d corrupt", lang, idx)
					}
					members = append(members, idx)
				}
			} else {
				if len(rest) < bitmapLen {
					return nil, fmt.Errorf("tompouce: dictionary language %q bitmap truncated", lang)
				}
				bitmap := rest[:bitmapLen]
				rest = rest[bitmapLen:]
				for i := range spellings {
					if bitmap[i/8]&(1<<(i%8)) != 0 {
						members = append(members, i)
					}
				}
			}
			var uniformW float64
			if uniformLang {
				w, err := readUvarint()
				if err != nil {
					return nil, err
				}
				uniformW = float64(w) / 1000
			}
			for _, idx := range members {
				weight := uniformW
				if !uniformLang {
					w, err := readUvarint()
					if err != nil {
						return nil, err
					}
					weight = float64(w) / 1000
				}
				entries = append(entries, DictEntry{Word: spellings[idx], Lang: lang, Weight: weight})
			}
		}
	}
	if len(rest) != 0 {
		return nil, fmt.Errorf("tompouce: dictionary has %d trailing bytes", len(rest))
	}
	return BuildWeightedDictionary(entries), nil
}

// ParseWordList reads a plain word list: one word per line,
// optional tab- or space-separated frequency after the word,
// blank lines and #-comments skipped. A hunspell .dic file is
// also accepted: a leading count line, and /flag suffixes
// stripped from each entry (affix expansion is not done — a
// hunspell entry "cat/S" yields "cat", not "cats"; document
// that limit where it matters). This is how a Tetum or Toki
// Pona word list becomes language support.
func ParseWordList(r io.Reader) (*Dictionary, error) {
	var entries []DictEntry
	scanner := bufio.NewScanner(r)
	scanner.Buffer(make([]byte, 0, 64*1024), 1024*1024)
	first := true
	for scanner.Scan() {
		line := strings.TrimSpace(scanner.Text())
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		if first {
			first = false
			// Hunspell .dic header: a bare count.
			if _, err := strconv.Atoi(line); err == nil {
				continue
			}
		}
		fields := strings.Fields(line)
		word := fields[0]
		if i := strings.IndexByte(word, '/'); i >= 0 {
			word = word[:i] // hunspell affix flags
		}
		weight := 1.0
		if len(fields) > 1 {
			if f, err := strconv.ParseFloat(fields[1], 64); err == nil && f > 0 {
				weight = f
			}
		}
		entries = append(entries, DictEntry{Word: word, Weight: weight})
	}
	if err := scanner.Err(); err != nil {
		return nil, fmt.Errorf("tompouce: word list: %w", err)
	}
	return BuildWeightedDictionary(entries), nil
}

// ModelDictionary extracts a dictionary from a traineddata
// model's system DAWG — the 3.69MB bulk of eng.traineddata is
// 338,080 words with no frequencies, so the result is
// unweighted. Extract, prune, extend and Save it to ship a
// dictionary a fraction of the dawg's size, or merge a
// document lexicon over it. The punc/number dawgs are patterns
// (NULL wildcard), not word lists, and are not extracted here.
func ModelDictionary(data []byte) (*Dictionary, error) {
	f, err := traineddata.Parse(data)
	if err != nil {
		return nil, fmt.Errorf("tompouce: %w", err)
	}
	typ := traineddata.LSTMSystemDawg
	if !f.Has(typ) {
		typ = traineddata.SystemDawg
	}
	words, err := f.DawgWords(typ)
	if err != nil {
		return nil, fmt.Errorf("tompouce: %w", err)
	}
	return BuildDictionary(words), nil
}

// LanguagePack bundles everything best-effort support for one
// language needs beyond a trained model: the fallback plan
// (script model to rely on), a charset restriction, a
// dictionary, and optionally a reference-sheet profile. It is
// the unsupported-language recipe as one value — script model
// + charset + dictionary is most of a language model, and a
// pack is how a caller ships Tetum or Toki Pona support
// without a traineddata file.
type LanguagePack struct {
	Language   string // BCP 47 tag ("tet", "tok")
	Script     string // script name ("Latin"), "" unknown
	Charset    string // Options.Charset restriction, "" none
	Dictionary *Dictionary
	Profile    *Profile // reference-sheet profile, if taught
	Fallback   Fallback // plan this pack implements, if from the table
}

// PackFor is the language pack skeleton for a tag from the
// fallback table: language, script, charset and plan filled
// in, Dictionary and Profile left for the caller to supply —
// tompouce does not bundle word lists it has no licence or
// provenance for. The exception is sitelen pona (tok-Qabp and
// aliases incl. tok-notLatn), whose bundled profile and
// dictionary are licence-clean and provenanced
// (SitelenPonaPack), and mn-Mong, whose bundled column-slice
// profile is likewise provenanced (MongolianPack). Not-ok
// when the table has no entry.
func PackFor(tag string) (LanguagePack, bool) {
	// tok-notLatn is the union recogniser over all sitelen
	// systems, not just sitelen pona.
	if raw := strings.ToLower(strings.ReplaceAll(strings.TrimSpace(tag), "_", "-")); raw == "tok-notlatn" || raw == "tok-not-latn" {
		if pack, err := SitelenUnionPack(); err == nil {
			return pack, true
		}
	}
	f, ok := LanguageFallback(tag)
	if !ok {
		return LanguagePack{}, false
	}
	if f.Tag == "tok-qabp" {
		if pack, err := SitelenPonaPack(); err == nil {
			return pack, true
		}
	}
	if f.Tag == "mn-mong" {
		if pack, err := MongolianPack(); err == nil {
			return pack, true
		}
	}
	return LanguagePack{
		Language: f.Tag,
		Script:   f.Script,
		Charset:  f.Charset,
		Fallback: f,
	}, true
}

// Options is the read options this pack implies: language,
// charset, dictionary and profile set; the caller layers DPI,
// region and the rest on top.
func (p LanguagePack) Options() *Options {
	return &Options{
		Languages:  []string{p.Language},
		Charset:    p.Charset,
		Dictionary: p.Dictionary,
		Profile:    p.Profile,
	}
}

// dictionaryFor is the effective dictionary for a read with
// no auto-dictionary in play (the baseline/template paths,
// which name a supplied dictionary honestly and claim no
// effect). The model engine uses dictionaryForAuto.
func (o *OCR) dictionaryFor(opts *Options) *Dictionary {
	dict, _ := o.dictionaryForAuto(opts, nil)
	return dict
}

// dictionaryForAuto is the effective dictionary for a model
// read, and whether the auto-dictionary is the base:
// Options.Dictionary over OCR.Dictionary over auto (per-read
// wins, not merge — a caller who sets one means that one; an
// explicitly empty Options.Dictionary means none), with
// Options.Lexicon layered over the base at boosted weight.
// Lexicon alone, with no dictionary, is a small dictionary of
// its own. auto is nil when the caller opted out or the model
// carries no system DAWG; the caller (decodePlan) only
// extracts it when it could actually be used.
func (o *OCR) dictionaryForAuto(opts *Options, auto *Dictionary) (dict *Dictionary, autoUsed bool) {
	base := o.Dictionary
	switch {
	case opts != nil && opts.Dictionary != nil:
		base = opts.Dictionary
	case base != nil:
		// Reader-supplied dictionary wins over auto.
	case auto != nil:
		base, autoUsed = auto, true
	}
	if opts == nil || len(opts.Lexicon) == 0 {
		return base, autoUsed
	}
	// Lexicon boost: ten times the average dictionary weight,
	// so a document word beats a merely-present dictionary
	// word of equal image evidence. With no base dictionary
	// the lexicon is the dictionary, weight 10 each.
	boost := 10.0
	if base.Len() > 0 {
		boost = 10 * base.total / float64(base.Len())
	}
	entries := make([]DictEntry, 0, len(opts.Lexicon))
	for _, w := range opts.Lexicon {
		entries = append(entries, DictEntry{Word: w, Weight: boost})
	}
	return base.Merge(BuildWeightedDictionary(entries)), autoUsed
}

// dictionaryWarning names the effective dictionary in a read's
// warnings, honestly, for the engines that do not decode with
// it (baseline, template matcher): no effect is claimed. The
// model engine decodes with it in beam search and names it as
// an applied hook instead (decodePlan). "" when no dictionary
// or lexicon is in effect.
func (o *OCR) dictionaryWarning(opts *Options) string {
	d := o.dictionaryFor(opts)
	if d.Len() == 0 {
		return ""
	}
	return fmt.Sprintf("dictionary of %d words supplied; this engine does not decode with it yet, no effect claimed", d.Len())
}
