package tompouce

import "strings"

// Frequency priors for uniform model dictionaries.
//
// A model's system DAWG carries no frequencies: every word
// in it earns the same decode bonus, so a rare dictionary
// word ("hus", "tt" — both real entries) ties with the
// function word the broken glyphs actually came from
// ("his", "it"), and image evidence alone decides. On
// degraded print that systematically loses: closed-class
// words are the most frequent tokens on any page and the
// shortest, so one broken stroke flips them.
//
// The fix is a small authored rank list of closed-class and
// very common words per model code, applied as weights over
// the extracted dictionary. It is deliberately tiny and
// factual (function words are a closed class, not a corpus
// extract): rank r earns weight 1+2/(1+r/50), so the top
// word weighs ~3x a rare word (~2.2 extra nats after the
// absent-relative x2 decode scaling), rank 250 ~1.3x.
// Stronger (5x) flipped a fixture slugline decode and
// raised ratchet CER; 3x leaves the fixture identical.
// Image evidence still wins on clear print; names and rare
// words stay readable. Languages without a list keep the
// uniform dictionary — add lists as data, not code paths.
var frequencyPriors = map[string][]string{
	"eng": strings.Fields(`the of and a an in to is you that it he was for on are as with his they i at be this have from or one had by words but not what all were we when your can said there use each which she do how their if will up other about out many then them these so some her would make like him into time has look two more write go see number no way could people my than first water been call who oil its now find long down day did get come made may part over new sound take only little work know place year live me back give most very after thing our just name good sentence man think say great where help through much before line right too mean old any same tell boy follow came want show also around form three small set put end does another well large must big even such because turn here why ask went men read need land different home us move try kind hand picture again change off play spell air away animal house point page letter mother answer found study still learn should world high every near add food between own below country plant last school father keep tree never start city earth eye light thought head under story saw left few while along might close something seem next hard open example begin life always those both paper together got group often run don't am is are was were been being have has had having do does did doing would should could ought i'm you're he's she's it's we're they're i've you've we've they've i'd you'd he'd she'd we'd they'd i'll you'll he'll she'll we'll they'll isn't aren't wasn't weren't hasn't haven't hadn't doesn't don't didn't won't wouldn't shan't shouldn't can't cannot couldn't mustn't let's that's who's what's here's there's when's where's why's how's all any both each few more most other some such no nor not only own same so than too very can will just don should now`),
}

// applyFrequencyPriors returns dict with rank weights for
// the model code's common words layered over it, or dict
// unchanged when no list exists for the code. Only words
// already in the dictionary are weighted — the prior never
// invents vocabulary. The input dictionary is not mutated.
func applyFrequencyPriors(dict *Dictionary, code string) *Dictionary {
	words, ok := frequencyPriors[code]
	if !ok || dict == nil || dict.Len() == 0 {
		return dict
	}
	out := &Dictionary{
		entries:    make([]dictWord, len(dict.entries)),
		total:      dict.total,
		langTotals: map[string]float64{},
		langCounts: map[string]int{},
		langMin:    map[string]float64{},
		languages:  dict.languages,
		minWeight:  dict.minWeight,
	}
	copy(out.entries, dict.entries)
	for k, v := range dict.langTotals {
		out.langTotals[k] = v
	}
	for k, v := range dict.langCounts {
		out.langCounts[k] = v
	}
	for k, v := range dict.langMin {
		out.langMin[k] = v
	}
	seen := map[string]bool{}
	for rank, w := range words {
		if seen[w] {
			continue
		}
		seen[w] = true
		i := out.find(w)
		if i >= len(out.entries) || out.entries[i].word != w {
			continue
		}
		weight := 1 + 2/(1+float64(rank)/50)
		e := out.entries[i]
		delta := weight - e.total
		if delta <= 0 {
			continue
		}
		weights := make(map[string]float64, len(e.weights))
		for k, v := range e.weights {
			weights[k] = v
		}
		weights[""] += delta
		e.weights = weights
		e.total = weight
		out.entries[i] = e
		out.total += delta
		out.langTotals[""] += delta
	}
	return out
}
