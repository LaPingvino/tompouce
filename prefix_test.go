package tompouce

import (
	"context"
	"strings"
	"testing"
)

func TestDictionaryPrefixScore(t *testing.T) {
	dict := BuildDictionary([]string{"biscuit", "Anna", "counter"})
	for word, want := range map[string]float64{
		"bis": 0.5, "BIS": 0.5, "ann": 0.5, "Ann": 0.5,
		"xyz": -0.5, "": 0, "30": 0, "bis.": 0, "(bis": 0.5,
	} {
		if got := prefixScore(dict, word); got != want {
			t.Errorf("prefixScore(%q) = %v, want %v", word, got, want)
		}
	}
}

func TestPrefixPruningNamedAndOptOut(t *testing.T) {
	o, img := engOCR(t)
	page, err := o.Read(context.Background(), img, &Options{Region: beamRegion})
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(strings.Join(page.Warnings, " "), "dictionary prefix pruning") {
		t.Errorf("warnings do not name prefix pruning: %v", page.Warnings)
	}
	page, err = o.Read(context.Background(), img, &Options{Region: beamRegion, NoDictionaryPrefixPruning: true})
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(strings.Join(page.Warnings, " "), "prefix pruning") {
		t.Errorf("opt-out still names prefix pruning: %v", page.Warnings)
	}
}
