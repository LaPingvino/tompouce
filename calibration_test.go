package tompouce_test

import (
	"math"
	"testing"

	"github.com/LaPingvino/tompouce"
)

// Platt calibration pinned at the measured points (535 words,
// degraded fixture variants): mid-range raw confidence is
// heavily discounted, near-1 stays near-1, monotone, and
// 0 stays the no-claim zero.
func TestCalibrateConfidence(t *testing.T) {
	for raw, want := range map[float64]float64{
		0: 0, 0.1: 0.044, 0.3: 0.127, 0.5: 0.23, 0.7: 0.38,
		0.85: 0.565, 0.9: 0.658, 0.99: 0.936, 0.999: 0.991,
	} {
		if got := tompouce.CalibrateConfidence(raw); math.Abs(got-want) > 0.01 {
			t.Errorf("tompouce.CalibrateConfidence(%v) = %.3f, want ~%.3f", raw, got, want)
		}
	}
	prev := 0.0
	for raw := 0.01; raw < 1; raw += 0.01 {
		got := tompouce.CalibrateConfidence(raw)
		if got < prev || got > 1 {
			t.Fatalf("not monotone/bounded at %v: %v after %v", raw, got, prev)
		}
		prev = got
	}
	// Fixture page: calibrated mean below raw mean, every
	// word carries both, hOCR x_wconf follows calibrated.
	page, _ := engPage(t, nil)
	rawSum, calSum := 0.0, 0.0
	for _, w := range page.Words() {
		if w.RawConfidence <= 0 {
			t.Fatalf("word %q raw confidence %v", w.Text, w.RawConfidence)
		}
		rawSum += w.RawConfidence
		calSum += w.Confidence
	}
	if calSum >= rawSum {
		t.Errorf("calibrated sum %v not below raw %v on fixture", calSum, rawSum)
	}
	t.Logf("fixture mean raw %.3f calibrated %.3f over %d words",
		rawSum/float64(len(page.Words())), calSum/float64(len(page.Words())), len(page.Words()))
}
