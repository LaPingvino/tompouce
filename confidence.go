package tompouce

import "math"

// Confidence calibration. The raw word confidence (mean char
// peak softmax) is badly overconfident in the middle range:
// measured 2026-12-31 on 535 words from the fixture page and
// degraded variants of it (noise, spots, downscale, faint,
// grey paper; correctness against the oracle transcript plus
// the scene numbers the oracle dropped), words at raw
// 0.5-0.6 were right 20% of the time, raw 0.8-0.9 right 65%,
// raw 0.9+ right 96% at mean raw 0.991. Expected calibration
// error 0.098, Brier 0.092.
//
// CalibrateConfidence is the Platt scaling fitted on those
// points: sigmoid(0.848*logit(raw) - 1.208). After: ECE
// 0.021, Brier 0.070. Raw 0.5 -> 0.23, 0.85 -> 0.57,
// 0.99 -> 0.94, 0.999 -> 0.99: a calibrated 0.9 now means
// roughly 90% of such words are right, which is what a
// consumer threshold wants. The fit is one fixture page's
// variants, not a universal constant — refit when a wider
// corpus lands; the shape (mid-range discount) is the claim.
//
// Model-read words carry the calibrated value in
// Word.Confidence and the raw mean in Word.RawConfidence;
// Char.Confidence stays the raw peak softmax. Template and
// baseline words keep their own confidence meaning and
// RawConfidence 0.
func CalibrateConfidence(raw float64) float64 {
	if raw <= 0 {
		return 0
	}
	if raw >= 1 {
		raw = 1 - 1e-4
	}
	if raw < 1e-4 {
		raw = 1e-4
	}
	logit := math.Log(raw / (1 - raw))
	return 1 / (1 + math.Exp(-(0.848*logit - 1.208)))
}
