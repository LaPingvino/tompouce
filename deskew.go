package tompouce

// Deskew: projection-variance skew estimation with shear
// correction, global first and local where the page disagrees
// with itself.
//
// Real scans are rarely level: half a degree over a wide line
// drifts a full line gap, bands fuse, and layout reads garble
// (measured 2026-12-29: synthetic skew 1° F1 0.820 greedy /
// 0.925 auto-dictionary, 2° 0.375 / 0.451). Complicated
// sources — bound books, mixed regions — are not even
// uniformly skewed: the angle varies down the page. So the
// estimator measures a global angle and one angle per
// horizontal strip; when the strips disagree with the global
// angle by enough, correction is a smooth warp (strip angle
// interpolated by y) instead of one shear, and the evidence
// says which happened: Page.Skew is the global angle,
// Line.Skew the local angle at that line, Warnings name the
// correction and its range.
//
// Estimation is classic projection profile variance: shear
// the ink points by a candidate angle, histogram them into
// rows, score sum of squared row counts — level text piles
// ink into line rows and empties the gaps, maximising the
// score. Coarse-to-fine search over ±6 degrees. Correction
// shears the greyscale image (bilinear, white outside);
// layout and recognition run on the sheared image and every
// box maps back to original page coordinates, so consumers
// see evidence where the ink actually is.
//
// Boundaries, stated: correction applies to the model-engine
// page and single-line reads and to Layout; the template
// matcher (reference sheets, sitelen, Mongolian) and the
// nonsense baseline do not deskew. Angles beyond ±6 degrees
// are orientation, not skew, and are not corrected here.
// Curvature across x within one line (book spine) is only
// approximated by the strip warp; per-band residual shear is
// future work if measurement asks for it.

import (
	"fmt"
	"image"
	"image/color"
	"math"
	"sort"
)

// deskewPlan is one read area's skew measurement and, when
// applied, the warp that corrects it.
type deskewPlan struct {
	known   bool    // an estimate was made (enough ink)
	deg     float64 // global skew, degrees clockwise positive
	applied bool    // correction shear/warp in effect
	local   bool    // strip warp, not one global shear
	// strips are the per-strip angles (absolute degrees) at
	// their centre y in original image coordinates, sorted
	// by y. Empty when local correction is not in effect.
	strips []stripSkew
	area   image.Rectangle
	cx     float64 // shear pivot x, original coordinates
}

type stripSkew struct {
	cy   float64 // strip centre y, original coordinates
	deg  float64
	gain float64 // strip score at deg / at global angle
}

// Correction thresholds: below minDeskewDeg the shear would
// resample a level page for nothing; a strip must disagree
// with the global angle by localSkewDelta before the warp
// replaces the single shear (strip estimates are noisier).
const (
	minDeskewDeg   = 0.15
	localSkewDelta = 0.30
	maxSkewDeg     = 6.0
)

// planDeskew measures area's skew. optOut (Options/OCR
// NoDeskew) still measures — Page.Skew is evidence either
// way — but never applies correction.
func planDeskew(img image.Image, area image.Rectangle, optOut bool) deskewPlan {
	plan := deskewPlan{area: area, cx: float64(area.Min.X+area.Max.X) / 2}
	b := area.Intersect(img.Bounds())
	if b.Empty() || b.Dx() < 40 || b.Dy() < 12 {
		return plan
	}
	ink := inkMap(img, b)
	pts := inkPoints(ink, b)
	if len(pts) < 400 {
		return plan
	}
	deg, ok := estimateSkew(pts, b)
	if !ok {
		return plan
	}
	plan.known, plan.deg = true, deg
	if optOut {
		return plan
	}
	// Local strips: four horizontal bands over the ink's own
	// y-extent (text rarely fills the whole area; strips over
	// empty paper cannot vote). Each needs its own ink and a
	// confident estimate; a strip that cannot be measured
	// simply does not vote.
	inkMinY, inkMaxY := pts[0].Y, pts[0].Y
	for _, p := range pts {
		inkMinY, inkMaxY = min(inkMinY, p.Y), max(inkMaxY, p.Y)
	}
	var strips []stripSkew
	maxDelta := 0.0
	for s := 0; s < 4; s++ {
		y0 := inkMinY + (inkMaxY-inkMinY)*s/4
		y1 := inkMinY + (inkMaxY-inkMinY)*(s+1)/4
		var sub []image.Point
		for _, p := range pts {
			if p.Y >= y0 && p.Y < y1 {
				sub = append(sub, p)
			}
		}
		if len(sub) < 300 {
			continue
		}
		stripRect := image.Rect(b.Min.X, y0, b.Max.X, y1)
		sdeg, ok := estimateSkew(sub, stripRect)
		if !ok {
			continue
		}
		gain := skewScore(sub, stripRect, sdeg) / skewScore(sub, stripRect, deg)
		strips = append(strips, stripSkew{cy: float64(y0+y1) / 2, deg: sdeg, gain: gain})
	}
	// A strip angle far from the global angle is not
	// curvature, it is a sparse-strip artefact: real local
	// skew varies smoothly around the page angle (measured
	// on a real scan: sparse page, strips at -5.9° against
	// global +0.6°, warp read nothing at all).
	{
		kept := strips[:0]
		for _, st := range strips {
			if math.Abs(st.deg-deg) <= 2.5 {
				kept = append(kept, st)
			}
		}
		strips = kept
	}
	// Outlier rejection: a sparse strip (dual dialogue, a
	// lone short line) can estimate a wild angle with a
	// convincing-looking score gain (measured: -2° page,
	// one strip +3.1°). Real curvature is smooth, so strips
	// far from the median strip angle do not vote.
	if len(strips) >= 3 {
		degs := make([]float64, len(strips))
		for i, st := range strips {
			degs[i] = st.deg
		}
		sort.Float64s(degs)
		median := degs[len(degs)/2]
		kept := strips[:0]
		for _, st := range strips {
			if math.Abs(st.deg-median) <= 1.0 {
				kept = append(kept, st)
			}
		}
		strips = kept
	}
	for _, st := range strips {
		maxDelta = math.Max(maxDelta, math.Abs(st.deg-deg))
	}
	// Local warp only when strips materially disagree with
	// the global angle; with just two strips there is no
	// median to trust, so the deviating strip must also
	// explain its ink better than the global angle does.
	local := len(strips) >= 2 && maxDelta >= localSkewDelta
	if local && len(strips) == 2 {
		local = false
		for _, st := range strips {
			if math.Abs(st.deg-deg) >= localSkewDelta && st.gain >= 1.02 {
				local = true
			}
		}
	}
	if local {
		plan.local, plan.strips = true, strips
	}
	if math.Abs(deg) >= minDeskewDeg || plan.local {
		plan.applied = true
	}
	return plan
}

// inkPoints is the area's ink pixel coordinates, subsampled
// to a cap so estimation cost is bounded on huge scans
// (projection variance does not need every pixel).
func inkPoints(ink []bool, b image.Rectangle) []image.Point {
	w, h := b.Dx(), b.Dy()
	total := 0
	for _, v := range ink {
		if v {
			total++
		}
	}
	stride := 1
	for total/stride > 60000 {
		stride++
	}
	pts := make([]image.Point, 0, min(total, 60000)+1)
	n := 0
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			if !ink[y*w+x] {
				continue
			}
			if n%stride == 0 {
				pts = append(pts, image.Point{b.Min.X + x, b.Min.Y + y})
			}
			n++
		}
	}
	return pts
}

// estimateSkew is the projection-variance angle for ink
// points inside b, degrees clockwise positive (text sloping
// down to the right is positive: ink y grows with x).
// ok=false when the ink is too sparse or too narrow for the
// profile to mean anything.
func estimateSkew(pts []image.Point, b image.Rectangle) (float64, bool) {
	if len(pts) < 400 || b.Dx() < 40 {
		return 0, false
	}
	// Ink x-span: a narrow column of text cannot show skew.
	minX, maxX := pts[0].X, pts[0].X
	for _, p := range pts {
		minX, maxX = min(minX, p.X), max(maxX, p.X)
	}
	if maxX-minX < 40 {
		return 0, false
	}
	score := func(deg float64) float64 { return skewScore(pts, b, deg) }
	// Coarse to fine: 0.25° steps over ±6°, then 0.05°
	// around the winner, then parabolic interpolation.
	best, bestScore := 0.0, score(0)
	for d := -maxSkewDeg; d <= maxSkewDeg; d += 0.25 {
		if s := score(d); s > bestScore {
			best, bestScore = d, s
		}
	}
	for d := best - 0.25; d <= best+0.25; d += 0.05 {
		if s := score(d); s > bestScore {
			best, bestScore = d, s
		}
	}
	// Parabolic peak between the 0.05° neighbours.
	sm, s0, sp := score(best-0.05), bestScore, score(best+0.05)
	if denom := sm - 2*s0 + sp; denom < 0 {
		if shift := 0.5 * (sm - sp) / denom; shift > -1 && shift < 1 {
			best += shift * 0.05
		}
	}
	return best, true
}

// skewScore is the projection-profile score of ink points
// sheared by deg: sum of squared row counts. Level text
// piles ink into line rows and empties the gaps.
func skewScore(pts []image.Point, b image.Rectangle, deg float64) float64 {
	if len(pts) == 0 {
		return 0
	}
	minX, maxX := pts[0].X, pts[0].X
	for _, p := range pts {
		minX, maxX = min(minX, p.X), max(maxX, p.X)
	}
	cx := float64(minX+maxX) / 2
	tan := math.Tan(deg * math.Pi / 180)
	exc := int(math.Ceil(math.Abs(tan) * float64(maxX-minX) / 2))
	hist := make([]int, b.Dy()+2*exc+2)
	for _, p := range pts {
		y := int(math.Round(float64(p.Y-b.Min.Y) - tan*(float64(p.X)-cx)))
		if y+exc >= 0 && y+exc < len(hist) {
			hist[y+exc]++
		}
	}
	sum := 0.0
	for _, c := range hist {
		sum += float64(c) * float64(c)
	}
	return sum
}

// degAt is the skew angle in effect at original y: the strip
// angle interpolated between strip centres under local
// correction, else the global angle.
func (p deskewPlan) degAt(y float64) float64 {
	if !p.local || len(p.strips) == 0 {
		return p.deg
	}
	st := p.strips
	if y <= st[0].cy {
		return st[0].deg
	}
	if y >= st[len(st)-1].cy {
		return st[len(st)-1].deg
	}
	for i := 1; i < len(st); i++ {
		if y <= st[i].cy {
			f := (y - st[i-1].cy) / (st[i].cy - st[i-1].cy)
			return st[i-1].deg + f*(st[i].deg-st[i-1].deg)
		}
	}
	return p.deg
}

// offset is the vertical displacement of the ink at original
// (x, y) under the measured skew: ink sits offset pixels
// below its level position. Correction samples source at
// dest+offset; box mapping adds offset back.
func (p deskewPlan) offset(x, y float64) float64 {
	return math.Tan(p.degAt(y)*math.Pi/180) * (x - p.cx)
}

// shear returns the deskewed greyscale image and its bounds:
// the read area expanded vertically so sheared ink is not
// clipped. Only meaningful when plan.applied.
func (p deskewPlan) shear(img image.Image) (*image.Gray, image.Rectangle) {
	area := p.area
	maxOff := 0.0
	for _, x := range []float64{float64(area.Min.X), float64(area.Max.X)} {
		for _, y := range []float64{float64(area.Min.Y), float64(area.Max.Y)} {
			maxOff = math.Max(maxOff, math.Abs(p.offset(x, y)))
		}
	}
	pad := int(math.Ceil(maxOff)) + 2
	bounds := image.Rect(area.Min.X, area.Min.Y-pad, area.Max.X, area.Max.Y+pad)
	out := image.NewGray(bounds)
	for y := bounds.Min.Y; y < bounds.Max.Y; y++ {
		for x := bounds.Min.X; x < bounds.Max.X; x++ {
			srcY := float64(y) + p.offset(float64(x), float64(y))
			out.SetGray(x, y, color.Gray{sampleLum(img, x, srcY)})
		}
	}
	return out, bounds
}

// sampleLum is bilinear luminance at (x, y), white outside
// the image.
func sampleLum(img image.Image, x int, y float64) uint8 {
	b := img.Bounds()
	if x < b.Min.X || x >= b.Max.X {
		return 255
	}
	y0 := int(math.Floor(y))
	f := y - float64(y0)
	at := func(yy int) float64 {
		if yy < b.Min.Y || yy >= b.Max.Y {
			return 255
		}
		return float64(lumAt(img, x, yy))
	}
	return uint8(math.Round(at(y0)*(1-f) + at(y0+1)*f))
}

// mapBox maps a box from sheared coordinates back to
// original page coordinates (bounding box of the four
// mapped corners; x is unchanged by a vertical shear).
func (p deskewPlan) mapBox(box image.Rectangle) image.Rectangle {
	if !p.applied {
		return box
	}
	minY, maxY := math.Inf(1), math.Inf(-1)
	for _, x := range []int{box.Min.X, box.Max.X} {
		for _, y := range []int{box.Min.Y, box.Max.Y} {
			oy := float64(y) + p.offset(float64(x), float64(y))
			minY, maxY = math.Min(minY, oy), math.Max(maxY, oy)
		}
	}
	return image.Rect(box.Min.X, int(math.Floor(minY)), box.Max.X, int(math.Ceil(maxY)))
}

// mapWords maps word and char boxes back to original
// coordinates, in place.
func (p deskewPlan) mapWords(words []Word) {
	if !p.applied {
		return
	}
	for i := range words {
		words[i].Box = p.mapBox(words[i].Box)
		for j := range words[i].Chars {
			words[i].Chars[j].Box = p.mapBox(words[i].Chars[j].Box)
		}
	}
}

// warning names the deskew evidence for Page.Warnings, ""
// when nothing was measured. Adjustment is reported, never
// silent: global angle, local range when warped, or the
// measured angle left uncorrected (opt-out or under the
// correction threshold).
func (p deskewPlan) warning() string {
	if !p.known {
		return ""
	}
	if !p.applied {
		return fmt.Sprintf("skew measured %+.2f degrees, not corrected", p.deg)
	}
	if p.local {
		lo, hi := p.strips[0].deg, p.strips[0].deg
		for _, s := range p.strips {
			lo, hi = math.Min(lo, s.deg), math.Max(hi, s.deg)
		}
		return fmt.Sprintf("deskewed locally: global %+.2f degrees, strip range %+.2f..%+.2f degrees (projection-variance estimate, shear warp; boxes in original coordinates)",
			p.deg, lo, hi)
	}
	return fmt.Sprintf("deskewed %+.2f degrees (projection-variance estimate, shear correction; boxes in original coordinates)", p.deg)
}

// sortedStrips is a test/debug helper: strip angles by y.
func (p deskewPlan) stripDegs() []float64 {
	out := make([]float64, len(p.strips))
	for i, s := range p.strips {
		out[i] = s.deg
	}
	sort.Float64s(out)
	return out
}
