// Package lstm is the recognizer side of the trace: turning a
// line image into the network's input tensor here, the forward
// pass in a later slice. It sits apart from internal/traineddata
// (the file format) because feature extraction is recognizer
// behaviour, not file format; inference will consume both, and
// the import direction lstm -> traineddata keeps that acyclic.
package lstm

// Feature extraction, traced 2026-12-28 from Tesseract sources
// (no code copied):
//
//   - LSTMRecognizer::RecognizeLine (src/lstm/lstmrecognizer.cpp)
//     sets min_width = network XScaleFactor (3 for eng: one
//     output time step per 3 scaled input pixels, from the
//     Mp3,3 maxpool; see traineddata.Node.XScaleFactor) and
//     calls Input::PrepareLSTMInputs.
//   - Input::PrepareLSTMInputs (src/lstm/input.cpp): target
//     height is network NumInputs, defined as the input image
//     height (36 for eng, from the Input node's StaticShape).
//     kMaxInputHeight=48 only caps variable-height models.
//     Scaled width or height below min_width is an error
//     ("Image too small to scale").
//   - ImageData::PreScale (src/ccstruct/imagedata.cpp): uniform
//     scale factor target_height/input_height applied to both
//     axes (Leptonica pixScale upstream); scaled width is
//     round(factor * input_width). No aspect distortion beyond
//     integer rounding, no padding: the tensor is exactly the
//     scaled line.
//   - Input::PreparePixInput + NetworkIO::FromPix
//     (src/lstm/input.cpp, src/lstm/networkio.cpp): depth-1
//     models read 8-bit greyscale. Black/white points come from
//     ComputeBlackWhite: local minima/maxima along the middle
//     row (y = height/2) of the scaled image, black =
//     25th-percentile of minima, white = 75th-percentile of
//     maxima (STATS::ile, src/ccstruct/statistc.cpp: target =
//     frac*count clipped to [1,count], walk buckets, return
//     index - (sum-target)/bucket), defaults 0 / 255 when a
//     side has no extrema. contrast = (white-black)/2, floored
//     at 1 when non-positive.
//   - NetworkIO::SetPixel: float_pixel = (pixel-black)/contrast
//     - 1, so [black, white] maps to [-1, 1]. Int mode (eng is
//     int8-quantized) stores clip(round(128*float_pixel),
//     -127, 127): black point -127, white point +127 (128
//     clipped), mid grey 0.
//
// Deviations, stated plainly: upstream scales with Leptonica
// pixScale and converts colour with Leptonica; neither filter
// is traced here. This package composites alpha over white,
// converts with 299/587/114 luminance (the convention already
// used for ink detection in the root package), and resamples
// with exact area weighting (box filter with fractional edges,
// identity at scale 1). Geometry and value mapping match
// upstream; individual resampled pixels may differ from
// Leptonica's. Upstream randomizes out-of-image padding in
// Copy2DImage; there is no padding here because the tensor is
// exactly the scaled line, so nothing needs randomizing.

import (
	"fmt"
	"image"
	"math"
	"sort"
)

// EngInputHeight is the eng model's input height, from its
// Input StaticShape [1,36,0,1]. Other models carry their own;
// inference should read it from the parsed weights tree rather
// than assume 36.
const EngInputHeight = 36

// EngXScale is the eng model's time-step reduction: Mp3,3
// maxpool, everything else x-preserving.
const EngXScale = 3

// Tensor is a prepared line: Height x Width int8 values in
// [-127,127], row-major (Data[y*Width+x]), depth 1. Scale is
// the image scale factor applied (target/source height), so a
// scaled x coordinate divided by Scale is the source line x;
// one output time step covers XScale scaled pixels.
type Tensor struct {
	Height int
	Width  int
	Depth  int // always 1 this slice (greyscale models)
	Data   []int8

	Scale        float64 // target height / source height
	SourceWidth  int
	SourceHeight int
	XScale       int

	// Black, White, Contrast are the ComputeBlackWhite points
	// actually used, in 0..255 grey units (White can reach 256
	// through the ile interpolation on a single maximum).
	Black, White, Contrast float64
}

// At is the int8 value at scaled pixel (x, y); 0 outside.
func (t *Tensor) At(x, y int) int8 {
	if x < 0 || x >= t.Width || y < 0 || y >= t.Height {
		return 0
	}
	return t.Data[y*t.Width+x]
}

// FloatAt is At as the network's float input, value/127.
func (t *Tensor) FloatAt(x, y int) float64 {
	return float64(t.At(x, y)) / 127
}

// ExtractLine prepares a line image for a greyscale model with
// the given input height and x-scale factor: uniform scaling
// to height, width round(sourceWidth*height/sourceHeight),
// black/white contrast stretch, int8 mapping as documented
// above. Scaled width below xScale is an error, mirroring
// PrepareLSTMInputs with min_width = XScaleFactor.
func ExtractLine(img image.Image, height, xScale int) (*Tensor, error) {
	if img == nil {
		return nil, fmt.Errorf("lstm: no image")
	}
	if height <= 0 || xScale <= 0 {
		return nil, fmt.Errorf("lstm: height %d and x-scale %d must be positive", height, xScale)
	}
	b := img.Bounds()
	sw, sh := b.Dx(), b.Dy()
	if sw <= 0 || sh <= 0 {
		return nil, fmt.Errorf("lstm: empty image %v", b)
	}
	scale := float64(height) / float64(sh)
	width := int(math.Round(float64(sw) * scale))
	if width < xScale {
		return nil, fmt.Errorf("lstm: line %dx%d scales to %dx%d, below min width %d (x-scale)",
			sw, sh, width, height, xScale)
	}
	if width > 1<<20 {
		return nil, fmt.Errorf("lstm: line %dx%d scales to width %d, implausibly wide", sw, sh, width)
	}

	grey := make([]float64, sw*sh)
	fillGrey(grey, img, b)
	scaled := resample(grey, sw, sh, width, height)

	black, white := blackWhite(scaled, width, height)
	contrast := (white - black) / 2
	if contrast <= 0 {
		contrast = 1
	}
	t := &Tensor{
		Height: height, Width: width, Depth: 1,
		Data:         make([]int8, width*height),
		Scale:        scale,
		SourceWidth:  sw,
		SourceHeight: sh,
		XScale:       xScale,
		Black:        black,
		White:        white,
		Contrast:     contrast,
	}
	for i, px := range scaled {
		t.Data[i] = setPixel(px, black, contrast)
	}
	return t, nil
}

// ExtractEngLine is ExtractLine at the eng geometry, 36 high,
// x-scale 3.
func ExtractEngLine(img image.Image) (*Tensor, error) {
	return ExtractLine(img, EngInputHeight, EngXScale)
}

// greyAt is one pixel as 0..255 greyscale: alpha composited
// over white, then 299/587/114 luminance.
func greyAt(img image.Image, x, y int) float64 {
	r, g, bl, a := img.At(x, y).RGBA() // 16-bit, premultiplied
	return greyRGBA(r, g, bl, a)
}

func greyRGBA(r, g, bl, a uint32) float64 {
	// Composite over white: out = premultiplied + (1-alpha)*white.
	inv := float64(0xffff - a)
	lum := (299*float64(r) + 587*float64(g) + 114*float64(bl)) / 1000
	return (lum + inv) / 0xffff * 255
}

// fillGrey fills grey (row-major over bounds b) with greyAt
// values, reading Pix directly for the common concrete types
// instead of paying an interface-boxing At allocation per
// pixel. Arithmetic replicates each type's RGBA() exactly.
func fillGrey(grey []float64, img image.Image, b image.Rectangle) {
	sw := b.Dx()
	switch im := img.(type) {
	case *image.RGBA:
		for y := 0; y < b.Dy(); y++ {
			i := im.PixOffset(b.Min.X, b.Min.Y+y)
			for x := 0; x < sw; x++ {
				r, g, bl, a := im.Pix[i], im.Pix[i+1], im.Pix[i+2], im.Pix[i+3]
				grey[y*sw+x] = greyRGBA(uint32(r)|uint32(r)<<8, uint32(g)|uint32(g)<<8,
					uint32(bl)|uint32(bl)<<8, uint32(a)|uint32(a)<<8)
				i += 4
			}
		}
	case *image.NRGBA:
		for y := 0; y < b.Dy(); y++ {
			i := im.PixOffset(b.Min.X, b.Min.Y+y)
			for x := 0; x < sw; x++ {
				r, g, bl, a := uint32(im.Pix[i]), uint32(im.Pix[i+1]), uint32(im.Pix[i+2]), uint32(im.Pix[i+3])
				r |= r << 8
				g |= g << 8
				bl |= bl << 8
				a |= a << 8
				grey[y*sw+x] = greyRGBA(r*a/0xffff, g*a/0xffff, bl*a/0xffff, a)
				i += 4
			}
		}
	case *image.Gray:
		for y := 0; y < b.Dy(); y++ {
			i := im.PixOffset(b.Min.X, b.Min.Y+y)
			for x := 0; x < sw; x++ {
				v := uint32(im.Pix[i+x])
				v |= v << 8
				grey[y*sw+x] = greyRGBA(v, v, v, 0xffff)
			}
		}
	default:
		for y := 0; y < b.Dy(); y++ {
			for x := 0; x < sw; x++ {
				grey[y*sw+x] = greyAt(img, b.Min.X+x, b.Min.Y+y)
			}
		}
	}
}

// resample area-weights src (sw x sh) onto dw x dh: each
// destination pixel averages the source rectangle it covers,
// fractional edges weighted. Identity when sizes match.
func resample(src []float64, sw, sh, dw, dh int) []float64 {
	dst := make([]float64, dw*dh)
	xRatio := float64(sw) / float64(dw)
	yRatio := float64(sh) / float64(dh)
	for dy := 0; dy < dh; dy++ {
		y0 := float64(dy) * yRatio
		y1 := y0 + yRatio
		for dx := 0; dx < dw; dx++ {
			x0 := float64(dx) * xRatio
			x1 := x0 + xRatio
			var sum, area float64
			for sy := int(y0); sy < sh && float64(sy) < y1; sy++ {
				wy := math.Min(y1, float64(sy+1)) - math.Max(y0, float64(sy))
				if wy <= 0 {
					continue
				}
				for sx := int(x0); sx < sw && float64(sx) < x1; sx++ {
					wx := math.Min(x1, float64(sx+1)) - math.Max(x0, float64(sx))
					if wx <= 0 {
						continue
					}
					sum += src[sy*sw+sx] * wx * wy
					area += wx * wy
				}
			}
			if area > 0 {
				dst[dy*dw+dx] = sum / area
			}
		}
	}
	return dst
}

// blackWhite is ComputeBlackWhite on the scaled grey image:
// local extrema of the middle row, quartile points via ile.
func blackWhite(grey []float64, w, h int) (black, white float64) {
	var mins, maxes []int
	if w >= 3 {
		y := h / 2
		row := grey[y*w : y*w+w]
		px := func(x int) int { return int(math.Round(row[x])) }
		prev, curr := px(0), px(1)
		for x := 1; x+1 < w; x++ {
			next := px(x + 1)
			if (curr < prev && curr <= next) || (curr <= prev && curr < next) {
				mins = append(mins, curr)
			}
			if (curr > prev && curr >= next) || (curr >= prev && curr > next) {
				maxes = append(maxes, curr)
			}
			prev, curr = curr, next
		}
	}
	if len(mins) == 0 {
		mins = []int{0}
	}
	if len(maxes) == 0 {
		maxes = []int{255}
	}
	return ile(mins, 0.25), ile(maxes, 0.75)
}

// ile is STATS::ile over integer samples in [0,255]: target =
// frac*count clipped to [1,count]; walk value buckets upward
// until the cumulative count reaches target, then interpolate
// back inside the last bucket. A single sample v returns v+1.
func ile(samples []int, frac float64) float64 {
	sorted := append([]int(nil), samples...)
	sort.Ints(sorted)
	target := frac * float64(len(sorted))
	if target < 1 {
		target = 1
	}
	if target > float64(len(sorted)) {
		target = float64(len(sorted))
	}
	sum := 0
	for i, v := range sorted {
		sum++
		// Bucket v ends at cumulative sum; ile walks buckets,
		// so it stops in bucket v when sum >= target and the
		// next sample (if any) is a different value or the
		// bucket is exhausted.
		if float64(sum) >= target && (i+1 == len(sorted) || sorted[i+1] != v) {
			bucket := 1
			for j := i - 1; j >= 0 && sorted[j] == v; j-- {
				bucket++
			}
			return float64(v+1) - (float64(sum)-target)/float64(bucket)
		}
	}
	return float64(sorted[len(sorted)-1] + 1)
}

// setPixel is NetworkIO::SetPixel in int mode.
func setPixel(pixel, black, contrast float64) int8 {
	f := (pixel-black)/contrast - 1
	v := math.Round(128 * f)
	if v < -127 {
		v = -127
	}
	if v > 127 {
		v = 127
	}
	return int8(v)
}
