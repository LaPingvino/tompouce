package tompouce

import (
	"context"
	"fmt"
	"image"

	"github.com/LaPingvino/tompouce/internal/lstm"
)

// ScoreText is CTC forced alignment for closed-set candidate
// scoring: log probability that the line image in box (empty
// box: whole image, which should be one text line) reads as
// exactly text, summed over alignments. Compare candidates
// for the same box; higher wins. Needs a model reader
// (TrainingData or ForLanguage); a rune outside the model
// charset errors rather than scoring zero silently.
func (o *OCR) ScoreText(ctx context.Context, img image.Image, box image.Rectangle, text string) (float64, error) {
	if err := ctx.Err(); err != nil {
		return 0, err
	}
	if img == nil || img.Bounds().Empty() {
		return 0, ErrNoImage
	}
	m, err := o.model()
	if err != nil {
		return 0, fmt.Errorf("tompouce: ScoreText needs a model: %w", err)
	}
	area := img
	if !box.Empty() {
		// Pad like Read's line crops: a tight ink box starves
		// the network of the paper margin it trained with.
		padY := box.Dy() / 2
		padX := box.Dy()
		padded := image.Rect(box.Min.X-padX, box.Min.Y-padY, box.Max.X+padX, box.Max.Y+padY)
		area = Crop(img, padded.Intersect(img.Bounds()))
	}
	t, err := lstm.ExtractLine(area, m.InputHeight, m.XScale)
	if err != nil {
		return 0, err
	}
	probs, err := m.Forward(t)
	if err != nil {
		return 0, err
	}
	return m.ScoreText(probs, text)
}
