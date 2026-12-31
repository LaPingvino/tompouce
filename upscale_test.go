package tompouce

import (
	"context"
	"strings"
	"testing"
)

func TestUpscaleFactor(t *testing.T) {
	for h, want := range map[int]int{0: 1, 8: 2, 19: 2, 20: 1, 36: 1, 100: 1} {
		if got := upscaleFactor(h); got != want {
			t.Errorf("upscaleFactor(%d) = %d, want %d", h, got, want)
		}
	}
}

// Low-DPI whole-page retry: half-size fixture reads through
// the 2x retry, boxes stay in original pixels, warning names
// it, opt-out does not retry.
func TestLowDPIUpscaleRetry(t *testing.T) {
	o, img := engOCR(t)
	// Half-size via the degraded helper's area average is in
	// the external test package; here nearest-halve the grey
	// fixture through upscaleCrop's inverse: use Region-free
	// small read of a downscaled copy built by hand.
	b := img.Bounds()
	small := upscaleCrop(img, b, 1) // grey copy at 1x, origin 0
	_ = small
	// Build half-size by averaging 2x2 blocks of luminance.
	half := halfGrey(img)
	page, err := o.Read(context.Background(), half, nil)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(strings.Join(page.Warnings, " "), "low-DPI upscale retry") {
		t.Errorf("warnings do not name upscale retry: %v", page.Warnings)
	}
	if len(page.Words()) < 45 {
		t.Errorf("half-size words = %d, want most of the page", len(page.Words()))
	}
	for _, w := range page.Words() {
		if !w.Box.In(half.Bounds()) {
			t.Fatalf("word %q box %v outside half-size page %v", w.Text, w.Box, half.Bounds())
		}
		for _, c := range w.Chars {
			if !c.Box.In(half.Bounds()) {
				t.Fatalf("char box %v outside page", c.Box)
			}
		}
	}
	page, err = o.Read(context.Background(), half, &Options{NoLowDPIUpscale: true})
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(strings.Join(page.Warnings, " "), "upscale retry") {
		t.Errorf("opt-out still retried: %v", page.Warnings)
	}
}
