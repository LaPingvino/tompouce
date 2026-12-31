package tompouce_test

import (
	"context"
	"os"
	"strings"
	"testing"

	"github.com/LaPingvino/tompouce"
)

// Retry logic with the fast model as its own retry: forced
// threshold runs the retry, identical score keeps the first
// read, warning names the outcome. No retry model = no
// warning, no second read.
func TestRetryReadLogic(t *testing.T) {
	eng, err := os.ReadFile("testdata/eng.traineddata")
	if err != nil {
		t.Fatal(err)
	}
	img := fixture(t)
	o := &tompouce.OCR{Language: "en", TrainingData: eng, RetryTrainingData: eng}
	page, err := o.Read(context.Background(), img, &tompouce.Options{RetryBelow: 0.99})
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(strings.Join(page.Warnings, " "), "retry model read scored no better") {
		t.Errorf("forced retry not named: %v", page.Warnings)
	}
	// Default threshold: clean fixture mean confidence is
	// above 0.85, no retry runs.
	page, err = o.Read(context.Background(), img, nil)
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(strings.Join(page.Warnings, " "), "retry model") {
		t.Errorf("retry ran on confident clean page: %v", page.Warnings)
	}
	if _, err := o.Read(context.Background(), img, &tompouce.Options{RetryBelow: 1.5}); err == nil {
		t.Errorf("RetryBelow > 1 accepted")
	}
}

// tessdata_best eng is recipe-only (15.4MB, see
// testdata/README.md): when fetched, it must parse (float64
// training-state matrices) and read the fixture near-exact,
// and as retry model it must win the 0.4x downscale where
// fast reads poorly.
func TestTessdataBestRecipe(t *testing.T) {
	best, err := os.ReadFile("testdata/eng-best.traineddata")
	if err != nil {
		t.Skip("eng-best.traineddata not fetched (recipe in testdata/README.md)")
	}
	eng, err := os.ReadFile("testdata/eng.traineddata")
	if err != nil {
		t.Fatal(err)
	}
	src := greyFixture(t)
	o := &tompouce.OCR{Language: "en", TrainingData: best}
	page, err := o.Read(context.Background(), src, nil)
	if err != nil {
		t.Fatal(err)
	}
	if len(page.Words()) < 50 {
		t.Errorf("best model words = %d, want near-full page", len(page.Words()))
	}
	small := downArea(src, 0.4)
	fast := &tompouce.OCR{Language: "en", TrainingData: eng, RetryTrainingData: best}
	page, err = fast.Read(context.Background(), small, nil)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(strings.Join(page.Warnings, " "), "retry model read won") {
		t.Errorf("best retry did not win 0.4x downscale: %v", page.Warnings)
	}
}
