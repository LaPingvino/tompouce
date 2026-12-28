package tompouce_test

import (
	"os"
	"strings"
	"testing"

	"github.com/LaPingvino/tompouce"
)

func engModel(t *testing.T) []byte {
	t.Helper()
	data, err := os.ReadFile("testdata/eng.traineddata")
	if err != nil {
		t.Fatal(err)
	}
	return data
}

func TestInspectModelEng(t *testing.T) {
	model, err := tompouce.InspectModel(engModel(t))
	if err != nil {
		t.Fatal(err)
	}
	if model.Version != "4.00.00alpha:eng:synth20170629" {
		t.Errorf("version %q", model.Version)
	}
	if len(model.Components) != 7 {
		t.Errorf("components %d, want 7", len(model.Components))
	}
	if model.Unichars != 112 || len(model.Charset) != 109 {
		t.Errorf("unichars %d charset %d", model.Unichars, len(model.Charset))
	}
	if model.OutputClasses != 111 || model.CodeRange != 111 || model.NullChar != 110 {
		t.Errorf("outputs %d range %d null %d", model.OutputClasses, model.CodeRange, model.NullChar)
	}
	if model.NetworkSpec != "[1,36,0,1Ct3,3,16Mp3,3Lfys48Lfx96Lrx96Lfx192O1c1]" {
		t.Errorf("spec %q", model.NetworkSpec)
	}
	if model.InputHeight != 36 || model.InputWidth != 0 || !model.IntMode || !model.Recoding {
		t.Errorf("input h %d w %d int %v recoding %v",
			model.InputHeight, model.InputWidth, model.IntMode, model.Recoding)
	}
	if len(model.Layers) != 7 || model.Layers[0].Kind != "conv" || model.Layers[6].Kind != "output" {
		t.Errorf("layers %+v", model.Layers)
	}
	if _, err := tompouce.InspectModel([]byte("nope")); err == nil {
		t.Errorf("InspectModel accepted garbage")
	}
}

func TestInfoCharsetFromModel(t *testing.T) {
	ocr := &tompouce.OCR{Language: "en", TrainingData: engModel(t)}
	info := ocr.Info()
	if len(info.Charset) != 109 {
		t.Fatalf("Info charset %d runes, want 109", len(info.Charset))
	}
	if !strings.ContainsRune(string(info.Charset), 'a') ||
		!strings.ContainsRune(string(info.Charset), 'Z') ||
		!strings.ContainsRune(string(info.Charset), '9') {
		t.Errorf("Info charset missing basics: %q", string(info.Charset))
	}
	if info.ModelVersion != "4.00.00alpha:eng:synth20170629" || info.ModelHash == "" {
		t.Errorf("Info version %q hash %q", info.ModelVersion, info.ModelHash)
	}
	// Corrupt model: Info stays honest and does not panic.
	bad := (&tompouce.OCR{TrainingData: []byte("garbage")}).Info()
	if bad.Charset != nil || bad.ModelVersion != "" || bad.ModelHash == "" {
		t.Errorf("corrupt model Info %+v", bad)
	}
	// No model: charset nil, as before.
	if none := tompouce.New().Info(); none.Charset != nil {
		t.Errorf("no-model charset %q, want nil", string(none.Charset))
	}
}
