// Command tompouce reads a PNG page and prints its hOCR (or plain
// text with -text), and scores hOCR against an expected transcript
// with -score. It is the tool tracing iterations run to watch the
// score move.
//
// Usage:
//
//	tompouce [-text] [-dpi N] [-model eng.traineddata] page.png
//	tompouce -score expected.txt result.hocr
//	tompouce -inspect eng.traineddata
package main

import (
	"bytes"
	"context"
	"flag"
	"fmt"
	"image"
	_ "image/gif"
	_ "image/jpeg"
	_ "image/png"
	"os"

	"github.com/LaPingvino/tompouce"
	"github.com/LaPingvino/tompouce/internal/score"
)

func main() {
	text := flag.Bool("text", false, "print plain text instead of hOCR")
	dpi := flag.Float64("dpi", 0, "image resolution in pixels per inch (0: unknown)")
	lang := flag.String("lang", "", "model language (default eng)")
	modelFile := flag.String("model", "", ".traineddata model file to read with (none: nonsense baseline)")
	scoreFile := flag.String("score", "", "score the hOCR file argument against this expected-text file")
	inspect := flag.Bool("inspect", false, "inspect a .traineddata model file and print its summary")
	flag.Parse()
	if err := run(*text, *dpi, *lang, *modelFile, *scoreFile, *inspect, flag.Args()); err != nil {
		fmt.Fprintln(os.Stderr, "tompouce:", err)
		os.Exit(1)
	}
}

func run(text bool, dpi float64, lang, modelFile, scoreFile string, inspect bool, args []string) error {
	if inspect {
		if len(args) != 1 {
			return fmt.Errorf("-inspect wants one .traineddata file argument")
		}
		data, err := os.ReadFile(args[0])
		if err != nil {
			return err
		}
		model, err := tompouce.InspectModel(data)
		if err != nil {
			return err
		}
		fmt.Printf("version: %s\n", model.Version)
		fmt.Println("components:")
		for _, c := range model.Components {
			fmt.Printf("  %-18s offset %8d  size %8d\n", c.Name, c.Offset, c.Size)
		}
		fmt.Printf("unichars: %d (specials included), charset: %d runes\n", model.Unichars, len(model.Charset))
		sample := model.Charset
		if len(sample) > 40 {
			sample = sample[:40]
		}
		fmt.Printf("charset sample: %s\n", string(sample))
		fmt.Printf("recoder: %d codes, code range %d, output classes %d, null char %d\n",
			model.RecoderCodes, model.CodeRange, model.OutputClasses, model.NullChar)
		fmt.Printf("network: %s\n", model.NetworkSpec)
		fmt.Printf("input: height %d, width %d (0 = variable), depth %d; int mode %v, recoding %v\n",
			model.InputHeight, model.InputWidth, model.InputDepth, model.IntMode, model.Recoding)
		for _, l := range model.Layers {
			fmt.Printf("  %-10s %-16s params %v detail %q\n", l.Raw, l.Kind, l.Params, l.Detail)
		}
		if dict, err := tompouce.ModelDictionary(data); err == nil {
			var buf bytes.Buffer
			if err := dict.Save(&buf); err == nil {
				fmt.Printf("dictionary: %d words extracted from system dawg, rebuilt %d bytes\n",
					dict.Len(), buf.Len())
			}
		}
		return nil
	}
	if scoreFile != "" {
		if len(args) != 1 {
			return fmt.Errorf("-score wants one hOCR file argument")
		}
		expected, err := os.ReadFile(scoreFile)
		if err != nil {
			return err
		}
		hocr, err := os.ReadFile(args[0])
		if err != nil {
			return err
		}
		// Empty page rectangle: structure is checked against the
		// hOCR's own declared ocr_page bbox.
		fmt.Println(score.HOCR(string(expected), string(hocr), image.Rectangle{}))
		return nil
	}
	if len(args) != 1 {
		return fmt.Errorf("wants one image file argument")
	}
	f, err := os.Open(args[0])
	if err != nil {
		return err
	}
	defer f.Close()
	img, _, err := image.Decode(f)
	if err != nil {
		return err
	}
	ocr := &tompouce.OCR{Language: lang}
	if modelFile != "" {
		data, err := os.ReadFile(modelFile)
		if err != nil {
			return err
		}
		ocr.TrainingData = data
	}
	defer ocr.Close(context.Background())
	page, err := ocr.Read(context.Background(), img, &tompouce.Options{DPI: dpi})
	if err != nil {
		return err
	}
	if text {
		fmt.Print(page.Text())
	} else {
		fmt.Print(page.HOCR())
	}
	return nil
}
