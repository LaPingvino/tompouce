// Command tompouce reads a PNG page and prints its hOCR (or plain
// text with -text), and scores hOCR against an expected transcript
// with -score. It is the tool tracing iterations run to watch the
// score move.
//
// Usage:
//
//	tompouce [-text] [-dpi N] page.png
//	tompouce -score expected.txt result.hocr
package main

import (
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
	scoreFile := flag.String("score", "", "score the hOCR file argument against this expected-text file")
	flag.Parse()
	if err := run(*text, *dpi, *lang, *scoreFile, flag.Args()); err != nil {
		fmt.Fprintln(os.Stderr, "tompouce:", err)
		os.Exit(1)
	}
}

func run(text bool, dpi float64, lang, scoreFile string, args []string) error {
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
