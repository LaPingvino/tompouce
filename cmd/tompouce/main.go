// Command tompouce reads a PNG page and prints its hOCR (or plain
// text with -text), and scores hOCR against an expected transcript
// with -score. It is the tool tracing iterations run to watch the
// score move.
//
// Usage:
//
//	tompouce [-text] [-dpi N] [-model eng.traineddata] page.png
//	tompouce -debug DIR [-model eng.traineddata] page.png
//	tompouce -score expected.txt result.hocr
//	tompouce -inspect eng.traineddata
//	tompouce -structure page.png
//
// -debug writes the read's instrumentation into DIR:
// diagnostics.txt (decoder/model/ink/layout/per-line/
// timings), trace.txt (events as they happened), page.txt,
// page.hocr, and overlay.png (bands orange, line boxes
// blue, rejected ink magenta — the text file carries the
// same evidence without colour).
package main

import (
	"bytes"
	"context"
	"flag"
	"fmt"
	"image"
	"image/color"
	"image/draw"
	_ "image/gif"
	_ "image/jpeg"
	"image/png"
	"os"
	"path/filepath"
	"strings"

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
	debugDir := flag.String("debug", "", "write diagnostics/trace/overlay into this directory")
	models := flag.Bool("models", false, "list installed traineddata models (discovery) and exit")
	structure := flag.Bool("structure", false, "print structure analysis only (blocks/columns/roles/spot ink, no OCR)")
	flag.Parse()
	if err := run(*text, *dpi, *lang, *modelFile, *scoreFile, *inspect, *debugDir, *structure, *models, flag.Args()); err != nil {
		fmt.Fprintln(os.Stderr, "tompouce:", err)
		os.Exit(1)
	}
}

func run(text bool, dpi float64, lang, modelFile, scoreFile string, inspect bool, debugDir string, structure bool, models bool, args []string) error {
	if models {
		cat := tompouce.DiscoverModels(nil)
		for _, m := range cat.Models {
			fmt.Printf("%-16s %9d  %s  %s\n", m.Code, m.Size, m.Version, m.Path)
		}
		for _, w := range cat.Warnings {
			fmt.Fprintln(os.Stderr, "warning:", w)
		}
		fmt.Fprintf(os.Stderr, "searched: %s\n", strings.Join(cat.Searched, ", "))
		return nil
	}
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
	opts := &tompouce.Options{DPI: dpi}
	if structure {
		st, err := ocr.Structure(context.Background(), img, opts)
		if err != nil {
			return err
		}
		fmt.Printf("typical line height %.0f, text box %v, %d column(s), %d block(s), %d line(s)\n",
			st.TypicalLineHeight, st.TextBox, len(st.Columns), len(st.Blocks), len(st.Lines))
		for _, c := range st.Columns {
			fmt.Printf("column %d %v lines %v\n", c.Index, c.Box, c.LineIndexes)
		}
		for _, b := range st.Blocks {
			fmt.Printf("block %d %s/%s %v col %d lines %v conf %.2f %s\n",
				b.Order, b.Role, b.Kind, b.Box, b.Column, b.LineIndexes, b.Confidence,
				strings.Join(b.Evidence, "; "))
		}
		counts := map[string]int{}
		for _, ci := range st.Ink {
			counts[ci.Class.String()]++
		}
		fmt.Printf("ink classes %v, graphics %v\n", counts, st.Graphics)
		for _, w := range st.Warnings {
			fmt.Println("warning:", w)
		}
		return nil
	}
	var trace []tompouce.TraceEvent
	if debugDir != "" {
		opts.Diagnostics = true
		opts.Trace = func(ev tompouce.TraceEvent) { trace = append(trace, ev) }
	}
	page, err := ocr.Read(context.Background(), img, opts)
	if err != nil {
		return err
	}
	if debugDir != "" {
		if err := writeDebug(debugDir, img, page, trace); err != nil {
			return err
		}
		fmt.Fprintf(os.Stderr, "debug written to %s\n", debugDir)
	}
	if text {
		fmt.Print(page.Text())
	} else {
		fmt.Print(page.HOCR())
	}
	return nil
}

// writeDebug writes the -debug directory: diagnostics and
// trace as text (the evidence, no colour needed), the
// reading as text/hOCR, and an overlay image.
func writeDebug(dir string, img image.Image, page *tompouce.Page, trace []tompouce.TraceEvent) error {
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return err
	}
	var b strings.Builder
	fmt.Fprintf(&b, "tompouce %s language=%s skew=%.2f known=%v quality contrast=%.3f sharpness=%.3f\n",
		tompouce.Version, page.Language, page.Skew, page.SkewKnown, page.Quality.Contrast, page.Quality.Sharpness)
	for _, w := range page.Warnings {
		fmt.Fprintf(&b, "warning: %s\n", w)
	}
	d := page.Diagnostics
	if d != nil {
		fmt.Fprintf(&b, "decoder: mode=%s beam=%d dictionary=%d auto=%v lexicon=%d bias=%v charset=%v blacklist=%v alternatives=%d\n  %s\n",
			d.Decoder.Mode, d.Decoder.BeamWidth, d.Decoder.DictionaryWords, d.Decoder.AutoDictionary,
			d.Decoder.LexiconWords, d.Decoder.Bias, d.Decoder.Charset, d.Decoder.Blacklist, d.Decoder.Alternatives, d.Decoder.Summary)
		fmt.Fprintf(&b, "model: language=%s version=%s hash=%s charset=%d inputHeight=%d xScale=%d classes=%d rtl=%v\n",
			d.Model.Language, d.Model.Version, d.Model.Hash, d.Model.CharsetSize, d.Model.InputHeight, d.Model.XScale, d.Model.OutputClasses, d.Model.RTL)
		fmt.Fprintf(&b, "ink: paper=%d core=%d threshold=%d contrast=%d ink=%d/%d fraction=%.4f specks=%d spots=%d/%dpx cells=%d local=%d cellSize=%d thrRange=%.0f..%.0f gradient=%.2f edgeGradient=%.1f\n",
			d.Ink.Paper, d.Ink.Core, d.Ink.Threshold, d.Ink.Contrast, d.Ink.InkPixels, d.Ink.InkPixelsRaw, d.Ink.InkFraction,
			d.Ink.SpecksRemoved, d.Ink.SpotComponents, d.Ink.SpotPixels, d.Ink.Cells, d.Ink.LocalCells, d.Ink.CellSize,
			d.Ink.ThresholdMin, d.Ink.ThresholdMax, d.Ink.GradientMean, d.Ink.EdgeGradient)
		fmt.Fprintf(&b, "layout: typicalBand=%d bands=%d segments=%d suppressed=%d rejected=%d\n",
			d.Layout.TypicalBandHeight, len(d.Layout.Bands), d.Layout.Segments, d.Layout.Suppressed, len(d.Layout.Rejected))
		for i, band := range d.Layout.Bands {
			fmt.Fprintf(&b, "  band %d box=%v base=%d height=%d pixels=%d segments=%d\n", i, band.Box, band.BaseHeight, band.Height, band.Pixels, band.Segments)
		}
		for _, rj := range d.Layout.Rejected {
			fmt.Fprintf(&b, "  rejected %s box=%v pixels=%d\n", rj.Reason, rj.Box, rj.Pixels)
		}
		for _, ln := range d.Lines {
			fmt.Fprintf(&b, "  line %d box=%v band=%v crop=%v gapBefore=%d words=%d meanConf=%.3f failed=%v suppressed=%v tensor=%dx%d scale=%.3f black=%.0f white=%.0f contrast=%.0f range=%d..%d mean=%.1f inkFrac=%.3f timesteps=%d %s\n",
				ln.Index, ln.Box, ln.Band, ln.Crop, ln.GapBefore, ln.Words, ln.MeanConfidence, ln.Failed, ln.Suppressed,
				ln.Tensor.Width, ln.Tensor.Height, ln.Tensor.Scale, ln.Tensor.Black, ln.Tensor.White, ln.Tensor.Contrast,
				ln.Tensor.Min, ln.Tensor.Max, ln.Tensor.Mean, ln.Tensor.InkFraction, ln.Tensor.Timesteps, ln.Error)
		}
		for _, f := range d.Failed {
			fmt.Fprintf(&b, "  failed box=%v err=%v\n", f.Box, f.Err)
		}
		fmt.Fprintf(&b, "timings: total=%s deskew=%s layout=%s recognise=%s workers=%d lines=%d\n",
			d.Timings.Total, d.Timings.Deskew, d.Timings.Layout, d.Timings.Recognise, d.Timings.Workers, d.Timings.Lines)
	}
	files := map[string]string{
		"diagnostics.txt": b.String(),
		"page.txt":        page.Text(),
		"page.hocr":       page.HOCR(),
	}
	var tb strings.Builder
	for _, ev := range trace {
		fmt.Fprintf(&tb, "%s stage=%s box=%v value=%.3f count=%d duration=%s %s\n",
			ev.Kind, ev.Stage, ev.Box, ev.Value, ev.Count, ev.Duration, ev.Message)
	}
	files["trace.txt"] = tb.String()
	for name, content := range files {
		if err := os.WriteFile(filepath.Join(dir, name), []byte(content), 0o644); err != nil {
			return err
		}
	}
	// Overlay: bands orange, line boxes blue, rejected magenta.
	overlay := image.NewRGBA(img.Bounds())
	draw.Draw(overlay, img.Bounds(), img, img.Bounds().Min, draw.Src)
	if d != nil {
		for _, band := range d.Layout.Bands {
			outline(overlay, band.Box, color.RGBA{255, 128, 0, 255})
		}
		for _, ln := range d.Lines {
			outline(overlay, ln.Box, color.RGBA{0, 64, 255, 255})
		}
		for _, rj := range d.Layout.Rejected {
			outline(overlay, rj.Box, color.RGBA{255, 0, 255, 255})
		}
	}
	f, err := os.Create(filepath.Join(dir, "overlay.png"))
	if err != nil {
		return err
	}
	defer f.Close()
	return png.Encode(f, overlay)
}

func outline(img *image.RGBA, r image.Rectangle, c color.RGBA) {
	r = r.Intersect(img.Bounds())
	if r.Empty() {
		return
	}
	for x := r.Min.X; x < r.Max.X; x++ {
		img.SetRGBA(x, r.Min.Y, c)
		img.SetRGBA(x, r.Max.Y-1, c)
	}
	for y := r.Min.Y; y < r.Max.Y; y++ {
		img.SetRGBA(r.Min.X, y, c)
		img.SetRGBA(r.Max.X-1, y, c)
	}
}
