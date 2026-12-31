package tompouce

import (
	"context"
	"fmt"
	"image"
	"strings"
)

// Retry read with a stronger model (tessdata_best beside
// tessdata_fast). Measured 2026-12-31, eng best (15.4MB,
// Lfys64/Lfx512, float64 training-state matrices) vs fast
// (4.1MB int8) on the fixture: clean fast wins narrowly
// (54/54 words vs 53/54, mean calibrated confidence 0.963 vs
// 0.955), half-size fast wins clearly (50 vs 33 words), 0.4x
// best wins clearly (44 vs 36 words, confidence 0.696 vs
// 0.668) — and best costs ~1.8x the page time. So best is a
// retry, not a replacement: re-read only when the first
// read's mean calibrated confidence is low, keep whichever
// reading scores better (mean confidence x dictionary hit,
// 2% margin, same selector as the low-DPI upscale retry).

func meanConfidence(p *Page) float64 {
	words := p.Words()
	if len(words) == 0 {
		return 0
	}
	sum := 0.0
	for _, w := range words {
		sum += w.Confidence
	}
	return sum / float64(len(words))
}

// readScore is the retry selector: mean calibrated
// confidence x dictionary hit rate (plain mean when no
// dictionary is available to judge hits).
func (o *OCR) readScore(opts *Options, p *Page) float64 {
	words := p.Words()
	if len(words) == 0 {
		return 0
	}
	dict, _ := o.autoDictionary()
	if opts != nil && opts.Dictionary != nil {
		dict = opts.Dictionary
	} else if o.Dictionary != nil {
		dict = o.Dictionary
	}
	mean := meanConfidence(p)
	if dict == nil || dict.Len() == 0 {
		return mean
	}
	hit := 0
	for _, w := range words {
		core := strings.Trim(w.Text, ".,;:!?()[]{}\"'«»“”‘’—–-")
		if dict.Contains(core) || dict.Contains(strings.ToLower(core)) || dict.Contains(upperFirst(core)) {
			hit++
		}
	}
	return mean * float64(hit) / float64(len(words))
}

// retryRead re-reads with the retry model when configured
// and the first read is unconfident; returns the winning
// page, warning naming the outcome either way.
func (o *OCR) retryRead(ctx context.Context, img image.Image, opts *Options, page *Page) *Page {
	retry := o.RetryTrainingData
	below := 0.85
	if opts != nil {
		if opts.RetryTrainingData != nil {
			retry = opts.RetryTrainingData
		}
		if opts.RetryBelow > 0 {
			below = opts.RetryBelow
		}
	}
	if retry == nil || meanConfidence(page) >= below {
		return page
	}
	clone := &OCR{
		Language: o.Language, TrainingData: retry,
		Fallbacks: o.Fallbacks, Dictionary: o.Dictionary,
		NoAutoDictionary: o.NoAutoDictionary, NoDeskew: o.NoDeskew,
		ModelDirs: o.ModelDirs,
	}
	opts2 := Options{}
	if opts != nil {
		opts2 = *opts
	}
	opts2.RetryTrainingData = nil
	opts2.Progress, opts2.Yield, opts2.Trace = nil, nil, nil
	retryPage, err := clone.Read(ctx, img, &opts2)
	if err != nil {
		page.Warnings = append(page.Warnings,
			fmt.Sprintf("retry model read failed, keeping first read: %v", err))
		return page
	}
	first, second := o.readScore(opts, page), clone.readScore(&opts2, retryPage)
	if second > first*1.02 {
		retryPage.Warnings = append(retryPage.Warnings,
			fmt.Sprintf("retry model read won (score %.3f vs %.3f, mean calibrated confidence x dictionary hit)", second, first))
		return retryPage
	}
	page.Warnings = append(page.Warnings,
		fmt.Sprintf("retry model read scored no better (%.3f vs %.3f), keeping first read", second, first))
	return page
}
