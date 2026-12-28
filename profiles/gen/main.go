// Command gen Learn()s the sitelen pona reference chart into
// profiles/tok-qabp.json. Build-time tooling; run from the repo
// root after profiles/generate_sitelen_pona.py:
//
//	go run ./profiles/gen
package main

import (
	"bufio"
	"context"
	"fmt"
	"image"
	_ "image/png"
	"os"
	"strconv"
	"strings"

	"github.com/LaPingvino/tompouce"
)

func main() {
	if err := run(); err != nil {
		fmt.Fprintln(os.Stderr, "gen:", err)
		os.Exit(1)
	}
}

func run() error {
	words, runes, gloss, err := readWords("profiles/tok-qabp-words.tsv")
	if err != nil {
		return err
	}
	f, err := os.Open("testdata/sitelen-pona-chart.png")
	if err != nil {
		return err
	}
	defer f.Close()
	img, _, err := image.Decode(f)
	if err != nil {
		return err
	}
	profile, err := tompouce.Learn(context.Background(), []tompouce.Reference{{
		Kind:          tompouce.ReferenceChart,
		Image:         img,
		Charset:       string(runes),
		Language:      "tok-Qabp",
		Script:        "Sitelen_Pona",
		Direction:     tompouce.DirectionLTR,
		ClusterGlyphs: true,
		Gloss:         gloss,
	}})
	if err != nil {
		return err
	}
	out, err := os.Create("profiles/tok-qabp.json")
	if err != nil {
		return err
	}
	defer out.Close()
	if err := profile.Save(out); err != nil {
		return err
	}
	fmt.Printf("learned %d glyphs for %d words, coverage %.3f, warnings %v\n",
		profile.Glyphs(), len(words), profile.Coverage(), profile.Warnings)
	return nil
}

func readWords(path string) ([]string, []rune, map[rune]string, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, nil, nil, err
	}
	defer f.Close()
	var words []string
	var runes []rune
	gloss := map[rune]string{}
	sc := bufio.NewScanner(f)
	for sc.Scan() {
		word, code, ok := strings.Cut(sc.Text(), "\tU+")
		if !ok {
			return nil, nil, nil, fmt.Errorf("bad line %q", sc.Text())
		}
		n, err := strconv.ParseInt(code, 16, 32)
		if err != nil {
			return nil, nil, nil, err
		}
		words = append(words, word)
		runes = append(runes, rune(n))
		gloss[rune(n)] = word
	}
	return words, runes, gloss, sc.Err()
}
