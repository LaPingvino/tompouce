package tompouce_test

import (
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/LaPingvino/tompouce"
)

func writeModel(t *testing.T, dir, name string, data []byte) {
	t.Helper()
	if err := os.MkdirAll(filepath.Dir(filepath.Join(dir, name)), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, name), data, 0o644); err != nil {
		t.Fatal(err)
	}
}

func TestDiscoverModels(t *testing.T) {
	eng := engModel(t)
	dir := t.TempDir()
	writeModel(t, dir, "eng.traineddata", eng)
	writeModel(t, dir, "script/Latin.traineddata", eng)
	writeModel(t, dir, "broken.traineddata", []byte("not a model"))
	writeModel(t, dir, "notes.txt", []byte("ignore me"))
	cat := tompouce.DiscoverModels([]string{dir, filepath.Join(dir, "missing")})
	if got := strings.Join(cat.Codes(), ","); got != "eng,script/Latin" {
		t.Fatalf("codes = %s", got)
	}
	m, ok := cat.Find("eng")
	if !ok || m.Size != int64(len(eng)) || m.Version == "" || !strings.HasSuffix(m.Path, "eng.traineddata") {
		t.Fatalf("eng entry = %+v ok=%v", m, ok)
	}
	if len(cat.Warnings) != 1 || !strings.Contains(cat.Warnings[0], "broken.traineddata") {
		t.Fatalf("warnings = %v", cat.Warnings)
	}
	if len(cat.Searched) != 2 {
		t.Fatalf("searched = %v", cat.Searched)
	}
}

func TestDiscoverPrecedenceAndEnv(t *testing.T) {
	eng := engModel(t)
	first, second := t.TempDir(), t.TempDir()
	writeModel(t, first, "eng.traineddata", eng)
	writeModel(t, second, "eng.traineddata", eng)
	cat := tompouce.DiscoverModels([]string{first, second})
	m, _ := cat.Find("eng")
	if !strings.HasPrefix(m.Path, first) {
		t.Fatalf("precedence: %s not in %s", m.Path, first)
	}
	t.Setenv("TESSDATA_PREFIX", first)
	dirs := tompouce.DefaultModelDirs()
	if len(dirs) < 2 || dirs[0] != first || dirs[1] != filepath.Join(first, "tessdata") {
		t.Fatalf("env dirs = %v", dirs)
	}
}

func TestForLanguageInstalled(t *testing.T) {
	eng := engModel(t)
	dir := t.TempDir()
	writeModel(t, dir, "eng.traineddata", eng)
	writeModel(t, dir, "script/Latin.traineddata", eng)

	r, err := tompouce.ForLanguage("en", []string{dir})
	if err != nil {
		t.Fatal(err)
	}
	if r.ModelCode != "eng" || len(r.TrainingData) != len(eng) {
		t.Fatalf("en reader code=%q data=%d", r.ModelCode, len(r.TrainingData))
	}
	// Tetum has no own model: fallback script/Latin loads.
	r, err = tompouce.ForLanguage("tet", []string{dir})
	if err != nil {
		t.Fatal(err)
	}
	if r.ModelCode != "script/Latin" {
		t.Fatalf("tet reader code=%q, want script/Latin fallback", r.ModelCode)
	}
	// Missing language: honest not-found naming searched dirs.
	_, err = tompouce.ForLanguage("pt-BR", []string{dir})
	if !errors.Is(err, tompouce.ErrModelNotFound) {
		t.Fatalf("pt err = %v", err)
	}
	var nf *tompouce.ModelNotFoundError
	if !errors.As(err, &nf) || len(nf.Searched) != 1 || !strings.Contains(err.Error(), dir) {
		t.Fatalf("not-found detail = %+v err=%v", nf, err)
	}
	// LoadModel bare code.
	data, m, err := tompouce.LoadModel("script/Latin", []string{dir})
	if err != nil || len(data) != len(eng) || m.Code != "script/Latin" {
		t.Fatalf("LoadModel = %d %+v %v", len(data), m, err)
	}
}

func TestDiscoverWordLists(t *testing.T) {
	dir := t.TempDir()
	writeModel(t, dir, "eo.dic", []byte("2\nsaluton\nmondo\n"))
	writeModel(t, dir, "ext/pt_PT.dic", []byte("1\nolá\n"))
	lists := tompouce.DiscoverWordLists([]string{dir})
	if len(lists) != 2 || lists[0].Lang != "eo" || lists[1].Lang != "pt_PT" {
		t.Fatalf("word lists = %+v", lists)
	}
}

// Exact-installed resolution: sv finds swe (forward table now
// covers it, reverse mapping over installed codes is the
// mechanism), exact installed beats fallback, custom codes
// resolve by spelling, unknown stays honest not-found.
func TestForLanguageExactInstalled(t *testing.T) {
	eng := engModel(t)
	dir := t.TempDir()
	writeModel(t, dir, "swe.traineddata", eng)
	writeModel(t, dir, "tet.traineddata", eng)
	writeModel(t, dir, "script/Latin.traineddata", eng)
	writeModel(t, dir, "xyz.traineddata", eng)
	for tag, want := range map[string]string{
		"sv": "swe", "sv-SE": "swe", "swe": "swe", "SWE": "swe",
		"tet":          "tet", // own model beats script/Latin fallback
		"xyz":          "xyz", // custom installed code, by spelling
		"script/latin": "script/Latin",
	} {
		r, err := tompouce.ForLanguage(tag, []string{dir})
		if err != nil {
			t.Errorf("ForLanguage(%q): %v", tag, err)
			continue
		}
		if r.ModelCode != want {
			t.Errorf("ForLanguage(%q) code=%q, want %q", tag, r.ModelCode, want)
		}
	}
	cat := tompouce.DiscoverModels([]string{dir})
	if m, ok := cat.Resolve("sv"); !ok || m.Code != "swe" {
		t.Errorf("Resolve(sv) = %+v, %v", m, ok)
	}
	if _, ok := cat.Resolve("fi"); ok {
		t.Errorf("Resolve(fi) ok with no fin installed")
	}
	if _, err := tompouce.ForLanguage("fi", []string{dir}); !errors.Is(err, tompouce.ErrModelNotFound) {
		t.Errorf("ForLanguage(fi) err=%v, want not-found naming fin", err)
	} else if !strings.Contains(err.Error(), "fin") {
		t.Errorf("not-found should name tried code fin: %v", err)
	}
	if code, ok := tompouce.ModelCode("sv"); !ok || code != "swe" {
		t.Errorf("ModelCode(sv) = %q, %v", code, ok)
	}
	if lang, ok := tompouce.LanguageForModelCode("swe"); !ok || lang != "sv" {
		t.Errorf("LanguageForModelCode(swe) = %q, %v", lang, ok)
	}
	if lang, ok := tompouce.LanguageForModelCode("por"); !ok || lang != "pt" {
		t.Errorf("LanguageForModelCode(por) = %q, %v", lang, ok)
	}
	if _, ok := tompouce.LanguageForModelCode("script/Latin"); ok {
		t.Errorf("script model must not claim a language")
	}
}
