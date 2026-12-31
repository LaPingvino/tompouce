package tompouce

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"
)

// ErrModelNotFound is returned when no installed traineddata
// model matches a requested code or language. The concrete
// error is *ModelNotFoundError, which names every directory
// searched — an honest not-found, never a silent English
// fallback.
var ErrModelNotFound = errors.New("tompouce: model not found")

// ModelNotFoundError describes a failed model lookup.
type ModelNotFoundError struct {
	Tag      string   // language tag asked for, "" for a bare code lookup
	Code     string   // traineddata code(s) tried, comma-joined
	Searched []string // directories searched, in order
}

func (e *ModelNotFoundError) Error() string {
	what := e.Code
	if e.Tag != "" {
		what = fmt.Sprintf("%s (%s)", e.Tag, e.Code)
	}
	return fmt.Sprintf("tompouce: no traineddata model for %s; searched %s",
		what, strings.Join(e.Searched, ", "))
}

func (e *ModelNotFoundError) Is(target error) bool { return target == ErrModelNotFound }

// InstalledModel is one traineddata file found on disk.
type InstalledModel struct {
	Code    string // "eng", "fas", "script/Latin"
	Path    string
	Size    int64
	Version string // traineddata version component
}

// ModelCatalog is the result of DiscoverModels: every usable
// model found, warnings for files that looked like models but
// did not parse (skipped, never fatal), and the directories
// searched, in precedence order.
type ModelCatalog struct {
	Models   []InstalledModel
	Warnings []string
	Searched []string
}

// Find returns the catalog entry for a traineddata code.
func (c *ModelCatalog) Find(code string) (InstalledModel, bool) {
	for _, m := range c.Models {
		if m.Code == code {
			return m, true
		}
	}
	return InstalledModel{}, false
}

// Resolve returns the installed model that exactly serves a
// BCP 47 tag or traineddata code, without fallback plans:
// an installed code spelled as the tag ("swe", "script/Latin",
// a custom "xyz"), the tag's ModelCode if installed, or an
// installed code whose reverse-mapped language
// (LanguageForModelCode) is the tag's primary subtag — so
// "sv"/"sv-SE" find an installed swe.traineddata even where
// the forward table has no entry, and a suffixed installed
// code ("swe_latn") matches by its base. Exact beats fallback
// in ForLanguage: a language with its own installed model is
// never read through its script fallback.
func (c *ModelCatalog) Resolve(tag string) (InstalledModel, bool) {
	for _, code := range c.exactCodes(tag) {
		if m, ok := c.Find(code); ok {
			return m, true
		}
	}
	return InstalledModel{}, false
}

// exactCodes is the ordered candidate list Resolve tries,
// also the head of ForLanguage's list (its error names them).
func (c *ModelCatalog) exactCodes(tag string) []string {
	var codes []string
	add := func(code string) {
		if code != "" && !contains(codes, code) {
			codes = append(codes, code)
		}
	}
	raw := strings.TrimSpace(tag)
	primary := strings.ToLower(strings.ReplaceAll(raw, "_", "-"))
	if i := strings.IndexByte(primary, '-'); i > 0 {
		primary = primary[:i]
	}
	// 1. Installed code spelled as asked, case-insensitively
	// ("SWE", "script/latin", "chi-sim" for chi_sim), or as
	// the tag's primary subtag ("swe-SE" -> swe).
	for _, m := range c.Models {
		if strings.EqualFold(m.Code, raw) ||
			strings.EqualFold(m.Code, strings.ReplaceAll(raw, "-", "_")) ||
			strings.EqualFold(m.Code, strings.ReplaceAll(raw, "-", "/")) ||
			strings.EqualFold(m.Code, primary) {
			add(m.Code)
		}
	}
	// 2. The forward table.
	if code, ok := ModelCode(tag); ok {
		add(code)
	}
	// 3. Reverse mapping over what is actually installed:
	// code (or its _suffix base) -> BCP 47 -> primary subtag.
	for _, m := range c.Models {
		base := m.Code
		if i := strings.IndexByte(base, '_'); i > 0 {
			base = base[:i]
		}
		if lang, ok := LanguageForModelCode(base); ok {
			lp := strings.ToLower(lang)
			if i := strings.IndexByte(lp, '-'); i > 0 {
				lp = lp[:i]
			}
			if lp == primary {
				add(m.Code)
			}
		}
	}
	return codes
}

// Codes lists the available traineddata codes, sorted.
func (c *ModelCatalog) Codes() []string {
	out := make([]string, len(c.Models))
	for i, m := range c.Models {
		out[i] = m.Code
	}
	return out
}

// DefaultModelDirs is where installed traineddata lives, in
// precedence order: $TESSDATA_PREFIX (the directory itself and
// its tessdata/ child, both spellings occur in the wild),
// ~/.local/share/tessdata, /usr/share/tessdata,
// /usr/share/tesseract-ocr/*/tessdata (newest version first),
// /usr/local/share/tessdata, /opt/homebrew/share/tessdata and
// /usr/local/Cellar-style prefixes are covered by
// TESSDATA_PREFIX on those systems. No network: discovery is
// filesystem only, so it behaves the same offline and in
// sandboxed builds (where it simply finds nothing).
func DefaultModelDirs() []string {
	var dirs []string
	if p := os.Getenv("TESSDATA_PREFIX"); p != "" {
		dirs = append(dirs, p, filepath.Join(p, "tessdata"))
	}
	if home, err := os.UserHomeDir(); err == nil && home != "" {
		dirs = append(dirs,
			filepath.Join(home, ".local", "share", "tessdata"),
			filepath.Join(home, ".tessdata"),
			// Caches other programs fill with the same
			// traineddata files: tesseract.js downloads,
			// OCRmyPDF/tesseract user installs.
			filepath.Join(home, ".cache", "tessdata"),
			filepath.Join(home, ".cache", "tesseract"),
		)
	}
	dirs = append(dirs, "/usr/share/tessdata")
	if glob, err := filepath.Glob("/usr/share/tesseract-ocr/*/tessdata"); err == nil {
		sort.Sort(sort.Reverse(sort.StringSlice(glob)))
		dirs = append(dirs, glob...)
	}
	dirs = append(dirs, "/usr/local/share/tessdata", "/opt/homebrew/share/tessdata",
		"/usr/share/tesseract-ocr/tessdata",
		"/snap/tesseract/current/usr/share/tessdata")
	return dedupeDirs(dirs)
}

func dedupeDirs(dirs []string) []string {
	seen := map[string]bool{}
	out := dirs[:0]
	for _, d := range dirs {
		if d == "" || seen[d] {
			continue
		}
		seen[d] = true
		out = append(out, d)
	}
	return out
}

// DiscoverModels scans dirs (nil: DefaultModelDirs) for
// *.traineddata files, including the script/ subdirectory
// ("script/Latin"). Earlier directories win on duplicate
// codes. Files that do not parse as traineddata are skipped
// with a warning naming the file. A missing directory is not
// an error; it is simply searched and found empty.
func DiscoverModels(dirs []string) *ModelCatalog {
	if dirs == nil {
		dirs = DefaultModelDirs()
	}
	cat := &ModelCatalog{Searched: dedupeDirs(append([]string(nil), dirs...))}
	seen := map[string]bool{}
	for _, dir := range cat.Searched {
		for _, sub := range []string{"", "script"} {
			entries, err := os.ReadDir(filepath.Join(dir, sub))
			if err != nil {
				continue
			}
			names := make([]string, 0, len(entries))
			for _, e := range entries {
				if !e.IsDir() && strings.HasSuffix(e.Name(), ".traineddata") {
					names = append(names, e.Name())
				}
			}
			sort.Strings(names)
			for _, name := range names {
				code := strings.TrimSuffix(name, ".traineddata")
				if sub != "" {
					code = sub + "/" + code
				}
				if seen[code] {
					continue
				}
				path := filepath.Join(dir, sub, name)
				data, err := os.ReadFile(path)
				if err != nil {
					cat.Warnings = append(cat.Warnings,
						fmt.Sprintf("skipping unreadable model %s: %v", path, err))
					continue
				}
				sum, err := InspectModel(data)
				if err != nil {
					cat.Warnings = append(cat.Warnings,
						fmt.Sprintf("skipping corrupt model %s: %v", path, err))
					continue
				}
				seen[code] = true
				cat.Models = append(cat.Models, InstalledModel{
					Code: code, Path: path,
					Size: int64(len(data)), Version: sum.Version,
				})
			}
		}
	}
	sort.Slice(cat.Models, func(i, j int) bool { return cat.Models[i].Code < cat.Models[j].Code })
	return cat
}

// LoadModel finds and reads the traineddata for a code
// ("eng", "script/Latin") in dirs (nil: defaults). Not found
// is *ModelNotFoundError naming the searched directories.
func LoadModel(code string, dirs []string) ([]byte, InstalledModel, error) {
	cat := DiscoverModels(dirs)
	m, ok := cat.Find(code)
	if !ok {
		return nil, InstalledModel{}, &ModelNotFoundError{Code: code, Searched: cat.Searched}
	}
	data, err := os.ReadFile(m.Path)
	if err != nil {
		return nil, m, fmt.Errorf("tompouce: reading model %s: %w", m.Path, err)
	}
	return data, m, nil
}

// ForLanguage returns a reader for a BCP 47 tag (or traineddata
// code) using an installed model: the language's own model if
// present (ModelCatalog.Resolve: exact installed code,
// forward table, or reverse-mapped installed code — "sv"
// finds swe.traineddata), else its fallback plan's models in
// order (script models included), else *ModelNotFoundError
// naming the codes tried and directories searched. This is the no-Tesseract
// path: tompouce reads the original traineddata files an
// installed tesseract would have used, without the binary.
func ForLanguage(tag string, dirs []string) (*OCR, error) {
	return (&OCR{ModelDirs: dirs}).ForLanguage(tag)
}

// ForLanguage is ForLanguage with this reader's configuration
// (ModelDirs, Fallbacks, NoAutoDictionary, NoDeskew) carried
// over. The returned reader's Language is the tag as given;
// which model actually loaded is in its ModelCode/ModelPath.
func (o *OCR) ForLanguage(tag string) (*OCR, error) {
	cat := DiscoverModels(o.ModelDirs)
	// Exact installed model first (installed-code spelling,
	// forward table, reverse mapping over installed codes),
	// fallback plan only after: sv finds swe, and a language
	// with its own installed model never reads via fallback.
	codes := cat.exactCodes(tag)
	if f, ok := o.FallbackFor(tag); ok {
		for _, m := range f.Models {
			if !contains(codes, m) {
				codes = append(codes, m)
			}
		}
	}
	if len(codes) == 0 {
		// Unknown tag, no fallback plan: nothing honest to try.
		return nil, &ModelNotFoundError{Tag: tag, Code: "no known model", Searched: cat.Searched}
	}
	for _, code := range codes {
		m, ok := cat.Find(code)
		if !ok {
			continue
		}
		data, err := os.ReadFile(m.Path)
		if err != nil {
			return nil, fmt.Errorf("tompouce: reading model %s: %w", m.Path, err)
		}
		return &OCR{
			Language:         tag,
			TrainingData:     data,
			Fallbacks:        o.Fallbacks,
			NoAutoDictionary: o.NoAutoDictionary,
			NoDeskew:         o.NoDeskew,
			ModelDirs:        o.ModelDirs,
			ModelCode:        m.Code,
			ModelPath:        m.Path,
		}, nil
	}
	return nil, &ModelNotFoundError{
		Tag: tag, Code: strings.Join(codes, ", "), Searched: cat.Searched,
	}
}

func contains(s []string, v string) bool {
	for _, x := range s {
		if x == v {
			return true
		}
	}
	return false
}

// WordList is a dictionary file another program installed
// that tompouce's dictionary layer can read: hunspell .dic
// (ParseWordList strips the count line and /flags; affix
// expansion is not done, so forms are headwords).
type WordList struct {
	Lang   string // file stem, e.g. "en_US", "pt_PT", "eo"
	Path   string
	Format string // "hunspell"
	Size   int64
}

// DefaultWordListDirs is where hunspell dictionaries live:
// ~/.local/share/hunspell, /usr/share/hunspell,
// /usr/share/myspell, LibreOffice's bundled dictionaries.
func DefaultWordListDirs() []string {
	var dirs []string
	if home, err := os.UserHomeDir(); err == nil && home != "" {
		dirs = append(dirs, filepath.Join(home, ".local", "share", "hunspell"))
	}
	dirs = append(dirs, "/usr/share/hunspell", "/usr/share/myspell",
		"/usr/lib/libreoffice/share/extensions",
		"/usr/share/libreoffice/share/extensions")
	return dedupeDirs(dirs)
}

// DiscoverWordLists scans dirs (nil: defaults) for hunspell
// .dic files, recursing one level (LibreOffice extension
// layout). Reading them is the caller's choice: licences vary
// per dictionary (often GPL/LGPL/MPL), so tompouce lists but
// never bundles or auto-loads them.
func DiscoverWordLists(dirs []string) []WordList {
	if dirs == nil {
		dirs = DefaultWordListDirs()
	}
	var out []WordList
	seen := map[string]bool{}
	var scan func(dir string, depth int)
	scan = func(dir string, depth int) {
		entries, err := os.ReadDir(dir)
		if err != nil {
			return
		}
		for _, e := range entries {
			path := filepath.Join(dir, e.Name())
			if e.IsDir() {
				if depth > 0 {
					scan(path, depth-1)
				}
				continue
			}
			if !strings.HasSuffix(e.Name(), ".dic") || seen[path] {
				continue
			}
			info, err := e.Info()
			if err != nil {
				continue
			}
			seen[path] = true
			out = append(out, WordList{
				Lang:   strings.TrimSuffix(e.Name(), ".dic"),
				Path:   path,
				Format: "hunspell",
				Size:   info.Size(),
			})
		}
	}
	for _, d := range dirs {
		scan(d, 2)
	}
	sort.Slice(out, func(i, j int) bool { return out[i].Path < out[j].Path })
	return out
}
