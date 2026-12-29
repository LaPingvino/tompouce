package tompouce

// Structured warnings (InQuire blanks, 2026-12-29):
// Page.Warnings stays []string for compatibility;
// Page.WarningDetails carries the same warnings, same
// order, as {Kind, Severity, Source, Text} so consumers
// filter without text matching — drop Kind "info" (the
// informational engine/structure notes) and keep caveats.
// finishPage backfills details for every read path, so the
// two slices always agree in length and text.

import "strings"

// WarningSeverity is how much a warning should worry a
// consumer: info is engine/structure narration, warning
// is a caveat on the result, error is a partial failure
// (some lines/regions missing).
type WarningSeverity string

const (
	SeverityInfo    WarningSeverity = "info"
	SeverityWarning WarningSeverity = "warning"
	SeverityError   WarningSeverity = "error"
)

// Warning is one structured warning. Kind is the filter
// key: "info" for informational narration, else the
// caveat class ("language", "layout", "decode",
// "suppression", "failure", "baseline", "dictionary",
// "profile", "deskew", "structure"). Source names the
// stage that produced it ("engine", "structure", ...).
type Warning struct {
	Kind     string
	Severity WarningSeverity
	Source   string
	Text     string
}

// classifyWarning maps a warning text to its structured
// form. Classification is by known producer prefixes —
// the producers are in this package, so the prefixes are
// a contract, not a guess about foreign text.
func classifyWarning(text string) Warning {
	w := Warning{Kind: "warning", Severity: SeverityWarning, Source: "engine", Text: text}
	switch {
	case strings.HasPrefix(text, "real LSTM engine"):
		w.Kind, w.Severity, w.Source = "info", SeverityInfo, "engine"
	case strings.HasPrefix(text, "structure:"):
		w.Kind, w.Severity, w.Source = "info", SeverityInfo, "structure"
	case strings.HasPrefix(text, "RegionHints tuned"):
		w.Kind, w.Severity = "info", SeverityInfo
	case strings.Contains(text, "junk line(s) suppressed"):
		w.Kind, w.Severity = "suppression", SeverityInfo
	case strings.Contains(text, "could not be recognised"):
		w.Kind, w.Severity = "failure", SeverityError
	case strings.Contains(text, "not recognised (RegionHints Skip)"):
		w.Kind, w.Severity = "suppression", SeverityInfo
	case strings.HasPrefix(text, "no ink lines found"):
		w.Kind, w.Source = "layout", "layout"
	case strings.HasPrefix(text, "tompouce nonsense baseline"):
		w.Kind, w.Source = "baseline", "baseline"
	case strings.HasPrefix(text, "language not detected"),
		strings.HasPrefix(text, "no ") && strings.Contains(text, "model"):
		w.Kind, w.Source = "language", "language"
	case strings.Contains(text, "dictionary"):
		w.Kind, w.Severity, w.Source = "dictionary", SeverityInfo, "dictionary"
	case strings.Contains(text, "deskew") || strings.Contains(text, "skew"):
		w.Kind, w.Severity, w.Source = "deskew", SeverityInfo, "deskew"
	case strings.Contains(text, "template") || strings.Contains(text, "profile") ||
		strings.Contains(text, "glyph") || strings.Contains(text, "sitelen") ||
		strings.Contains(text, "union recogniser"):
		w.Kind, w.Source = "profile", "profile"
	}
	return w
}

// syncWarningDetails makes WarningDetails agree with
// Warnings: same length, same texts, same order.
func (p *Page) syncWarningDetails() {
	if len(p.WarningDetails) == len(p.Warnings) {
		same := true
		for i := range p.Warnings {
			if p.WarningDetails[i].Text != p.Warnings[i] {
				same = false
				break
			}
		}
		if same {
			return
		}
	}
	p.WarningDetails = make([]Warning, len(p.Warnings))
	for i, text := range p.Warnings {
		p.WarningDetails[i] = classifyWarning(text)
	}
}
