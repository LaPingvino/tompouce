package tompouce

import (
	"context"
	"math"
	"strings"
	"testing"
)

// Posterior lattice opt-in: nil by default, top-k arcs per
// timestep when asked, reading unchanged, greedy stays greedy
// (lattice alone engages no beam/dictionary), arc rows are
// posteriors (sorted, in [0,1], top-1 path collapses to a
// reading close to the decoded text).
func TestPosteriorLatticeOptIn(t *testing.T) {
	o, img := engOCR(t)
	o.NoAutoDictionary = true
	plain, err := o.Read(context.Background(), img, &Options{Region: beamRegion})
	if err != nil {
		t.Fatal(err)
	}
	if plain.Lines()[0].Lattice != nil {
		t.Fatalf("lattice present without opt-in")
	}
	page, err := o.Read(context.Background(), img, &Options{Region: beamRegion, Lattice: 5})
	if err != nil {
		t.Fatal(err)
	}
	if page.Text() != plain.Text() {
		t.Errorf("lattice changed reading: %q vs %q", page.Text(), plain.Text())
	}
	if !strings.Contains(strings.Join(page.Warnings, " "), "posterior lattice top-5") {
		t.Errorf("warnings do not name lattice: %v", page.Warnings)
	}
	if !strings.Contains(strings.Join(page.Warnings, " "), "greedy") {
		t.Errorf("lattice alone must stay greedy: %v", page.Warnings)
	}
	steps := page.Lines()[0].Lattice
	if len(steps) < 50 {
		t.Fatalf("lattice steps = %d, want a line's worth of timesteps", len(steps))
	}
	// Top-1 path, repeats collapsed, blanks dropped: the
	// greedy reading's skeleton (space arcs become spaces).
	var path strings.Builder
	prev := ""
	blankSteps, spaceArcs := 0, 0
	for i, st := range steps {
		if len(st.Arcs) == 0 || len(st.Arcs) > 5 {
			t.Fatalf("step %d arcs = %d", i, len(st.Arcs))
		}
		if st.Box.Empty() || !st.Box.In(img.Bounds()) {
			t.Fatalf("step %d box %v outside page", i, st.Box)
		}
		if i > 0 && st.Box.Min.X < steps[i-1].Box.Min.X {
			t.Fatalf("step boxes not left-to-right at %d", i)
		}
		sum := 0.0
		for j, a := range st.Arcs {
			if a.Probability < 0 || a.Probability > 1 {
				t.Fatalf("arc probability %v", a.Probability)
			}
			if j > 0 && st.Arcs[j-1].Probability < a.Probability {
				t.Fatalf("arcs not sorted at step %d", i)
			}
			sum += a.Probability
			if a.Space {
				spaceArcs++
			}
		}
		if sum > 1+1e-9 {
			t.Fatalf("step %d top-k mass %v > 1", i, sum)
		}
		top := st.Arcs[0]
		if top.Blank {
			blankSteps++
			prev = ""
			continue
		}
		if top.Text == prev {
			continue
		}
		prev = top.Text
		path.WriteString(top.Text)
	}
	if blankSteps == 0 || spaceArcs == 0 {
		t.Errorf("blank steps %d, space arcs %d; both must occur on a real line", blankSteps, spaceArcs)
	}
	got := strings.Join(strings.Fields(path.String()), " ")
	want := strings.Join(strings.Fields(plain.Text()), " ")
	if got != want {
		t.Errorf("top-1 lattice path %q, want greedy reading %q", got, want)
	}
	// Full-row lattice sums to 1 per step (specials folded).
	full, err := o.Read(context.Background(), img, &Options{Region: beamRegion, Lattice: 1000})
	if err != nil {
		t.Fatal(err)
	}
	for i, st := range full.Lines()[0].Lattice {
		sum := 0.0
		for _, a := range st.Arcs {
			sum += a.Probability
		}
		if math.Abs(sum-1) > 1e-6 {
			t.Fatalf("full step %d mass %v, want 1", i, sum)
		}
	}
	if _, err := o.Read(context.Background(), img, &Options{Lattice: -1}); err == nil {
		t.Errorf("negative lattice accepted")
	}
}
