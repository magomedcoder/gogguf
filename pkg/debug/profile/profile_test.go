package profile

import (
	"bytes"
	"strings"
	"testing"
	"time"
)

func TestCollectorSnapshot(t *testing.T) {
	c := New()
	c.Enable(true)
	c.SetPhase(PhasePrefill)
	c.Add(OpMatMul, 10*time.Millisecond)
	c.Add(OpAttn, 2*time.Millisecond)
	c.SetPhase(PhaseDecode)
	c.Add(OpMatMul, 8*time.Millisecond)

	rep := c.Snapshot(Meta{})
	if rep.TotalMS < 19 || rep.TotalMS > 21 {
		t.Fatalf("total_ms=%v", rep.TotalMS)
	}
	if len(rep.Total) < 2 {
		t.Fatalf("rows=%v", rep.Total)
	}
	if rep.Total[0].Op != "matmul" {
		t.Fatalf("top=%v", rep.Total[0])
	}
	if len(rep.Prefill) == 0 || len(rep.Decode) == 0 {
		t.Fatalf("phases empty: %+v", rep)
	}

	var buf bytes.Buffer
	if err := rep.WriteText(&buf); err != nil {
		t.Fatal(err)
	}
	out := buf.String()
	if !strings.Contains(out, "matmul") || !strings.Contains(out, "TOTAL") {
		t.Fatalf("text=%q", out)
	}
	hints := rep.FormatHints()
	if !strings.Contains(hints, "matmul") {
		t.Fatalf("hints=%q", hints)
	}
}

func TestTimeDisabledNoop(t *testing.T) {
	c := New()
	stop := c.Time(OpMatMul)
	stop()
	if rows, _ := c.phaseRows(PhaseTotal); len(rows) != 0 {
		t.Fatalf("expected empty, got %v", rows)
	}
}
