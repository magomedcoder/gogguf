// Package profile collects wall-clock timings for inference ops (CPU/GPU).
// Enable only for diagnosis: overhead is small but not zero.
package profile

import (
	"fmt"
	"io"
	"runtime"
	"sort"
	"strings"
	"sync/atomic"
	"text/tabwriter"
	"time"
)

// Op is a coarse forward-pass category.
type Op int

const (
	OpEmbed Op = iota
	OpNorm
	OpMatMul
	OpRoPE
	OpAttn
	OpFFN
	OpLogits
	OpSync
	OpLayerGPU // fused residency / whole-layer device path
	OpOther
	numOps
)

var opNames = [...]string{
	OpEmbed:    "embed",
	OpNorm:     "norm",
	OpMatMul:   "matmul",
	OpRoPE:     "rope",
	OpAttn:     "attn",
	OpFFN:      "ffn",
	OpLogits:   "logits",
	OpSync:     "sync",
	OpLayerGPU: "layer_gpu",
	OpOther:    "other",
}

func (o Op) String() string {
	if o >= 0 && int(o) < len(opNames) {
		return opNames[o]
	}
	return fmt.Sprintf("op(%d)", o)
}

// Phase separates prefill vs decode accounting when the caller tags it.
type Phase int

const (
	PhaseTotal Phase = iota
	PhasePrefill
	PhaseDecode
	numPhases
)

// Collector accumulates nanoseconds and call counts. Safe for concurrent Add.
type Collector struct {
	enabled atomic.Bool
	ns      [numPhases][numOps]atomic.Int64
	n       [numPhases][numOps]atomic.Int64
	layerNs []atomic.Int64 // optional; sized by EnsureLayers
	phase   atomic.Int32   // current PhasePrefill/PhaseDecode (also always added to PhaseTotal)
}

// New returns a disabled collector; call Enable(true) before measuring.
func New() *Collector {
	return &Collector{}
}

// Enable turns timing on/off without reallocating.
func (c *Collector) Enable(on bool) {
	if c == nil {
		return
	}
	c.enabled.Store(on)
}

// Enabled reports whether timing is active.
func (c *Collector) Enabled() bool {
	return c != nil && c.enabled.Load()
}

// SetPhase tags subsequent Add/Time to Prefill or Decode (and always Total).
func (c *Collector) SetPhase(p Phase) {
	if c == nil {
		return
	}
	c.phase.Store(int32(p))
}

// EnsureLayers allocates per-layer slots (0..n-1).
func (c *Collector) EnsureLayers(n int) {
	if c == nil || n <= 0 {
		return
	}
	if len(c.layerNs) >= n {
		return
	}
	c.layerNs = make([]atomic.Int64, n)
}

// Reset clears all counters (keeps layer slot capacity).
func (c *Collector) Reset() {
	if c == nil {
		return
	}
	for p := range numPhases {
		for o := range numOps {
			c.ns[p][o].Store(0)
			c.n[p][o].Store(0)
		}
	}
	for i := range c.layerNs {
		c.layerNs[i].Store(0)
	}
}

// Add records duration for an op.
func (c *Collector) Add(op Op, d time.Duration) {
	if c == nil || !c.enabled.Load() || d <= 0 {
		return
	}
	ns := d.Nanoseconds()
	c.ns[PhaseTotal][op].Add(ns)
	c.n[PhaseTotal][op].Add(1)
	ph := Phase(c.phase.Load())
	if ph == PhasePrefill || ph == PhaseDecode {
		c.ns[ph][op].Add(ns)
		c.n[ph][op].Add(1)
	}
}

// AddLayer records wall time for one transformer layer index.
func (c *Collector) AddLayer(layer int, d time.Duration) {
	if c == nil || !c.enabled.Load() || d <= 0 || layer < 0 || layer >= len(c.layerNs) {
		return
	}
	c.layerNs[layer].Add(d.Nanoseconds())
}

// Time returns a stop func for defer: defer prof.Time(OpMatMul)()
func (c *Collector) Time(op Op) func() {
	if c == nil || !c.enabled.Load() {
		return func() {}
	}
	t0 := time.Now()
	return func() { c.Add(op, time.Since(t0)) }
}

// TimeLayer returns a stop func for defer around a whole layer.
func (c *Collector) TimeLayer(layer int) func() {
	if c == nil || !c.enabled.Load() {
		return func() {}
	}
	t0 := time.Now()
	return func() { c.AddLayer(layer, time.Since(t0)) }
}

// Row is one line in a report.
type Row struct {
	Op      string  `json:"op"`
	Calls   int64   `json:"calls"`
	TotalMS float64 `json:"total_ms"`
	Pct     float64 `json:"pct"`
	UsPer   float64 `json:"us_per_call"`
}

// LayerRow is per-layer wall time.
type LayerRow struct {
	Layer   int     `json:"layer"`
	TotalMS float64 `json:"total_ms"`
	Pct     float64 `json:"pct"`
}

// Meta is run context printed with the report.
type Meta struct {
	GOMAXPROCS int    `json:"gomaxprocs"`
	NumCPU     int    `json:"num_cpu"`
	NGL        int    `json:"ngl,omitempty"`
	NBatch     int    `json:"n_batch,omitempty"`
	Note       string `json:"note,omitempty"`
}

// Report is a snapshot suitable for JSON or text.
type Report struct {
	Meta    Meta       `json:"meta"`
	Total   []Row      `json:"total"`
	Prefill []Row      `json:"prefill,omitempty"`
	Decode  []Row      `json:"decode,omitempty"`
	Layers  []LayerRow `json:"layers,omitempty"`
	TotalMS float64    `json:"total_ms"`
}

// Snapshot builds a report. phaseFilter: PhaseTotal includes all; Prefill/Decode only that bucket.
func (c *Collector) Snapshot(meta Meta) Report {
	if c == nil {
		return Report{Meta: meta}
	}
	if meta.GOMAXPROCS == 0 {
		meta.GOMAXPROCS = runtime.GOMAXPROCS(0)
	}
	if meta.NumCPU == 0 {
		meta.NumCPU = runtime.NumCPU()
	}
	if meta.Note == "" {
		meta.Note = "100% CPU across cores is expected: ParallelForRows saturates GOMAXPROCS during quant GEMV (usually ~90%+ of wall time)."
	}

	rep := Report{Meta: meta}
	rep.Total, rep.TotalMS = c.phaseRows(PhaseTotal)
	rep.Prefill, _ = c.phaseRows(PhasePrefill)
	rep.Decode, _ = c.phaseRows(PhaseDecode)

	var layerSum float64
	for i := range c.layerNs {
		ms := float64(c.layerNs[i].Load()) / 1e6
		if ms <= 0 {
			continue
		}
		layerSum += ms
		rep.Layers = append(rep.Layers, LayerRow{Layer: i, TotalMS: round2(ms)})
	}
	if layerSum > 0 {
		for i := range rep.Layers {
			rep.Layers[i].Pct = round2(100 * rep.Layers[i].TotalMS / layerSum)
		}
		sort.Slice(rep.Layers, func(i, j int) bool {
			return rep.Layers[i].TotalMS > rep.Layers[j].TotalMS
		})
	}
	return rep
}

func (c *Collector) phaseRows(ph Phase) ([]Row, float64) {
	var totalNS int64
	for o := range numOps {
		totalNS += c.ns[ph][o].Load()
	}
	if totalNS == 0 {
		return nil, 0
	}
	totalMS := float64(totalNS) / 1e6
	rows := make([]Row, 0, numOps)
	for o := range numOps {
		ns := c.ns[ph][o].Load()
		n := c.n[ph][o].Load()
		if ns == 0 && n == 0 {
			continue
		}
		ms := float64(ns) / 1e6
		us := 0.0
		if n > 0 {
			us = float64(ns) / float64(n) / 1e3
		}
		rows = append(rows, Row{
			Op:      Op(o).String(),
			Calls:   n,
			TotalMS: round2(ms),
			Pct:     round2(100 * ms / totalMS),
			UsPer:   round2(us),
		})
	}
	sort.Slice(rows, func(i, j int) bool { return rows[i].TotalMS > rows[j].TotalMS })
	return rows, round2(totalMS)
}

// WriteText prints a human-readable breakdown.
func (r Report) WriteText(w io.Writer) error {
	fmt.Fprintf(w, "Profile  GOMAXPROCS=%d  NumCPU=%d", r.Meta.GOMAXPROCS, r.Meta.NumCPU)
	if r.Meta.NGL != 0 {
		fmt.Fprintf(w, "  ngl=%d", r.Meta.NGL)
	}
	if r.Meta.NBatch != 0 {
		fmt.Fprintf(w, "  n_batch=%d", r.Meta.NBatch)
	}
	fmt.Fprintln(w)
	if r.Meta.Note != "" {
		fmt.Fprintf(w, "Note: %s\n", r.Meta.Note)
	}
	fmt.Fprintf(w, "Accounted wall (sum of ops): %.1f ms\n", r.TotalMS)

	if err := writeRows(w, "TOTAL", r.Total); err != nil {
		return err
	}
	if len(r.Prefill) > 0 {
		if err := writeRows(w, "PREFILL", r.Prefill); err != nil {
			return err
		}
	}
	if len(r.Decode) > 0 {
		if err := writeRows(w, "DECODE", r.Decode); err != nil {
			return err
		}
	}
	if len(r.Layers) > 0 {
		fmt.Fprintln(w, "\nTOP LAYERS (by wall ms)")
		tw := tabwriter.NewWriter(w, 0, 0, 2, ' ', 0)
		fmt.Fprintln(tw, "layer\tms\tpct")
		limit := min(10, len(r.Layers))
		for i := range limit {
			lr := r.Layers[i]
			fmt.Fprintf(tw, "%d\t%.1f\t%.1f%%\n", lr.Layer, lr.TotalMS, lr.Pct)
		}
		_ = tw.Flush()
		if len(r.Layers) > limit {
			fmt.Fprintf(w, "... %d more layers\n", len(r.Layers)-limit)
		}
	}
	return nil
}

func writeRows(w io.Writer, title string, rows []Row) error {
	fmt.Fprintf(w, "\n%s\n", title)
	tw := tabwriter.NewWriter(w, 0, 0, 2, ' ', 0)
	fmt.Fprintln(tw, "op\tcalls\tms\tpct\tus/call")
	for _, r := range rows {
		fmt.Fprintf(tw, "%s\t%d\t%.1f\t%.1f%%\t%.1f\n", r.Op, r.Calls, r.TotalMS, r.Pct, r.UsPer)
	}
	return tw.Flush()
}

func round2(v float64) float64 {
	return float64(int(v*100+0.5)) / 100
}

// FormatHints returns short tips when matmul dominates (llama.cpp gap).
func (r Report) FormatHints() string {
	var b strings.Builder
	for _, row := range r.Total {
		if row.Op == "matmul" && row.Pct >= 70 {
			b.WriteString("- matmul ≥70%: gap vs llama.cpp is mostly quant GEMV/GEMM kernels (AVX-512/VNNI, pack+SIMD batch), not glue.\n")
		}
		
		if row.Op == "layer_gpu" && row.Pct >= 70 {
			b.WriteString("- layer_gpu ≥70%: wall time is fused device layers; compare Nsight / llama-bench tg, check sync and occupancy.\n")
		}

		if row.Op == "sync" && row.Pct >= 10 {
			b.WriteString("- sync ≥10%: host<->device copies or GPU idle waits; cut PCIe / keep residency.\n")
		}

		if row.Op == "attn" && row.Pct >= 15 {
			b.WriteString("- attn ≥15%: growing with context; QK SIMD / flash path matters more as seqLen rises.\n")
		}
	}
	
	return b.String()
}
