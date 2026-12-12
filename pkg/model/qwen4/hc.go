package qwen4

import (
	"math"

	"github.com/magomedcoder/gogguf/pkg/compute"
	"github.com/magomedcoder/gogguf/pkg/exec/dispatch"
)

type hcMix struct {
	mixed  []float32 // [embd]
	inject []float32 // [hc]
}

func sigmoid(x float32) float32 {
	return 1 / (1 + float32(math.Exp(float64(-x))))
}

func softplus(x float32) float32 {
	// log(1+exp(x)) stable
	if x > 20 {
		return x
	}

	return float32(math.Log1p(math.Exp(float64(x))))
}

// groupedRMSNorm: RMS over each stream's embd, scale with gamma laid out flat [hc*embd].
// Converter folds gamma as (1+w); GGUF stores the folded weights.
func (m *Model) groupedRMSNormInto(dst []float32, streams [][]float32, gammaName string) error {
	gamma, err := m.weights.Floats(gammaName)
	if err != nil {
		return err
	}

	emb := m.cfg.EmbeddingDim
	hc := m.cfg.HCCount
	eps := m.cfg.RMSNormEps
	if len(gamma) < hc*emb {
		return errShort(gammaName, len(gamma), hc*emb)
	}

	for s := range hc {
		off := s * emb
		if err := compute.RMSNormInto(dst[off:off+emb], streams[s], gamma[off:off+emb], eps); err != nil {
			return err
		}
	}

	return nil
}

func errShort(name string, got, want int) error {
	return &lenError{
		name: name,
		got:  got,
		want: want,
	}
}

type lenError struct {
	name      string
	got, want int
}

func (e *lenError) Error() string {
	return "qwen4: " + e.name + " short"
}

func (m *Model) matmul(name string, rows, cols int, x, out []float32) error {
	if m.dev != nil && m.ngl > 0 {
		if err := dispatch.MatMulGPUInto(m.dev, m.weights, name, rows, cols, x, out); err == nil {
			return nil
		}
	}

	return dispatch.MatMulRawInto(m.weights, name, rows, cols, x, out)
}

// buildHCMix collapses HC residual streams into a mixed embd vector + inject gates.
func (m *Model) buildHCMix(streams [][]float32, t hcTensors, withInject bool) (hcMix, error) {
	cfg := m.cfg
	emb := cfg.EmbeddingDim
	hc := cfg.HCCount
	hcDim := cfg.HCDim()
	lr := cfg.HCLowRank
	s := &m.scratch

	if err := m.groupedRMSNormInto(s.xn, streams, t.norm); err != nil {
		return hcMix{}, err
	}

	var lo []float32
	var inject []float32
	scale := 1 / float32(hc)

	if t.downInject != "" {
		// merged [lr+hc, hc_dim]
		outRows := lr + hc
		tmp := make([]float32, outRows)
		if err := m.matmul(t.downInject, outRows, hcDim, s.xn[:hcDim], tmp); err != nil {
			return hcMix{}, err
		}

		for i := range tmp {
			tmp[i] *= scale
		}

		lo = tmp[:lr]
		inject = tmp[lr:]
	} else {
		if err := m.matmul(t.down, lr, hcDim, s.xn[:hcDim], s.lo[:lr]); err != nil {
			return hcMix{}, err
		}

		for i := range lr {
			s.lo[i] *= scale
		}

		lo = s.lo[:lr]
		if withInject && t.inject != "" {
			if err := m.matmul(t.inject, hc, hcDim, s.xn[:hcDim], s.inject[:hc]); err != nil {
				return hcMix{}, err
			}

			for i := range hc {
				s.inject[i] *= scale
			}

			inject = s.inject[:hc]
		}
	}

	for i := range lo {
		lo[i] = compute.SiLU(lo[i])
	}

	if err := m.matmul(t.up, hcDim, lr, lo, s.gate[:hcDim]); err != nil {
		return hcMix{}, err
	}

	// gated = xn * sigmoid(gate); mean over streams
	clear(s.mixed)
	for stream := range hc {
		base := stream * emb
		for j := range emb {
			g := sigmoid(s.gate[base+j])
			s.mixed[j] += s.xn[base+j] * g
		}
	}

	for j := range emb {
		s.mixed[j] *= scale
	}

	out := hcMix{mixed: append([]float32(nil), s.mixed...), inject: nil}
	if withInject {
		out.inject = append([]float32(nil), inject...)
	}

	return out, nil
}

func (m *Model) hcCombine(streams [][]float32, block, inject []float32) {
	hc := m.cfg.HCCount
	emb := m.cfg.EmbeddingDim
	for s := range hc {
		w := 2 * sigmoid(inject[s])
		for j := range emb {
			streams[s][j] += block[j] * w
		}
	}
}

// headHCMix is the final mixer without inject (acts as output norm).
func (m *Model) headHCMix(streams [][]float32, norm, down, up string) ([]float32, error) {
	mix, err := m.buildHCMix(streams, hcTensors{norm: norm, down: down, up: up}, false)
	if err != nil {
		return nil, err
	}

	return mix.mixed, nil
}
