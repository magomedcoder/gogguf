package qwen4

import (
	"encoding/binary"
	"fmt"
	"math"

	"github.com/magomedcoder/gogguf/pkg/compute"
	"github.com/magomedcoder/gogguf/pkg/dtype"
	"github.com/magomedcoder/gogguf/pkg/exec/dispatch"
	"github.com/magomedcoder/gogguf/pkg/quant"
)

// embedNamed gathers one row from a (possibly huge) 2D weight without materializing the table.
func (m *Model) embedNamed(name string, dst []float32, dim, row int) error {
	raw, err := m.weights.Raw(name)
	if err != nil {
		return err
	}

	info, err := m.weights.Info(name)
	if err != nil {
		return err
	}

	switch info.Type {
	case dtype.F32:
		off := row * dim * 4
		if off+dim*4 > len(raw) {
			return fmt.Errorf("qwen4: %s row %d OOB", name, row)
		}

		for i := range dim {
			dst[i] = math.Float32frombits(binary.LittleEndian.Uint32(raw[off+i*4:]))
		}

		return nil
	case dtype.F16:
		off := row * dim * 2
		if off+dim*2 > len(raw) {
			return fmt.Errorf("qwen4: %s row %d OOB", name, row)
		}

		for i := range dim {
			dst[i] = quant.FP16ToFP32(binary.LittleEndian.Uint16(raw[off+i*2:]))
		}

		return nil
	case dtype.BF16:
		off := row * dim * 2
		if off+dim*2 > len(raw) {
			return fmt.Errorf("qwen4: %s row %d OOB", name, row)
		}

		for i := range dim {
			dst[i] = quant.BF16ToFP32(binary.LittleEndian.Uint16(raw[off+i*2:]))
		}

		return nil
	default:
		return dispatch.EmbeddingTypedInto(info.Type, dst, raw, dim, row, m.weights, name)
	}
}

func (m *Model) pleHashRows(tokenID int) []int {
	cfg := m.cfg
	nHeads := cfg.PLENumHeads()
	eos := cfg.PLEEosTokenID
	nGram := cfg.PLENgramSize
	per := cfg.PLEHeadsPerNgram

	ctx := make([]int, nGram)
	ctx[0] = tokenID
	cut := false
	toks := m.cache.pleTokens
	for step := 1; step < nGram; step++ {
		idx := len(toks) - step
		t := eos
		if !cut && idx >= 0 {
			t = toks[idx]
			if t == eos {
				cut = true
				t = eos
			}
		} else {
			cut = true
		}

		ctx[step] = t
	}

	rows := make([]int, nHeads)
	for n := 2; n <= nGram; n++ {
		mixed := uint64(ctx[0]) * cfg.PLELayerMultipliers[0]
		for j := 1; j < n; j++ {
			mixed ^= uint64(ctx[j]) * cfg.PLELayerMultipliers[j]
		}

		base := (n - 2) * per
		for g := range per {
			h := base + g
			rows[h] = int(mixed%cfg.PLEHeadVocabSizes[h] + cfg.PLEHeadOffsets[h])
		}
	}

	return rows
}

// applyPLE injects PLE into HC residual streams (before attn HC mix).
func (m *Model) applyPLE(layer int, lt layerTensors, streams [][]float32, tokenID int) error {
	cfg := m.cfg
	emb := cfg.EmbeddingDim
	hc := cfg.HCCount
	hcDim := cfg.HCDim()
	nHeads := cfg.PLENumHeads()
	headDim := cfg.PLEHeadDim
	s := &m.scratch

	rows := m.pleHashRows(tokenID)
	scale := float32(1)
	if m.head.pleScale != "" {
		sc, err := m.weights.Floats(m.head.pleScale)
		if err != nil {
			return err
		}

		if len(sc) > 0 {
			scale = sc[0]
		}
	}
	for h, row := range rows {
		dst := s.pleEmb[h*headDim : (h+1)*headDim]
		if err := m.embedNamed(m.head.pleTable, dst, headDim, row); err != nil {
			return err
		}

		if scale != 1 {
			for i := range dst {
				dst[i] *= scale
			}
		}
	}

	if err := m.matmul(lt.ple.key, hcDim, nHeads*headDim, s.pleEmb[:nHeads*headDim], s.pleKey[:hcDim]); err != nil {
		return err
	}

	if err := m.matmul(lt.ple.value, emb, nHeads*headDim, s.pleEmb[:nHeads*headDim], s.pleVal[:emb]); err != nil {
		return err
	}

	keyNorm, err := m.weights.Floats(lt.ple.normKey)
	if err != nil {
		return err
	}

	queryNorm, err := m.weights.Floats(lt.ple.normQuery)
	if err != nil {
		return err
	}

	convNorm, err := m.weights.Floats(lt.ple.normConv)
	if err != nil {
		return err
	}

	keyN := make([]float32, hcDim)
	queryN := make([]float32, hcDim)
	for stream := range hc {
		off := stream * emb
		if err := compute.RMSNormInto(keyN[off:off+emb], s.pleKey[off:off+emb], keyNorm[off:off+emb], cfg.RMSNormEps); err != nil {
			return err
		}

		if err := compute.RMSNormInto(queryN[off:off+emb], streams[stream], queryNorm[off:off+emb], cfg.RMSNormEps); err != nil {
			return err
		}
	}

	gated := make([][]float32, hc)
	for stream := range hc {
		off := stream * emb
		dot := float32(0)
		for j := range emb {
			dot += keyN[off+j] * queryN[off+j]
		}

		dot *= float32(1 / math.Sqrt(float64(emb)))
		mag := float32(math.Sqrt(math.Max(math.Abs(float64(dot)), 1e-6)))
		signed := mag
		if dot < 0 {
			signed = -mag
		}

		g := sigmoid(signed)
		gated[stream] = make([]float32, emb)
		for j := range emb {
			gated[stream][j] = s.pleVal[j] * g
		}
	}

	flat := s.pleWork[:hcDim]
	for stream := range hc {
		copy(flat[stream*emb:(stream+1)*emb], gated[stream])
	}

	normed := make([]float32, hcDim)
	for stream := range hc {
		off := stream * emb
		if err := compute.RMSNormInto(normed[off:off+emb], flat[off:off+emb], convNorm[off:off+emb], cfg.RMSNormEps); err != nil {
			return err
		}
	}

	convW, err := m.weights.Floats(lt.ple.conv1d)
	if err != nil {
		return err
	}

	kern := cfg.PLEConvKernel
	dil := cfg.PLENgramSize
	histN := (kern - 1) * dil
	hist := m.cache.pleConv

	convOut := make([]float32, hcDim)
	for c := range hcDim {
		sum := float32(0)
		for k := range kern {
			lag := (kern - 1 - k) * dil
			var xv float32
			if lag == 0 {
				xv = normed[c]
			} else {
				hi := histN - lag
				if hi >= 0 && hi < histN {
					xv = hist[hi*hcDim+c]
				}
			}

			sum += convW[k*hcDim+c] * xv
		}

		convOut[c] = compute.SiLU(sum)
	}

	if histN > 0 {
		copy(hist, hist[hcDim:])
		copy(hist[(histN-1)*hcDim:], normed)
	}

	for stream := range hc {
		off := stream * emb
		for j := range emb {
			streams[stream][j] += gated[stream][j] + convOut[off+j]
		}
	}
	_ = layer

	return nil
}
