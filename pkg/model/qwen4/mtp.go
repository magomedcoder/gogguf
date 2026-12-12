package qwen4

import (
	"fmt"

	"github.com/magomedcoder/gogguf/pkg/compute"
)

// ForwardMTP runs the optional next-token prediction draft head (H5).
// hiddenHC is the flat [hc*embd] residual before the final trunk mixer.
func (m *Model) ForwardMTP(tokenID int, hiddenHC []float32, pos int) ([]float32, error) {
	if !m.mtpEnabled || m.cfg.NextNLayers <= 0 {
		return nil, fmt.Errorf("qwen4: MTP disabled or absent")
	}

	il := m.cfg.NumLayers
	if il >= len(m.layers) {
		return nil, fmt.Errorf("qwen4: MTP layer missing")
	}

	lt := m.layers[il]
	cfg := m.cfg
	emb := cfg.EmbeddingDim
	hc := cfg.HCCount
	hcDim := cfg.HCDim()

	if len(hiddenHC) < hcDim {
		return nil, fmt.Errorf("qwen4: MTP hidden short")
	}

	tok := m.scratch.h[:emb]
	if err := m.embedNamed("token_embd.weight", tok, emb, tokenID); err != nil {
		return nil, err
	}

	enorm, err := m.weights.Floats(lt.nextn.enorm)
	if err != nil {
		return nil, err
	}
	hnorm, err := m.weights.Floats(lt.nextn.hnorm)
	if err != nil {
		return nil, err
	}

	eN := make([]float32, emb)
	if err := compute.RMSNormInto(eN, tok, enorm, cfg.RMSNormEps); err != nil {
		return nil, err
	}
	hN := make([]float32, hcDim)
	if err := compute.RMSNormInto(hN, hiddenHC[:hcDim], hnorm, cfg.RMSNormEps); err != nil {
		return nil, err
	}

	// per stream: concat(e_norm, h_norm_stream) -> eh_proj
	streams := make([][]float32, hc)
	for s := range hc {
		in := make([]float32, 2*emb)
		copy(in[:emb], eN)
		copy(in[emb:], hN[s*emb:(s+1)*emb])
		out := make([]float32, emb)
		if err := m.matmul(lt.nextn.ehProj, emb, 2*emb, in, out); err != nil {
			return nil, err
		}

		streams[s] = out
	}

	attnMix, err := m.buildHCMix(streams, lt.hcAttn, true)
	if err != nil {
		return nil, err
	}

	block, err := m.forwardQSA(il, lt, attnMix.mixed, pos)
	if err != nil {
		return nil, err
	}
	m.hcCombine(streams, block, attnMix.inject)

	ffnMix, err := m.buildHCMix(streams, lt.hcFFN, true)
	if err != nil {
		return nil, err
	}

	ffnOut, err := m.forwardMoEGPU(lt, il, ffnMix.mixed)
	if err != nil {
		return nil, err
	}
	m.hcCombine(streams, ffnOut, ffnMix.inject)

	hidden, err := m.headHCMix(streams, lt.nextn.hcHeadNorm, lt.nextn.hcHeadDown, lt.nextn.hcHeadUp)
	if err != nil {
		return nil, err
	}

	logits := make([]float32, cfg.VocabSize)
	if err := m.matmul(m.head.lmHead, cfg.VocabSize, emb, hidden, logits); err != nil {
		return nil, err
	}

	return logits, nil
}
