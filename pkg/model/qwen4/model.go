package qwen4

import (
	"fmt"

	"github.com/magomedcoder/gogguf/pkg/device"
	"github.com/magomedcoder/gogguf/pkg/dtype"
	"github.com/magomedcoder/gogguf/pkg/exec/dispatch"
	"github.com/magomedcoder/gogguf/pkg/exec/gpuresid"
	"github.com/magomedcoder/gogguf/pkg/weights"
)

// Model is the qwen4exp transformer
type Model struct {
	cfg     Config
	weights *weights.Store
	cache   *Cache
	scratch scratch
	layers  []layerTensors
	head    headTensors

	dev       device.Backend
	ngl       int
	gpuMaxSeq int
	nBatch    int

	fused      *gpuresid.Runner
	moeGPU     bool
	layerQuant []dtype.DType

	mtpEnabled bool
	lastHC     []float32 // flat [hc*embd] before head mixer (MTP)
	vision     *VisionAdapter
}

// Load creates a qwen4exp model from weights
func Load(w *weights.Store, g device.Backend, ngl, gpuMaxSeq, nBatch int) (*Model, error) {
	cfg, err := ParseConfig(w.Reader())
	if err != nil {
		return nil, err
	}

	if ngl > cfg.NumLayers {
		ngl = cfg.NumLayers
	}

	if nBatch < 1 {
		nBatch = 1
	}

	if nBatch > 512 {
		nBatch = 512
	}

	layers, err := loadLayerTensors(w, cfg)
	if err != nil {
		return nil, err
	}

	head, err := loadHeadTensors(w, cfg)
	if err != nil {
		return nil, err
	}

	m := &Model{
		cfg:       cfg,
		weights:   w,
		cache:     NewCache(cfg),
		scratch:   newScratch(cfg),
		layers:    layers,
		head:      head,
		dev:       g,
		ngl:       ngl,
		gpuMaxSeq: gpuMaxSeq,
		nBatch:    nBatch,
		lastHC:    make([]float32, cfg.HCDim()),
	}
	m.initGPU()

	return m, nil
}

// Config returns hyperparameters
func (m *Model) Config() Config {
	return m.cfg
}

// EmbeddingDim implements model.Model
func (m *Model) EmbeddingDim() int {
	return m.cfg.EmbeddingDim
}

// PrefillBatchSize reports chunk size for prefill
func (m *Model) PrefillBatchSize() int {
	return m.nBatch
}

// ResetCache clears GDN/QSA/PLE state
func (m *Model) ResetCache() {
	m.cache.Reset()
}

// Close releases GPU resources if any
func (m *Model) Close() error {
	if m.vision != nil {
		_ = m.vision.Close()
		m.vision = nil
	}

	if m.dev == nil {
		return nil
	}

	err := m.dev.Close()
	m.dev = nil

	return err
}

// HasMTP reports whether the GGUF includes a nextn block
func (m *Model) HasMTP() bool {
	return m.cfg.NextNLayers > 0
}

// SetMTPEnabled toggles optional MTP draft path
func (m *Model) SetMTPEnabled(on bool) {
	m.mtpEnabled = on && m.cfg.NextNLayers > 0
}

// MTPEnabled reports draft path state
func (m *Model) MTPEnabled() bool {
	return m.mtpEnabled
}

// LastHCFlat returns the last trunk HC residual (for MTP / debug)
func (m *Model) LastHCFlat() []float32 {
	return m.lastHC
}

// Forward runs the trunk forward for tokenIDs starting at startPos; returns last-token logits
func (m *Model) Forward(tokenIDs []int, startPos int) ([]float32, error) {
	if len(tokenIDs) == 0 {
		return nil, fmt.Errorf("qwen4: empty input")
	}

	if startPos == 0 {
		m.cache.Reset()
	}

	if m.nBatch > 1 && len(tokenIDs) > 1 {
		return m.forwardPrefillChunks(tokenIDs, startPos)
	}

	var logits []float32
	var err error
	for i, tok := range tokenIDs {
		logits, err = m.forwardToken(tok, startPos+i)
		if err != nil {
			return nil, err
		}
	}

	return logits, nil
}

// ForwardEmbeddings runs the trunk on precomputed token embeddings (visual tokens); model.VisualPrefill.
func (m *Model) ForwardEmbeddings(embs [][]float32, startPos int) ([]float32, error) {
	if len(embs) == 0 {
		return nil, fmt.Errorf("qwen4: empty embeddings")
	}

	if startPos == 0 {
		m.cache.Reset()
	}

	var logits []float32
	var err error
	for i, emb := range embs {
		if len(emb) != m.cfg.EmbeddingDim {
			return nil, fmt.Errorf("qwen4: emb[%d] dim %d != %d", i, len(emb), m.cfg.EmbeddingDim)
		}
		logits, err = m.forwardEmbToken(emb, startPos+i)
		if err != nil {
			return nil, err
		}
	}

	return logits, nil
}

// Embed returns last-token mixed hidden (HC head mixer output) and clears cache
func (m *Model) Embed(tokenIDs []int) ([]float32, error) {
	defer m.ResetCache()
	if len(tokenIDs) == 0 {
		return nil, fmt.Errorf("qwen4: empty input")
	}

	m.cache.Reset()
	var hidden []float32
	var err error
	for i, tok := range tokenIDs {
		hidden, err = m.forwardTokenHidden(tok, i)
		if err != nil {
			return nil, err
		}
	}

	return hidden, nil
}

func (m *Model) forwardToken(tokenID, pos int) ([]float32, error) {
	hidden, err := m.forwardTokenHidden(tokenID, pos)
	if err != nil {
		return nil, err
	}

	logits := make([]float32, m.cfg.VocabSize)
	if err := m.matmul(m.head.lmHead, m.cfg.VocabSize, m.cfg.EmbeddingDim, hidden, logits); err != nil {
		return nil, err
	}

	m.cache.Advance()

	return logits, nil
}

func (m *Model) forwardEmbToken(emb []float32, pos int) ([]float32, error) {
	hidden, err := m.forwardHiddenFromEmb(emb, pos, -1)
	if err != nil {
		return nil, err
	}

	logits := make([]float32, m.cfg.VocabSize)
	if err := m.matmul(m.head.lmHead, m.cfg.VocabSize, m.cfg.EmbeddingDim, hidden, logits); err != nil {
		return nil, err
	}

	m.cache.Advance()

	return logits, nil
}

func (m *Model) forwardTokenHidden(tokenID, pos int) ([]float32, error) {
	emb := m.cfg.EmbeddingDim
	if err := dispatch.EmbedTokenInto(m.weights, m.scratch.h[:emb], emb, tokenID); err != nil {
		return nil, err
	}

	return m.forwardHiddenFromEmb(m.scratch.h[:emb], pos, tokenID)
}

func (m *Model) forwardHiddenFromEmb(embIn []float32, pos, tokenID int) ([]float32, error) {
	emb := m.cfg.EmbeddingDim
	hc := m.cfg.HCCount

	copy(m.scratch.h[:emb], embIn)
	for s := range hc {
		copy(m.scratch.hc[s], m.scratch.h[:emb])
	}

	for il := 0; il < m.cfg.NumLayers; il++ {
		lt := m.layers[il]
		if lt.hasPLE && tokenID >= 0 {
			if err := m.applyPLE(il, lt, m.scratch.hc, tokenID); err != nil {
				return nil, err
			}
		}

		attnMix, err := m.buildHCMix(m.scratch.hc, lt.hcAttn, true)
		if err != nil {
			return nil, err
		}

		var block []float32
		if lt.recurrent {
			block, err = m.forwardGDN(il, lt, attnMix.mixed)
		} else {
			block, err = m.forwardQSA(il, lt, attnMix.mixed, pos)
		}

		if err != nil {
			return nil, err
		}
		m.hcCombine(m.scratch.hc, block, attnMix.inject)

		ffnMix, err := m.buildHCMix(m.scratch.hc, lt.hcFFN, true)
		if err != nil {
			return nil, err
		}

		ffnOut, err := m.forwardMoEGPU(lt, il, ffnMix.mixed)
		if err != nil {
			return nil, err
		}

		m.hcCombine(m.scratch.hc, ffnOut, ffnMix.inject)
	}

	if tokenID >= 0 {
		m.cache.PushPLEToken(tokenID)
	}

	// stash HC for MTP before final mixer
	for s := range hc {
		copy(m.lastHC[s*emb:(s+1)*emb], m.scratch.hc[s])
	}

	hidden, err := m.headHCMix(m.scratch.hc, m.head.hcNorm, m.head.hcDown, m.head.hcUp)
	if err != nil {
		return nil, err
	}

	return hidden, nil
}
