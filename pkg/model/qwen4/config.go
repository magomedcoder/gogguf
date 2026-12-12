package qwen4

import (
	"fmt"
	"slices"

	"github.com/magomedcoder/gogguf/pkg/format"
)

const archPrefix = "qwen4exp."

// Config holds qwen4exp hyperparameters from GGUF metadata.
type Config struct {
	ContextLength int
	EmbeddingDim  int
	NumLayers     int // trunk layers (block_count - nextn)
	NumLayersAll  int // block_count including MTP
	NextNLayers   int
	NumHeads      int
	NumKVHeads    int
	HeadDim       int
	ValueDim      int
	VocabSize     int
	RMSNormEps    float32
	RopeFreqBase  float32
	RopeDim       int
	RopeSections  [4]int

	ExpertCount       int
	ExpertUsedCount   int
	ExpertFFN         int
	ExpertSharedFFN   int
	ExpertWeightScale float32

	SSMConvKernel int
	SSMStateSize  int
	SSMGroupCount int
	SSMTimeRank   int
	SSMInnerSize  int

	FullAttnInterval int
	RecurrentLayers  []bool // per trunk+mtp layer; true = GDN
	CompressRatios   []int  // per layer; >0 on QSA

	HCCount   int
	HCLowRank int

	IndexerHeads  int
	IndexerKeyLen int
	IndexerTopK   int
	IndexerKPool  int

	PLELayers           []int
	PLENgramSize        int
	PLEHeadsPerNgram    int
	PLEConvKernel       int
	PLEEosTokenID       int
	PLEImageTokenID     int
	PLEHeadDim          int
	PLELayerMultipliers []uint64
	PLEHeadOffsets      []uint64
	PLEHeadVocabSizes   []uint64
}

// ParseConfig reads qwen4exp.* metadata.
func ParseConfig(r *format.Reader) (Config, error) {
	meta := format.PrefixedMeta{Prefix: archPrefix, MD: r.Metadata}

	ctx, err := meta.Int("context_length")
	if err != nil {
		return Config{}, err
	}

	emb, err := meta.Int("embedding_length")
	if err != nil {
		return Config{}, err
	}

	nAll, err := meta.Int("block_count")
	if err != nil {
		return Config{}, err
	}

	heads, err := meta.Int("attention.head_count")
	if err != nil {
		return Config{}, err
	}

	kvHeads, err := meta.Int("attention.head_count_kv")
	if err != nil {
		return Config{}, err
	}

	eps := meta.Float32Or("attention.layer_norm_rms_epsilon", 1e-6)
	freqBase := meta.Float32Or("rope.freq_base", 1e7)
	ropeDim := meta.IntOr("rope.dimension_count", 64)

	headDim := emb / heads
	if v, err := meta.Int("attention.key_length"); err == nil && v > 0 {
		headDim = v
	}

	valueDim := headDim
	if v, err := meta.Int("attention.value_length"); err == nil && v > 0 {
		valueDim = v
	}

	nExpert := meta.IntOr("expert_count", 0)
	nExpertUsed := meta.IntOr("expert_used_count", 0)
	expertFFN := meta.IntOr("expert_feed_forward_length", 0)
	sharedFFN := meta.IntOr("expert_shared_feed_forward_length", 0)
	wScale := meta.Float32Or("expert_weights_scale", 1)
	if wScale == 0 {
		wScale = 1
	}
	if nExpert > 0 {
		if nExpertUsed <= 0 {
			return Config{}, fmt.Errorf("qwen4: expert_used_count=%d", nExpertUsed)
		}

		if expertFFN <= 0 {
			return Config{}, fmt.Errorf("qwen4: expert_feed_forward_length=%d", expertFFN)
		}

		if sharedFFN <= 0 {
			sharedFFN = expertFFN
		}
	}

	ssmConv := meta.IntOr("ssm.conv_kernel", 0)
	ssmState := meta.IntOr("ssm.state_size", 0)
	ssmGroup := meta.IntOr("ssm.group_count", 0)
	ssmDT := meta.IntOr("ssm.time_step_rank", 0)
	ssmInner := meta.IntOr("ssm.inner_size", 0)
	for _, pair := range []struct {
		name string
		v    int
	}{
		{"ssm.conv_kernel", ssmConv},
		{"ssm.state_size", ssmState},
		{"ssm.group_count", ssmGroup},
		{"ssm.time_step_rank", ssmDT},
		{"ssm.inner_size", ssmInner},
	} {
		if pair.v <= 0 {
			return Config{}, fmt.Errorf("qwen4: %s must be > 0, got %d", pair.name, pair.v)
		}
	}

	hcCount := meta.IntOr("hyper_connection.count", 0)
	hcLR := meta.IntOr("hyper_connection.low_rank", 0)
	if hcCount <= 1 {
		return Config{}, fmt.Errorf("qwen4: hyper_connection.count must be > 1, got %d", hcCount)
	}
	if hcLR <= 0 {
		return Config{}, fmt.Errorf("qwen4: hyper_connection.low_rank=%d", hcLR)
	}

	idxHeads := meta.IntOr("attention.indexer.head_count", 0)
	idxKey := meta.IntOr("attention.indexer.key_length", 0)
	idxTopK := meta.IntOr("attention.indexer.top_k", 0)
	if idxHeads <= 0 || idxKey <= 0 || idxTopK <= 0 {
		return Config{}, fmt.Errorf("qwen4: indexer heads=%d key=%d top_k=%d", idxHeads, idxKey, idxTopK)
	}

	nextN := meta.IntOr("nextn_predict_layers", 0)
	if nextN < 0 || nextN > nAll {
		return Config{}, fmt.Errorf("qwen4: nextn_predict_layers=%d block_count=%d", nextN, nAll)
	}

	nTrunk := nAll - nextN
	if nTrunk <= 0 {
		return Config{}, fmt.Errorf("qwen4: no trunk layers (block_count=%d nextn=%d)", nAll, nextN)
	}

	fullIvl := meta.IntOr("full_attention_interval", 4)
	if fullIvl <= 0 {
		return Config{}, fmt.Errorf("qwen4: full_attention_interval=%d", fullIvl)
	}

	recurrent := make([]bool, nAll)
	if _, err := r.Metadata.Any(archPrefix + "attention.recurrent_layers"); err == nil {
		recurrent, err = metaBoolSlice(r.Metadata, archPrefix+"attention.recurrent_layers", nAll)
		if err != nil {
			return Config{}, err
		}
	} else {
		for i := range nAll {
			if i < nTrunk {
				recurrent[i] = (i+1)%fullIvl != 0
			}
		}
	}

	compress := make([]int, nAll)
	if _, err := r.Metadata.Any(archPrefix + "attention.compress_ratios"); err == nil {
		compress, err = metaIntSlice(r.Metadata, archPrefix+"attention.compress_ratios")
		if err != nil {
			return Config{}, err
		}

		if len(compress) < nAll {
			return Config{}, fmt.Errorf("qwen4: compress_ratios len=%d need %d", len(compress), nAll)
		}

		compress = compress[:nAll]
	} else {
		for i := range nAll {
			if !recurrent[i] {
				compress[i] = 4
			}
		}
	}

	kpool := 0
	for i, r := range compress {
		if r == 0 {
			continue
		}

		if kpool != 0 && r != kpool {
			return Config{}, fmt.Errorf("qwen4: QSA compress ratios differ: %d vs %d (layer %d)", kpool, r, i)
		}

		kpool = r
	}
	if kpool == 1 || (kpool > 0 && idxTopK%kpool != 0) {
		return Config{}, fmt.Errorf("qwen4: invalid kpool=%d top_k=%d", kpool, idxTopK)
	}

	cfg := Config{
		ContextLength:     ctx,
		EmbeddingDim:      emb,
		NumLayers:         nTrunk,
		NumLayersAll:      nAll,
		NextNLayers:       nextN,
		NumHeads:          heads,
		NumKVHeads:        kvHeads,
		HeadDim:           headDim,
		ValueDim:          valueDim,
		RMSNormEps:        eps,
		RopeFreqBase:      freqBase,
		RopeDim:           ropeDim,
		ExpertCount:       nExpert,
		ExpertUsedCount:   nExpertUsed,
		ExpertFFN:         expertFFN,
		ExpertSharedFFN:   sharedFFN,
		ExpertWeightScale: wScale,
		SSMConvKernel:     ssmConv,
		SSMStateSize:      ssmState,
		SSMGroupCount:     ssmGroup,
		SSMTimeRank:       ssmDT,
		SSMInnerSize:      ssmInner,
		FullAttnInterval:  fullIvl,
		RecurrentLayers:   recurrent,
		CompressRatios:    compress,
		HCCount:           hcCount,
		HCLowRank:         hcLR,
		IndexerHeads:      idxHeads,
		IndexerKeyLen:     idxKey,
		IndexerTopK:       idxTopK,
		IndexerKPool:      kpool,
	}

	if secs, err := metaIntSlice(r.Metadata, archPrefix+"rope.dimension_sections"); err == nil {
		for i := 0; i < 4 && i < len(secs); i++ {
			cfg.RopeSections[i] = secs[i]
		}
	} else {
		cfg.RopeSections = [4]int{11, 11, 10, 0}
	}

	if err := cfg.parsePLE(r); err != nil {
		return Config{}, err
	}

	vocab, err := format.VocabSizeFromEmb(r, emb, "qwen4")
	if err != nil {
		return Config{}, err
	}
	cfg.VocabSize = vocab

	for _, il := range cfg.PLELayers {
		if il < 0 || il >= nAll {
			return Config{}, fmt.Errorf("qwen4: PLE layer %d out of range", il)
		}

		if !cfg.IsRecurrent(il) {
			return Config{}, fmt.Errorf("qwen4: PLE layer %d is not a GDN layer", il)
		}
	}

	return cfg, nil
}

func (c *Config) parsePLE(r *format.Reader) error {
	key := archPrefix + "ple.layers"
	if _, err := r.Metadata.Any(key); err != nil {
		return nil
	}

	layers, err := metaIntSlice(r.Metadata, key)
	if err != nil {
		return err
	}

	if len(layers) == 0 {
		return nil
	}

	if len(layers) != 1 {
		return fmt.Errorf("qwen4: ple.layers lists %d layers, only one supported", len(layers))
	}

	meta := format.PrefixedMeta{Prefix: archPrefix, MD: r.Metadata}
	ngram := meta.IntOr("ple.ngram_size", 0)
	per := meta.IntOr("ple.heads_per_ngram", 0)
	conv := meta.IntOr("ple.conv_kernel", 0)
	eos := meta.IntOr("ple.eos_token_id", 0)
	img := meta.IntOr("ple.image_token_id", 0)
	headDim := meta.IntOr("embedding_length_per_layer_input", 0)
	if headDim <= 0 {
		// older key spelling used by some converters
		headDim = meta.IntOr("embedding_length_per_layer", 0)
	}

	if ngram < 2 || per <= 0 || conv <= 0 || headDim <= 0 {
		return fmt.Errorf("qwen4: PLE ngram=%d heads_per=%d conv=%d head_dim=%d", ngram, per, conv, headDim)
	}

	nHeads := (ngram - 1) * per
	mult, err := metaUint64Slice(r.Metadata, archPrefix+"ple.layer_multipliers")
	if err != nil {
		return err
	}

	if len(mult) < ngram {
		return fmt.Errorf("qwen4: ple.layer_multipliers len=%d need %d", len(mult), ngram)
	}

	offs, err := metaUint64Slice(r.Metadata, archPrefix+"ple.head_offsets")
	if err != nil {
		return err
	}

	sizes, err := metaUint64Slice(r.Metadata, archPrefix+"ple.head_vocab_sizes")
	if err != nil {
		return err
	}

	if len(offs) < nHeads || len(sizes) < nHeads {
		return fmt.Errorf("qwen4: PLE head arrays offs=%d sizes=%d need %d", len(offs), len(sizes), nHeads)
	}

	c.PLELayers = layers
	c.PLENgramSize = ngram
	c.PLEHeadsPerNgram = per
	c.PLEConvKernel = conv
	c.PLEEosTokenID = eos
	c.PLEImageTokenID = img
	c.PLEHeadDim = headDim
	c.PLELayerMultipliers = mult[:ngram]
	c.PLEHeadOffsets = offs[:nHeads]
	c.PLEHeadVocabSizes = sizes[:nHeads]
	return nil
}

// IsRecurrent reports GDN (linear attention) for layer il.
func (c Config) IsRecurrent(il int) bool {
	if il < 0 || il >= len(c.RecurrentLayers) {
		return false
	}

	return c.RecurrentLayers[il]
}

// IsQSA reports sparse full-attention layer.
func (c Config) IsQSA(il int) bool {
	return !c.IsRecurrent(il)
}

func (c Config) hasPLE() bool {
	return len(c.PLELayers) > 0
}

func (c Config) IsPLE(il int) bool {
	return slices.Contains(c.PLELayers, il)
}

func (c Config) PLENumHeads() int {
	if !c.hasPLE() {
		return 0
	}

	return (c.PLENgramSize - 1) * c.PLEHeadsPerNgram
}

func (c Config) HCDim() int {
	return c.HCCount * c.EmbeddingDim
}

func (c Config) KeyDim() int {
	return c.SSMStateSize * c.SSMGroupCount
}

func (c Config) ValDim() int {
	return c.SSMStateSize * c.SSMTimeRank
}

func (c Config) ConvDim() int {
	return c.KeyDim()*2 + c.ValDim()
}

func (c Config) SSMStateElems() int {
	// [head_v_dim, head_v_dim, num_v_heads]
	return c.SSMStateSize * c.SSMStateSize * c.SSMTimeRank
}
