package deepseek2

import (
	"fmt"
	"math"

	"github.com/magomedcoder/gogguf/pkg/compute"
	"github.com/magomedcoder/gogguf/pkg/exec/moe"
	"github.com/magomedcoder/gogguf/pkg/format"
)

// Config - DeepSeek-V2/V3 (MLA + MoE) from deepseek2.* metadata
type Config struct {
	ContextLength     int
	EmbeddingDim      int
	FFNHidden         int
	NumLayers         int
	NumHeads          int
	VocabSize         int
	RMSNormEps        float32
	RopeFreqBase      float32
	RopeDim           int // qk_rope / n_rot
	QKNopeDim         int
	VHeadDim          int // n_embd_head_v_mla
	QLoraRank         int // 0 = lite (attn_q.weight)
	KVLoraRank        int
	DenseLeadLayers   int
	ExpertCount       int
	ExpertUsedCount   int
	ExpertShared      int
	ExpertFFN         int
	ExpertWeightScale float32
	ExpertWeightsNorm bool
	ExpertGating      moe.GatingFunc // softmax (V2) or sigmoid (V3)
	ExpertGroups      int            // expert_group_count; 0/1 = no group mask
	ExpertGroupsUsed  int            // expert_group_used_count
	// YaRN-scaled RoPE
	RopeFreqScale   float32
	RopeAttnFactor  float32
	RopeYarnLogMul  float32
	RopeOrigCtx     int     // rope.scaling.original_context_length
	RopeBetaFast    float32 // default 32
	RopeBetaSlow    float32 // default 1
	RopeExtFactor   float32 // yarn extrapolate mix; 1 when scaling active
	AttnScale       float32 // precomputed kq_scale
	yarnFactors     []float32
}

// ParseConfig reads deepseek2.*
func ParseConfig(r *format.Reader) (Config, error) {
	meta := format.PrefixedMeta{Prefix: "deepseek2.", MD: r.Metadata}

	ctx, err := meta.Int("context_length")
	if err != nil {
		return Config{}, err
	}

	emb, err := meta.Int("embedding_length")
	if err != nil {
		return Config{}, err
	}

	ffn, err := meta.Int("feed_forward_length")
	if err != nil {
		return Config{}, err
	}

	layers, err := meta.Int("block_count")
	if err != nil {
		return Config{}, err
	}
	if nextn, err := meta.Int("nextn_predict_layers"); err == nil && nextn > 0 {
		if nextn >= layers {
			return Config{}, fmt.Errorf("deepseek2: nextn_predict_layers=%d >= block_count=%d", nextn, layers)
		}
		layers -= nextn
	}

	heads, err := meta.Int("attention.head_count")
	if err != nil {
		return Config{}, err
	}

	if heads <= 0 {
		return Config{}, fmt.Errorf("deepseek2: head_count=%d", heads)
	}

	eps := meta.Float32Or("attention.layer_norm_rms_epsilon", 1e-6)
	freqBase := meta.Float32Or("rope.freq_base", 10000)

	kvLora, err := meta.Int("attention.kv_lora_rank")
	if err != nil || kvLora <= 0 {
		return Config{}, fmt.Errorf("deepseek2: attention.kv_lora_rank required")
	}

	qLora := 0
	if v, err := meta.Int("attention.q_lora_rank"); err == nil {
		qLora = v
	}

	ropeDim := 64
	if v, err := meta.Int("rope.dimension_count"); err == nil && v > 0 {
		ropeDim = v
	}

	headKMLa := 0
	if v, err := meta.Int("attention.key_length_mla"); err == nil && v > 0 {
		headKMLa = v
	} else if v, err := meta.Int("attention.key_length"); err == nil && v > 0 {
		headKMLa = v
	}

	if headKMLa <= 0 {
		headKMLa = emb / heads
	}

	qkNope := headKMLa - ropeDim
	if qkNope < 1 {
		return Config{}, fmt.Errorf("deepseek2: qk_nope=%d (head_k=%d rope=%d)", qkNope, headKMLa, ropeDim)
	}

	vHead := qkNope
	if v, err := meta.Int("attention.value_length_mla"); err == nil && v > 0 {
		vHead = v
	} else if v, err := meta.Int("attention.value_length"); err == nil && v > 0 {
		vHead = v
	}

	denseLead := 0
	if v, err := meta.Int("leading_dense_block_count"); err == nil && v >= 0 {
		denseLead = v
	}

	if denseLead > layers {
		return Config{}, fmt.Errorf("deepseek2: dense_lead=%d > layers=%d", denseLead, layers)
	}

	nExpert := 0
	if v, err := meta.Int("expert_count"); err == nil {
		nExpert = v
	}

	nUsed := 0
	if v, err := meta.Int("expert_used_count"); err == nil {
		nUsed = v
	}

	nShared := 0
	if v, err := meta.Int("expert_shared_count"); err == nil {
		nShared = v
	}

	expertFFN := 0
	if v, err := meta.Int("expert_feed_forward_length"); err == nil {
		expertFFN = v
	}

	wScale := meta.Float32Or("expert_weights_scale", 1)
	if wScale == 0 {
		wScale = 1
	}

	normW := false
	if v, err := format.MetaValue[bool](meta.MD, meta.Key("expert_weights_norm")); err == nil {
		normW = v
	} else if v, err := meta.Int("expert_weights_norm"); err == nil {
		normW = v != 0
	}

	gating := moe.GatingSoftmax
	if v, err := meta.Int("expert_gating_func"); err == nil {
		switch v {
		case 2: // LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID
			gating = moe.GatingSigmoid
		case 1: // SOFTMAX
			gating = moe.GatingSoftmax
		}
	}

	nGroups := 0
	if v, err := meta.Int("expert_group_count"); err == nil {
		nGroups = v
	}
	nGroupsUsed := 0
	if v, err := meta.Int("expert_group_used_count"); err == nil {
		nGroupsUsed = v
	}

	if denseLead < layers {
		if nExpert <= 0 || nUsed <= 0 || expertFFN <= 0 {
			return Config{}, fmt.Errorf("deepseek2: MoE requires expert_count/used/ffn")
		}
		if nGroups > 1 && nExpert%nGroups != 0 {
			return Config{}, fmt.Errorf("deepseek2: expert_count=%d not divisible by expert_group_count=%d", nExpert, nGroups)
		}
	}

	freqScale := float32(1)
	attnFactor := float32(1)
	yarnLogMul := float32(0)
	extFactor := float32(0)
	if v := meta.Float32Or("rope.scaling.factor", 0); v > 0 {
		// GGUF factor = ctx_new/ctx_orig; in ggml freq_scale is usually 1/factor
		freqScale = 1 / v
		extFactor = 1
	}

	if v := meta.Float32Or("rope.scaling.freq_scale", 0); v > 0 {
		freqScale = v
		if freqScale != 1 {
			extFactor = 1
		}
	}

	if v := meta.Float32Or("rope.scaling.attn_factor", 0); v > 0 {
		attnFactor = v
	}

	if v, err := format.MetaValue[float32](meta.MD, meta.Key("rope.scaling.yarn_log_mul")); err == nil {
		// compensate conversion script multiplier (TAG_DEEPSEEK2_YARN_LOG_MUL_FIX)
		yarnLogMul = v / 0.1
	}

	origCtx := 0
	if v, err := meta.Int("rope.scaling.original_context_length"); err == nil && v > 0 {
		origCtx = v
	}

	betaFast := meta.Float32Or("rope.scaling.yarn_beta_fast", 32)
	betaSlow := meta.Float32Or("rope.scaling.yarn_beta_slow", 1)
	if v := meta.Float32Or("rope.scaling.ext_factor", -1); v >= 0 {
		extFactor = v
	}

	attnScale := yarnKQScale(headKMLa, freqScale, attnFactor, yarnLogMul)

	vocab, err := format.VocabSizeFromEmb(r, emb, "deepseek2")
	if err != nil {
		return Config{}, err
	}

	cfg := Config{
		ContextLength:     ctx,
		EmbeddingDim:      emb,
		FFNHidden:         ffn,
		NumLayers:         layers,
		NumHeads:          heads,
		VocabSize:         vocab,
		RMSNormEps:        eps,
		RopeFreqBase:      freqBase,
		RopeDim:           ropeDim,
		QKNopeDim:         qkNope,
		VHeadDim:          vHead,
		QLoraRank:         qLora,
		KVLoraRank:        kvLora,
		DenseLeadLayers:   denseLead,
		ExpertCount:       nExpert,
		ExpertUsedCount:   nUsed,
		ExpertShared:      nShared,
		ExpertFFN:         expertFFN,
		ExpertWeightScale: wScale,
		ExpertWeightsNorm: normW,
		ExpertGating:      gating,
		ExpertGroups:      nGroups,
		ExpertGroupsUsed:  nGroupsUsed,
		RopeFreqScale:     freqScale,
		RopeAttnFactor:    attnFactor,
		RopeYarnLogMul:    yarnLogMul,
		RopeOrigCtx:       origCtx,
		RopeBetaFast:      betaFast,
		RopeBetaSlow:      betaSlow,
		RopeExtFactor:     extFactor,
		AttnScale:         attnScale,
	}
	cfg.yarnFactors = cfg.buildYarnFactors()

	return cfg, nil
}

func yarnKQScale(headK int, freqScale, attnFactor, yarnLogMul float32) float32 {
	if freqScale <= 0 {
		freqScale = 1
	}

	if attnFactor <= 0 {
		attnFactor = 1
	}
	// undo yarn_attn_factor_adjust: attn_factor_org = attn_factor * (1 + 0.1*log(1/freq_scale)) then mscale = attn_factor_org * (1 + 0.1*yarn_log_mul*log(1/freq_scale))
	inv := float64(1 / freqScale)
	logInv := math.Log(inv)
	attnOrg := float64(attnFactor) * (1 + 0.1*logInv)
	mscale := attnOrg * (1 + 0.1*float64(yarnLogMul)*logInv)
	return float32(mscale * mscale / math.Sqrt(float64(headK)))
}

func (c Config) isMoELayer(layer int) bool {
	return layer >= c.DenseLeadLayers && c.ExpertCount > 0
}

func (c Config) sharedFFN() int {
	if c.ExpertShared <= 0 {
		return c.ExpertFFN
	}

	return c.ExpertFFN * c.ExpertShared
}

func (c Config) maxFFN() int {
	m := c.FFNHidden
	if s := c.sharedFFN(); s > m {
		m = s
	}

	if c.ExpertFFN > m {
		m = c.ExpertFFN
	}

	return m
}

func (c Config) qkDim() int {
	return c.KVLoraRank + c.RopeDim
}

func (c Config) ropeScale() compute.RoPEScale {
	return compute.RoPEScale{
		FreqScale:  c.RopeFreqScale,
		AttnFactor: c.RopeAttnFactor,
		Factors:    c.yarnFactors,
	}
}

// buildYarnFactors encodes llama.cpp rope_yarn ramp into per-pair Factors for ApplyRoPEPartialScaled.
// theta_eff = freq_scale*(1-r) + r = freq_scale + r*(1-freq_scale); Factors = freq_scale / theta_eff.
func (c Config) buildYarnFactors() []float32 {
	if c.RopeExtFactor == 0 || c.RopeFreqScale == 0 || c.RopeFreqScale == 1 || c.RopeOrigCtx <= 0 || c.RopeDim < 2 {
		return nil
	}

	nDims := c.RopeDim
	half := nDims / 2
	low, high := yarnCorrDims(nDims, c.RopeOrigCtx, c.RopeFreqBase, c.RopeBetaFast, c.RopeBetaSlow)
	fs := c.RopeFreqScale
	out := make([]float32, half)
	for i := range half {
		i0 := 2 * i
		r := yarnRamp(low, high, i0) * c.RopeExtFactor
		eff := fs + r*(1-fs)
		if eff == 0 {
			out[i] = 1
			continue
		}

		out[i] = fs / eff
	}

	return out
}

func yarnCorrDims(nDims, nCtxOrig int, freqBase, betaFast, betaSlow float32) (low, high float32) {
	if nDims <= 0 || nCtxOrig <= 0 || freqBase <= 1 {
		return 0, 0
	}

	corr := func(nRot float32) float32 {
		return float32(nDims) * float32(math.Log(float64(nCtxOrig)/(float64(nRot)*2*math.Pi))) / (2 * float32(math.Log(float64(freqBase))))
	}

	low = float32(math.Floor(float64(corr(betaFast))))
	high = float32(math.Ceil(float64(corr(betaSlow))))
	if low < 0 {
		low = 0
	}

	if high > float32(nDims-1) {
		high = float32(nDims - 1)
	}

	return low, high
}

func yarnRamp(low, high float32, i0 int) float32 {
	y := (float32(i0)/2 - low) / max(high-low, 0.001)
	if y < 0 {
		y = 0
	} else if y > 1 {
		y = 1
	}
	
	return 1 - y
}
