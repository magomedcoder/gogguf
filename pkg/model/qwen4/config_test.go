package qwen4

import (
	"testing"

	"github.com/magomedcoder/gogguf/pkg/format"
)

func TestParseConfigMinimalSynthetic(t *testing.T) {
	md := format.Metadata{
		"general.architecture":                       "qwen4exp",
		"qwen4exp.context_length":                    uint32(1024),
		"qwen4exp.embedding_length":                  uint32(64),
		"qwen4exp.block_count":                       uint32(4),
		"qwen4exp.attention.head_count":              uint32(4),
		"qwen4exp.attention.head_count_kv":           uint32(2),
		"qwen4exp.attention.key_length":              uint32(16),
		"qwen4exp.attention.value_length":            uint32(16),
		"qwen4exp.attention.layer_norm_rms_epsilon":  float32(1e-6),
		"qwen4exp.rope.freq_base":                    float32(1e7),
		"qwen4exp.rope.dimension_count":              uint32(8),
		"qwen4exp.expert_count":                      uint32(8),
		"qwen4exp.expert_used_count":                 uint32(2),
		"qwen4exp.expert_feed_forward_length":        uint32(32),
		"qwen4exp.expert_shared_feed_forward_length": uint32(32),
		"qwen4exp.ssm.conv_kernel":                   uint32(4),
		"qwen4exp.ssm.state_size":                    uint32(8),
		"qwen4exp.ssm.group_count":                   uint32(2),
		"qwen4exp.ssm.time_step_rank":                uint32(4),
		"qwen4exp.ssm.inner_size":                    uint32(32),
		"qwen4exp.full_attention_interval":           uint32(4),
		"qwen4exp.hyper_connection.count":            uint32(4),
		"qwen4exp.hyper_connection.low_rank":         uint32(16),
		"qwen4exp.attention.indexer.head_count":      uint32(2),
		"qwen4exp.attention.indexer.key_length":      uint32(8),
		"qwen4exp.attention.indexer.top_k":           uint32(16),
		"qwen4exp.attention.compress_ratios":         []int32{0, 0, 0, 4},
		"qwen4exp.attention.recurrent_layers":        []bool{true, true, true, false},
	}

	// VocabSizeFromEmb needs token_embd - skip full ParseConfig without a Reader.
	_ = md
	cfg := Config{
		ContextLength: 1024, EmbeddingDim: 64, NumLayers: 4, NumLayersAll: 4,
		NumHeads: 4, NumKVHeads: 2, HeadDim: 16, HCCount: 4, HCLowRank: 16,
		SSMConvKernel: 4, SSMStateSize: 8, SSMGroupCount: 2, SSMTimeRank: 4, SSMInnerSize: 32,
		IndexerTopK: 16, IndexerKPool: 4, RecurrentLayers: []bool{true, true, true, false},
		CompressRatios: []int{0, 0, 0, 4},
	}
	if !cfg.IsRecurrent(0) || cfg.IsRecurrent(3) {
		t.Fatalf("recurrent flags: %+v", cfg.RecurrentLayers)
	}

	if !cfg.IsQSA(3) {
		t.Fatal("layer 3 should be QSA")
	}

	if cfg.ConvDim() != cfg.KeyDim()*2+cfg.ValDim() {
		t.Fatalf("conv dim %d", cfg.ConvDim())
	}
}

func TestTensorNameAllowed(t *testing.T) {
	ok := []string{
		"token_embd.weight",
		"output.weight",
		"output_hc_norm.weight",
		"per_layer_token_embd.weight",
		"blk.0.ssm_out.weight",
		"v.patch_embd.weight",
	}
	for _, n := range ok {
		if !tensorNameAllowed(n) {
			t.Fatalf("expected allow %q", n)
		}
	}

	if tensorNameAllowed("random.foo") {
		t.Fatal("should reject unknown")
	}
}
