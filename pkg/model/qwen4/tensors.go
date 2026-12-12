package qwen4

import (
	"fmt"
	"strings"

	"github.com/magomedcoder/gogguf/pkg/weights"
)

type hcTensors struct {
	norm, down, up, inject, downInject string
}

type gdnTensors struct {
	qkvGate, qkv, gate     string // merged or split
	conv1d                 string
	dtBias                 string
	a                      string
	betaAlpha, beta, alpha string
	norm                   string
	out                    string
}

type qsaTensors struct {
	attnQ, attnK, attnV, attnOut string
	qNorm, kNorm                 string
	idxQProj, idxKProj           string
	idxQNorm, idxKNorm           string
}

type moeTensors struct {
	gateInp                       string
	gateExps, upExps, downExps    string
	gateInpShexp                  string
	gateShexp, upShexp, downShexp string
}

type pleTensors struct {
	key, value                   string
	normKey, normQuery, normConv string
	conv1d                       string
}

type nextnTensors struct {
	ehProj                           string
	enorm, hnorm                     string
	hcHeadNorm, hcHeadDown, hcHeadUp string
}

type layerTensors struct {
	hcAttn, hcFFN hcTensors
	gdn           gdnTensors
	qsa           qsaTensors
	moe           moeTensors
	ple           pleTensors
	nextn         nextnTensors
	recurrent     bool
	hasPLE        bool
	isMTP         bool
}

type headTensors struct {
	hcNorm, hcDown, hcUp string
	lmHead               string
	pleTable             string // per_layer_token_embd.weight (lazy)
	pleScale             string // optional
}

func hasTensor(w *weights.Store, name string) bool {
	_, err := w.Info(name)
	return err == nil
}

func requireTensor(w *weights.Store, name string) error {
	if !hasTensor(w, name) {
		return fmt.Errorf("qwen4: required tensor %q missing", name)
	}

	return nil
}

func loadHeadTensors(w *weights.Store, cfg Config) (headTensors, error) {
	h := headTensors{
		hcNorm: "output_hc_norm.weight",
		hcDown: "output_hc_down.weight",
		hcUp:   "output_hc_up.weight",
	}

	for _, n := range []string{h.hcNorm, h.hcDown, h.hcUp} {
		if err := requireTensor(w, n); err != nil {
			return headTensors{}, err
		}
	}

	if hasTensor(w, "output.weight") {
		h.lmHead = "output.weight"
	} else if hasTensor(w, "token_embd.weight") {
		h.lmHead = "token_embd.weight"
	} else {
		return headTensors{}, fmt.Errorf("qwen4: missing output.weight / token_embd.weight")
	}

	if cfg.hasPLE() {
		h.pleTable = "per_layer_token_embd.weight"
		if err := requireTensor(w, h.pleTable); err != nil {
			return headTensors{}, err
		}
		if hasTensor(w, "per_layer_token_embd.scale") {
			h.pleScale = "per_layer_token_embd.scale"
		}
	}

	return h, nil
}

func loadLayerTensors(w *weights.Store, cfg Config) ([]layerTensors, error) {
	out := make([]layerTensors, cfg.NumLayersAll)
	for il := 0; il < cfg.NumLayersAll; il++ {
		lt, err := loadOneLayer(w, cfg, il)
		if err != nil {
			return nil, err
		}

		out[il] = lt
	}
	if err := validateTensorInventory(w, cfg, out); err != nil {
		return nil, err
	}

	return out, nil
}

func loadOneLayer(w *weights.Store, cfg Config, il int) (layerTensors, error) {
	p := fmt.Sprintf("blk.%d.", il)
	lt := layerTensors{
		recurrent: cfg.IsRecurrent(il),
		hasPLE:    cfg.IsPLE(il),
		isMTP:     il >= cfg.NumLayers,
	}

	lt.hcAttn = hcTensors{
		norm: p + "hc_attn_norm.weight",
		up:   p + "hc_attn_up.weight",
	}
	lt.hcFFN = hcTensors{
		norm: p + "hc_ffn_norm.weight",
		up:   p + "hc_ffn_up.weight",
	}
	if err := bindHC(w, p+"hc_attn_", &lt.hcAttn); err != nil {
		return layerTensors{}, err
	}

	if err := bindHC(w, p+"hc_ffn_", &lt.hcFFN); err != nil {
		return layerTensors{}, err
	}

	if lt.recurrent {
		if err := bindGDN(w, p, &lt.gdn); err != nil {
			return layerTensors{}, err
		}
	} else {
		if err := bindQSA(w, p, &lt.qsa); err != nil {
			return layerTensors{}, err
		}
	}

	if cfg.ExpertCount > 0 {
		if err := bindMoE(w, p, &lt.moe); err != nil {
			return layerTensors{}, err
		}
	}

	if lt.hasPLE {
		if err := bindPLE(w, p, &lt.ple); err != nil {
			return layerTensors{}, err
		}
	}

	if lt.isMTP {
		lt.nextn = nextnTensors{
			ehProj:     p + "nextn.eh_proj.weight",
			enorm:      p + "nextn.enorm.weight",
			hnorm:      p + "nextn.hnorm.weight",
			hcHeadNorm: p + "nextn.hc_head_norm.weight",
			hcHeadDown: p + "nextn.hc_head_down.weight",
			hcHeadUp:   p + "nextn.hc_head_up.weight",
		}
		for _, n := range []string{
			lt.nextn.ehProj, lt.nextn.enorm, lt.nextn.hnorm,
			lt.nextn.hcHeadNorm, lt.nextn.hcHeadDown, lt.nextn.hcHeadUp,
		} {
			if err := requireTensor(w, n); err != nil {
				return layerTensors{}, err
			}
		}
	}

	return lt, nil
}

func bindHC(w *weights.Store, prefix string, hc *hcTensors) error {
	if err := requireTensor(w, hc.norm); err != nil {
		return err
	}

	if err := requireTensor(w, hc.up); err != nil {
		return err
	}

	merged := prefix + "down_inject.weight"
	if hasTensor(w, merged) {
		hc.downInject = merged
		return nil
	}

	hc.down = prefix + "down.weight"
	hc.inject = prefix + "inject.weight"

	if err := requireTensor(w, hc.down); err != nil {
		return err
	}

	return requireTensor(w, hc.inject)
}

func bindGDN(w *weights.Store, p string, g *gdnTensors) error {
	merged := p + "attn_qkv_gate.weight"
	if hasTensor(w, merged) {
		g.qkvGate = merged
	} else {
		g.qkv = p + "attn_qkv.weight"
		g.gate = p + "attn_gate.weight"
		if err := requireTensor(w, g.qkv); err != nil {
			return err
		}

		if err := requireTensor(w, g.gate); err != nil {
			return err
		}
	}

	g.conv1d = p + "ssm_conv1d.weight"
	g.dtBias = p + "ssm_dt.bias"
	g.a = p + "ssm_a"
	if !hasTensor(w, g.a) {
		g.a = p + "ssm_a.weight"
	}

	ba := p + "ssm_beta_alpha.weight"
	if hasTensor(w, ba) {
		g.betaAlpha = ba
	} else {
		g.beta = p + "ssm_beta.weight"
		g.alpha = p + "ssm_alpha.weight"
		if err := requireTensor(w, g.beta); err != nil {
			return err
		}

		if err := requireTensor(w, g.alpha); err != nil {
			return err
		}
	}

	g.norm = p + "ssm_norm.weight"
	g.out = p + "ssm_out.weight"
	for _, n := range []string{g.conv1d, g.dtBias, g.a, g.norm, g.out} {
		if err := requireTensor(w, n); err != nil {
			return err
		}
	}

	return nil
}

func bindQSA(w *weights.Store, p string, q *qsaTensors) error {
	// fused q|gate in attn_q, or separate - llama.cpp create_tensor_qkv
	q.attnQ = p + "attn_q.weight"
	q.attnK = p + "attn_k.weight"
	q.attnV = p + "attn_v.weight"
	q.attnOut = p + "attn_output.weight"
	q.qNorm = p + "attn_q_norm.weight"
	q.kNorm = p + "attn_k_norm.weight"
	q.idxQProj = p + "indexer.q_proj.weight"
	q.idxKProj = p + "indexer.k_proj.weight"
	q.idxQNorm = p + "indexer.q_norm.weight"
	q.idxKNorm = p + "indexer.k_norm.weight"
	for _, n := range []string{
		q.attnQ, q.attnK, q.attnV, q.attnOut, q.qNorm, q.kNorm,
		q.idxQProj, q.idxKProj, q.idxQNorm, q.idxKNorm,
	} {
		if err := requireTensor(w, n); err != nil {
			return err
		}
	}

	return nil
}

func bindMoE(w *weights.Store, p string, m *moeTensors) error {
	m.gateInp = p + "ffn_gate_inp.weight"
	m.gateExps = p + "ffn_gate_exps.weight"
	m.upExps = p + "ffn_up_exps.weight"
	m.downExps = p + "ffn_down_exps.weight"
	m.gateInpShexp = p + "ffn_gate_inp_shexp.weight"
	m.gateShexp = p + "ffn_gate_shexp.weight"
	m.upShexp = p + "ffn_up_shexp.weight"
	m.downShexp = p + "ffn_down_shexp.weight"
	for _, n := range []string{
		m.gateInp, m.gateExps, m.upExps, m.downExps,
		m.gateInpShexp, m.gateShexp, m.upShexp, m.downShexp,
	} {
		if err := requireTensor(w, n); err != nil {
			return err
		}
	}

	return nil
}

func bindPLE(w *weights.Store, p string, pl *pleTensors) error {
	pl.key = p + "ple_key.weight"
	pl.value = p + "ple_value.weight"
	pl.normKey = p + "ple_norm_key.weight"
	pl.normQuery = p + "ple_norm_query.weight"
	pl.normConv = p + "ple_norm_conv.weight"
	pl.conv1d = p + "ple_conv1d.weight"
	for _, n := range []string{pl.key, pl.value, pl.normKey, pl.normQuery, pl.normConv, pl.conv1d} {
		if err := requireTensor(w, n); err != nil {
			return err
		}
	}

	return nil
}

// validateTensorInventory rejects GGUF tensors outside the qwen4exp name family.
func validateTensorInventory(w *weights.Store, _ Config, _ []layerTensors) error {
	r := w.Reader()
	for i := range r.Tensors {
		name := r.Tensors[i].Name
		if tensorNameAllowed(name) {
			continue
		}

		return fmt.Errorf("qwen4: unknown tensor %q (not in qwen4exp inventory)", name)
	}

	return nil
}

func tensorNameAllowed(name string) bool {
	switch {
	case name == "token_embd.weight", name == "output.weight":
		return true
	case strings.HasPrefix(name, "output_hc_"):
		return true
	case strings.HasPrefix(name, "per_layer_token_embd"):
		return true
	case strings.HasPrefix(name, "blk."):
		return true
	case strings.HasPrefix(name, "v."), strings.HasPrefix(name, "mm."),
		strings.HasPrefix(name, "vision."), strings.Contains(name, "mmproj"):
		return true
	case strings.HasPrefix(name, "quantize."):
		return true
	default:
		return false
	}
}
