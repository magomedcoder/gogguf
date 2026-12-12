package qwen4

import (
	"fmt"

	"github.com/magomedcoder/gogguf/pkg/compute"
	"github.com/magomedcoder/gogguf/pkg/device"
	"github.com/magomedcoder/gogguf/pkg/dtype"
	"github.com/magomedcoder/gogguf/pkg/exec/dispatch"
	"github.com/magomedcoder/gogguf/pkg/exec/gpuresid"
	"github.com/magomedcoder/gogguf/pkg/exec/moe"
)

func (m *Model) initGPU() {
	if m.dev == nil || m.ngl <= 0 {
		return
	}

	m.fused = gpuresid.New(m.weights, m.dev, device.RoPENeoX)
	m.moeGPU = m.cfg.ExpertCount > 0 && gpuresid.MoEResidSupported(m.dev)
	for _, lt := range m.layers {
		if m.cfg.ExpertCount == 0 {
			break
		}
		if !m.fused.MoESupported(lt.moe.gateExps, lt.moe.upExps, lt.moe.downExps) {
			m.moeGPU = false
			break
		}
	}

	n := m.cfg.NumLayers
	m.layerQuant = make([]dtype.DType, n)
	for i := range n {
		lt := m.layers[i]
		names := []string{lt.moe.gateExps, lt.moe.upExps, lt.moe.downExps}
		if lt.recurrent {
			if lt.gdn.out != "" {
				names = append(names, lt.gdn.out)
			}
		} else {
			names = append(names, lt.qsa.attnQ, lt.qsa.attnOut)
		}

		m.layerQuant[i] = gpuresid.LayerQuant(m.weights, names...)
	}
}

func (m *Model) layerOnGPU(layer int) bool {
	return m.dev != nil && device.LayerOnGPU(layer, m.ngl, m.cfg.NumLayers)
}

func (m *Model) matmulLayer(name string, rows, cols int, x, out []float32, layer int) error {
	if m.layerOnGPU(layer) {
		if err := dispatch.MatMulGPUInto(m.dev, m.weights, name, rows, cols, x, out); err == nil {
			return nil
		}
	}

	return dispatch.MatMulRawInto(m.weights, name, rows, cols, x, out)
}

func (m *Model) forwardMoEGPU(lt layerTensors, layer int, x []float32) ([]float32, error) {
	if !m.moeGPU || m.fused == nil || !m.layerOnGPU(layer) {
		return m.forwardMoECPU(lt, layer, x)
	}

	cfg := m.cfg
	emb := cfg.EmbeddingDim
	nExp := cfg.ExpertCount
	ffn := cfg.ExpertFFN
	s := &m.scratch

	if err := m.matmulLayer(lt.moe.gateInp, nExp, emb, x, s.router[:nExp], layer); err != nil {
		return nil, err
	}

	idxs, weights := moe.TopKSoftmax(s.router[:nExp], cfg.ExpertUsedCount, true, cfg.ExpertWeightScale)
	clear(s.moeAcc)

	for i, ei := range idxs {
		if err := m.fused.ExpertFFN(lt.moe.gateExps, lt.moe.upExps, lt.moe.downExps, ei, x, s.tmp[:emb], emb, ffn); err != nil {
			return m.forwardMoECPU(lt, layer, x)
		}

		w := weights[i]
		for j := range emb {
			s.moeAcc[j] += s.tmp[j] * w
		}
	}

	shared := cfg.ExpertSharedFFN
	shexp := make([]float32, emb)
	if err := m.fused.FFNNamed(lt.moe.gateShexp, lt.moe.upShexp, lt.moe.downShexp, x, shexp, emb, shared); err != nil {
		return m.forwardMoECPU(lt, layer, x)
	}

	if err := m.matmulLayer(lt.moe.gateInpShexp, 1, emb, x, s.tmp2[:1], layer); err != nil {
		return nil, err
	}

	g := sigmoid(s.tmp2[0])
	for j := range emb {
		s.moeAcc[j] += shexp[j] * g
	}

	return append([]float32(nil), s.moeAcc...), nil
}

func (m *Model) forwardMoECPU(lt layerTensors, layer int, x []float32) ([]float32, error) {
	cfg := m.cfg
	emb := cfg.EmbeddingDim
	nExp := cfg.ExpertCount
	ffn := cfg.ExpertFFN
	s := &m.scratch

	if err := m.matmulLayer(lt.moe.gateInp, nExp, emb, x, s.router[:nExp], layer); err != nil {
		return nil, err
	}

	idxs, weights := moe.TopKSoftmax(s.router[:nExp], cfg.ExpertUsedCount, true, cfg.ExpertWeightScale)
	clear(s.moeAcc)
	if err := moe.ExpertsSwiGLUInto(
		m.weights, lt.moe.gateExps, lt.moe.upExps, lt.moe.downExps,
		idxs, weights, x, s.ffnG[:ffn], s.ffnU[:ffn], s.tmp[:emb], s.moeAcc, emb, ffn,
	); err != nil {
		return nil, err
	}

	shared := cfg.ExpertSharedFFN
	sg := s.ffnG[:shared]
	su := s.ffnU[:shared]
	if err := m.matmulLayer(lt.moe.gateShexp, shared, emb, x, sg, layer); err != nil {
		return nil, err
	}

	if err := m.matmulLayer(lt.moe.upShexp, shared, emb, x, su, layer); err != nil {
		return nil, err
	}

	compute.SwiGLUInPlace(sg, su)

	if err := m.matmulLayer(lt.moe.downShexp, emb, shared, sg, s.tmp[:emb], layer); err != nil {
		return nil, err
	}

	if err := m.matmulLayer(lt.moe.gateInpShexp, 1, emb, x, s.tmp2[:1], layer); err != nil {
		return nil, err
	}

	g := sigmoid(s.tmp2[0])
	for j := range emb {
		s.moeAcc[j] += s.tmp[j] * g
	}

	return append([]float32(nil), s.moeAcc...), nil
}

// GPUOffloadStatus reports -ngl device usage.
func (m *Model) GPUOffloadStatus() string {
	if m.dev == nil || m.ngl <= 0 {
		return "cpu"
	}

	if m.moeGPU {
		return fmt.Sprintf("partial-ngl=%d matmul+moe-gpu", m.ngl)
	}

	return fmt.Sprintf("partial-ngl=%d matmul-gpu", m.ngl)
}
