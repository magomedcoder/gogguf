package qwen4

import (
	"math"

	"github.com/magomedcoder/gogguf/pkg/compute"
)

// forwardGDN runs one Gated DeltaNet step for a single token (decode / serial prefill).
func (m *Model) forwardGDN(layer int, lt layerTensors, x []float32) ([]float32, error) {
	cfg := m.cfg
	s := &m.scratch
	keyDim := cfg.KeyDim()
	valDim := cfg.ValDim()
	convDim := cfg.ConvDim()
	kSize := cfg.SSMConvKernel
	nK := cfg.SSMGroupCount
	nV := cfg.SSMTimeRank
	dState := cfg.SSMStateSize

	// qkvz projection
	qkvLen := convDim
	zLen := valDim
	if lt.gdn.qkvGate != "" {
		if err := m.matmul(lt.gdn.qkvGate, qkvLen+zLen, cfg.EmbeddingDim, x, s.qkv[:qkvLen+zLen]); err != nil {
			return nil, err
		}

		copy(s.z[:zLen], s.qkv[qkvLen:qkvLen+zLen])
	} else {
		if err := m.matmul(lt.gdn.qkv, qkvLen, cfg.EmbeddingDim, x, s.qkv[:qkvLen]); err != nil {
			return nil, err
		}

		if err := m.matmul(lt.gdn.gate, zLen, cfg.EmbeddingDim, x, s.z[:zLen]); err != nil {
			return nil, err
		}
	}
	qkv := s.qkv[:qkvLen]

	// beta / alpha
	if lt.gdn.betaAlpha != "" {
		if err := m.matmul(lt.gdn.betaAlpha, 2*nV, cfg.EmbeddingDim, x, s.tmp[:2*nV]); err != nil {
			return nil, err
		}

		copy(s.beta[:nV], s.tmp[:nV])
		copy(s.alpha[:nV], s.tmp[nV:2*nV])
	} else {
		if err := m.matmul(lt.gdn.beta, nV, cfg.EmbeddingDim, x, s.beta[:nV]); err != nil {
			return nil, err
		}

		if err := m.matmul(lt.gdn.alpha, nV, cfg.EmbeddingDim, x, s.alpha[:nV]); err != nil {
			return nil, err
		}
	}

	for i := range nV {
		s.beta[i] = sigmoid(s.beta[i])
	}

	dtBias, err := m.weights.Floats(lt.gdn.dtBias)
	if err != nil {
		return nil, err
	}

	aLog, err := m.weights.Floats(lt.gdn.a)
	if err != nil {
		return nil, err
	}

	gateA := make([]float32, nV)
	for i := range nV {
		gateA[i] = softplus(s.alpha[i]+dtBias[i]) * aLog[i]
	}

	// causal depthwise conv over conv channels
	hist := m.cache.gdnConv[layer] // [(k-1)*conv_dim] stored as time-major [k-1][conv_dim]
	histLen := kSize - 1
	convW, err := m.weights.Floats(lt.gdn.conv1d) // [kSize, conv_dim] row-major k then channel
	if err != nil {
		return nil, err
	}

	convOut := s.tmp[:convDim]
	// conv1d weight layout: ne = [kSize, conv_dim] -> index = k + c*kSize
	for c := range convDim {
		sum := float32(0)
		for t := range histLen {
			sum += convW[t+c*kSize] * hist[t*convDim+c]
		}

		sum += convW[histLen+c*kSize] * qkv[c]
		convOut[c] = compute.SiLU(sum)
	}

	// shift history
	if histLen > 0 {
		copy(hist, hist[convDim:])
		copy(hist[(histLen-1)*convDim:], qkv)
	}

	copy(s.qConv[:keyDim], convOut[:keyDim])
	copy(s.kConv[:keyDim], convOut[keyDim:2*keyDim])
	copy(s.vConv[:valDim], convOut[2*keyDim:2*keyDim+valDim])

	l2NormHeads(s.qConv[:keyDim], nK, dState, cfg.RMSNormEps)
	l2NormHeads(s.kConv[:keyDim], nK, dState, cfg.RMSNormEps)

	// recurrent delta rule: state[v_head] is [dState, dState]
	state := m.cache.gdnSSM[layer]
	out := s.gdnOut[:valDim]
	clear(out)

	// Expand k heads to v heads by repeating groups: nV / nK = ratio (typically 2)
	ratio := nV / nK
	if ratio < 1 {
		ratio = 1
	}

	for vh := range nV {
		kh := vh / ratio
		if kh >= nK {
			kh = nK - 1
		}

		q := s.qConv[kh*dState : (kh+1)*dState]
		k := s.kConv[kh*dState : (kh+1)*dState]
		v := s.vConv[vh*dState : (vh+1)*dState]
		st := state[vh*dState*dState : (vh+1)*dState*dState]
		beta := s.beta[vh]
		g := gateA[vh] // decay = exp(gate) typically negative A

		decay := float32(math.Exp(float64(g)))
		// delta rule: S = decay*S + beta * (v - S k) k^T; y = S q  (simplified GDN)
		Sk := make([]float32, dState)
		for i := range dState {
			sum := float32(0)
			for j := range dState {
				sum += st[i*dState+j] * k[j]
			}
			Sk[i] = sum
		}

		delta := make([]float32, dState)
		for i := range dState {
			delta[i] = beta * (v[i] - Sk[i])
		}

		for i := range dState {
			for j := range dState {
				st[i*dState+j] = decay*st[i*dState+j] + delta[i]*k[j]
			}
		}

		for i := range dState {
			sum := float32(0)
			for j := range dState {
				sum += st[i*dState+j] * q[j]
			}
			out[vh*dState+i] = sum
		}
	}

	// gated RMSNorm with z (sigmoid gate), then out proj
	normW, err := m.weights.Floats(lt.gdn.norm)
	if err != nil {
		return nil, err
	}

	for vh := range nV {
		chunk := out[vh*dState : (vh+1)*dState]
		tmp := s.tmp2[:dState]
		if err := compute.RMSNormInto(tmp, chunk, normW, cfg.RMSNormEps); err != nil {
			return nil, err
		}

		z := s.z[vh*dState : (vh+1)*dState]
		for i := range dState {
			chunk[i] = tmp[i] * sigmoid(z[i])
		}
	}

	if err := m.matmul(lt.gdn.out, cfg.EmbeddingDim, valDim, out, s.block); err != nil {
		return nil, err
	}

	return append([]float32(nil), s.block...), nil
}

func l2NormHeads(x []float32, nHeads, headDim int, eps float32) {
	for h := range nHeads {
		off := h * headDim
		sum := float32(0)
		for i := range headDim {
			v := x[off+i]
			sum += v * v
		}

		inv := 1 / float32(math.Sqrt(float64(sum)+float64(eps)))
		for i := range headDim {
			x[off+i] *= inv
		}
	}
}
