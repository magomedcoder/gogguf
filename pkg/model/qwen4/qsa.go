package qwen4

import (
	"math"
	"sort"

	"github.com/magomedcoder/gogguf/pkg/compute"
)

// forwardQSA runs sparse (or dense fallback) attention for one token
func (m *Model) forwardQSA(layer int, lt layerTensors, x []float32, pos int) ([]float32, error) {
	cfg := m.cfg
	s := &m.scratch
	emb := cfg.EmbeddingDim
	nHead := cfg.NumHeads
	nKV := cfg.NumKVHeads
	hd := cfg.HeadDim
	nRot := cfg.RopeDim
	if nRot <= 0 || nRot > hd {
		nRot = hd
	}

	// Q packs [q|gate] per head -> rows = nHead * hd * 2
	qRows := nHead * hd * 2
	kRows := nKV * hd
	vRows := nKV * hd

	if err := m.matmul(lt.qsa.attnQ, qRows, emb, x, s.qkv[:qRows]); err != nil {
		return nil, err
	}

	if err := m.matmul(lt.qsa.attnK, kRows, emb, x, s.k[:kRows]); err != nil {
		return nil, err
	}

	if err := m.matmul(lt.qsa.attnV, vRows, emb, x, s.v[:vRows]); err != nil {
		return nil, err
	}

	qNorm, err := m.weights.Floats(lt.qsa.qNorm)
	if err != nil {
		return nil, err
	}

	kNorm, err := m.weights.Floats(lt.qsa.kNorm)
	if err != nil {
		return nil, err
	}

	// split q and gate (interleaved per head: [hd q | hd gate] * nHead)
	for h := range nHead {
		base := h * hd * 2
		q := s.q[h*hd : (h+1)*hd]
		g := s.attnG[h*hd : (h+1)*hd]
		copy(q, s.qkv[base:base+hd])
		copy(g, s.qkv[base+hd:base+2*hd])
		if err := compute.RMSNormInto(q, q, qNorm, cfg.RMSNormEps); err != nil {
			return nil, err
		}
	}

	for h := range nKV {
		k := s.k[h*hd : (h+1)*hd]
		if err := compute.RMSNormInto(k, k, kNorm, cfg.RMSNormEps); err != nil {
			return nil, err
		}
	}

	compute.ApplyRoPEHeadsPartial(s.q[:nHead*hd], nHead, hd, nRot, pos, cfg.RopeFreqBase)
	compute.ApplyRoPEHeadsPartial(s.k[:kRows], nKV, hd, nRot, pos, cfg.RopeFreqBase)

	// indexer sparse selection
	sel, err := m.qsaSelect(layer, lt, x, pos)
	if err != nil {
		return nil, err
	}

	m.cache.AppendQSA(layer, s.k[:kRows], s.v[:vRows])
	seq := m.cache.qsaN[layer]
	kvK := m.cache.qsaK[layer]
	kvV := m.cache.qsaV[layer]

	scale := float32(1 / math.Sqrt(float64(hd)))
	out := s.tmp[:nHead*hd]
	clear(out)
	reps := nHead / nKV

	if reps < 1 {
		reps = 1
	}

	for h := range nHead {
		kvh := h / reps
		q := s.q[h*hd : (h+1)*hd]
		scores := make([]float32, len(sel))
		maxS := float32(-math.MaxFloat32)
		for i, t := range sel {
			if t < 0 || t >= seq {
				scores[i] = float32(-math.MaxFloat32 / 4)
				continue
			}

			k := kvK[t*kRows+kvh*hd : t*kRows+kvh*hd+hd]
			dot := float32(0)
			for j := range hd {
				dot += q[j] * k[j]
			}

			scores[i] = dot * scale
			if scores[i] > maxS {
				maxS = scores[i]
			}
		}

		sum := float32(0)
		for i := range scores {
			scores[i] = float32(math.Exp(float64(scores[i] - maxS)))
			sum += scores[i]
		}

		inv := 1 / sum
		oh := out[h*hd : (h+1)*hd]
		for i, t := range sel {
			if t < 0 || t >= seq {
				continue
			}

			w := scores[i] * inv
			v := kvV[t*kRows+kvh*hd : t*kRows+kvh*hd+hd]
			for j := range hd {
				oh[j] += w * v[j]
			}
		}

		// output gate
		g := s.attnG[h*hd : (h+1)*hd]
		for j := range hd {
			oh[j] *= sigmoid(g[j])
		}
	}

	if err := m.matmul(lt.qsa.attnOut, emb, nHead*hd, out, s.block); err != nil {
		return nil, err
	}

	return append([]float32(nil), s.block...), nil
}

func (m *Model) qsaSelect(layer int, lt layerTensors, x []float32, pos int) ([]int, error) {
	cfg := m.cfg
	kpool := cfg.CompressRatios[layer]
	if kpool <= 0 {
		kpool = 1
	}

	idxDim := cfg.IndexerKeyLen
	nIdxH := cfg.IndexerHeads

	if err := m.matmul(lt.qsa.idxKProj, idxDim, cfg.EmbeddingDim, x, m.scratch.idxK[:idxDim]); err != nil {
		return nil, err
	}
	m.cache.AppendIndexerK(layer, m.scratch.idxK[:idxDim])

	if err := m.matmul(lt.qsa.idxQProj, nIdxH*idxDim, cfg.EmbeddingDim, x, m.scratch.idxQ[:nIdxH*idxDim]); err != nil {
		return nil, err
	}

	qNorm, err := m.weights.Floats(lt.qsa.idxQNorm)
	if err != nil {
		return nil, err
	}

	kNorm, err := m.weights.Floats(lt.qsa.idxKNorm)
	if err != nil {
		return nil, err
	}

	for h := range nIdxH {
		qh := m.scratch.idxQ[h*idxDim : (h+1)*idxDim]
		if err := compute.RMSNormInto(qh, qh, qNorm, cfg.RMSNormEps); err != nil {
			return nil, err
		}
		compute.ApplyRoPEPartial(qh, pos, cfg.RopeFreqBase, min(cfg.RopeDim, idxDim))
	}

	n := m.cache.idxN[layer]
	keys := m.cache.idxK[layer]
	nPool := (n + kpool - 1) / kpool
	if nPool < 1 {
		nPool = 1
	}

	type scored struct {
		pool  int
		score float32
	}
	pools := make([]scored, 0, nPool)
	scale := float32(1 / math.Sqrt(float64(idxDim)))

	for p := 0; p < nPool; p++ {
		start := p * kpool
		end := min(start+kpool, n)

		if start >= end {
			continue
		}

		pooled := make([]float32, idxDim)
		for t := start; t < end; t++ {
			k := keys[t*idxDim : (t+1)*idxDim]
			for j := range idxDim {
				pooled[j] += k[j]
			}
		}

		invN := 1 / float32(end-start)
		for j := range pooled {
			pooled[j] *= invN
		}

		if err := compute.RMSNormInto(pooled, pooled, kNorm, cfg.RMSNormEps); err != nil {
			return nil, err
		}

		// rotate pooled key to first member position
		compute.ApplyRoPEPartial(pooled, start, cfg.RopeFreqBase, min(cfg.RopeDim, idxDim))

		sc := float32(0)
		for h := range nIdxH {
			qh := m.scratch.idxQ[h*idxDim : (h+1)*idxDim]
			dot := float32(0)
			for j := range idxDim {
				dot += qh[j] * pooled[j]
			}

			if dot < 0 {
				dot = 0 // relu like lightning indexer
			}
			sc += dot * scale
		}
		pools = append(pools, scored{pool: p, score: sc})
	}

	nTop := min(cfg.IndexerTopK/kpool, len(pools))

	sort.Slice(pools, func(i, j int) bool {
		return pools[i].score > pools[j].score
	})
	pools = pools[:nTop]

	sel := make([]int, 0, nTop*kpool+kpool)
	seen := map[int]struct{}{}
	add := func(t int) {
		if t < 0 || t >= n {
			return
		}

		if _, ok := seen[t]; ok {
			return
		}

		seen[t] = struct{}{}
		sel = append(sel, t)
	}

	for _, p := range pools {
		start := p.pool * kpool
		for t := 0; t < kpool; t++ {
			add(start + t)
		}
	}

	// local tail: last (kpool-1) tokens
	tail := kpool - 1
	for t := n - tail; t < n; t++ {
		add(t)
	}

	if len(sel) == 0 {
		add(n - 1)
	}

	return sel, nil
}
