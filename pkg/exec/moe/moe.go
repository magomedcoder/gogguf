package moe

import (
	"container/heap"
	"math"
	"slices"

	"github.com/magomedcoder/gogguf/pkg/compute"
)

// GatingFunc selects how router logits become expert probabilities.
type GatingFunc int

const (
	GatingSoftmax GatingFunc = iota
	GatingSigmoid
)

// RouteParams configures DeepSeek-V2/V3-style MoE selection (llama.cpp build_moe_ffn).
type RouteParams struct {
	K           int
	NormWeights bool
	WScale      float32
	Gating      GatingFunc
	Bias        []float32 // exp_probs_b; selection only, not combination weights
	NGroups     int       // expert_group_count; <=1 disables group filter
	GroupsUsed  int       // expert_group_used_count
}

// TopKSoftmax selects top-k experts after softmax on router logits.
// logits are overwritten with softmax probabilities.
// normWeights: true - renorm top-k weights; false - raw softmax probs (Qwen3MoE / DeepSeek).
// wScale scales weights (expert_weights_scale); 0 and 1 mean no scaling.
func TopKSoftmax(logits []float32, k int, normWeights bool, wScale float32) (idxs []int, weights []float32) {
	return Route(logits, RouteParams{
		K:           k,
		NormWeights: normWeights,
		WScale:      wScale,
		Gating:      GatingSoftmax,
	})
}

// Route selects top-k experts. logits are overwritten with gated probabilities.
// Combination weights are always the unbiased gated probs at the selected indices (bias and group mask affect ranking only).
func Route(logits []float32, p RouteParams) (idxs []int, weights []float32) {
	n := len(logits)
	if n == 0 || p.K <= 0 {
		return nil, nil
	}

	k := p.K
	if k > n {
		k = n
	}

	switch p.Gating {
	case GatingSigmoid:
		for i, v := range logits {
			logits[i] = 1 / (1 + float32(math.Exp(float64(-v))))
		}
	default:
		compute.SoftmaxInPlace(logits)
	}

	probs := logits
	sel := probs
	if len(p.Bias) == n || (p.NGroups > 1 && p.GroupsUsed > 0 && p.NGroups <= n && n%p.NGroups == 0) {
		sel = make([]float32, n)
		copy(sel, probs)
		if len(p.Bias) == n {
			for i := range sel {
				sel[i] += p.Bias[i]
			}
		}
		
		if p.NGroups > 1 && p.GroupsUsed > 0 && p.NGroups <= n && n%p.NGroups == 0 {
			maskGroups(sel, p.NGroups, p.GroupsUsed)
		}
	}

	idxs = topKIndices(sel, k)

	weights = make([]float32, k)
	var sum float32
	for i, id := range idxs {
		weights[i] = probs[id]
		sum += weights[i]
	}

	if p.NormWeights && sum > 0 {
		inv := 1 / sum
		for i := range weights {
			weights[i] *= inv
		}
	}

	if p.WScale != 0 && p.WScale != 1 {
		for i := range weights {
			weights[i] *= p.WScale
		}
	}

	return idxs, weights
}

// maskGroups keeps only the top GroupsUsed expert groups (llama.cpp DeepSeek-V3).
// Group score = sum of the top-2 selection scores inside the group.
func maskGroups(sel []float32, nGroups, groupsUsed int) {
	n := len(sel)
	per := n / nGroups
	if per < 1 || groupsUsed <= 0 {
		return
	}
	if groupsUsed >= nGroups {
		return
	}

	type gs struct {
		g     int
		score float32
	}

	scores := make([]gs, nGroups)
	for g := range nGroups {
		base := g * per
		var b0, b1 float32 = float32(math.Inf(-1)), float32(math.Inf(-1))
		for j := range per {
			v := sel[base+j]
			if v > b0 {
				b1 = b0
				b0 = v
			} else if v > b1 {
				b1 = v
			}
		}

		s := b0
		if per > 1 && !math.IsInf(float64(b1), -1) {
			s += b1
		}

		scores[g] = gs{g: g, score: s}
	}

	slices.SortFunc(scores, func(a, b gs) int {
		if a.score > b.score {
			return -1
		}

		if a.score < b.score {
			return 1
		}

		return a.g - b.g
	})

	keep := make([]bool, nGroups)
	for i := 0; i < groupsUsed; i++ {
		keep[scores[i].g] = true
	}
	
	neg := float32(math.Inf(-1))
	for g := range nGroups {
		if keep[g] {
			continue
		}
		base := g * per
		for j := range per {
			sel[base+j] = neg
		}
	}
}

func topKIndices(probs []float32, k int) []int {
	n := len(probs)
	if k >= n {
		idxs := make([]int, n)
		for i := range idxs {
			idxs[i] = i
		}
		sortExpertIndices(idxs, probs)
		return idxs
	}

	// Full sort when k is a large fraction of n; otherwise partial heap select.
	if k*4 >= n {
		idxs := make([]int, n)
		for i := range idxs {
			idxs[i] = i
		}
		sortExpertIndices(idxs, probs)
		return idxs[:k]
	}

	h := expertRankHeap{probs: probs}
	for i := range n {
		if len(h.ids) < k {
			heap.Push(&h, i)
			continue
		}

		if compareExpertRank(probs, i, h.ids[0]) < 0 {
			h.ids[0] = i
			heap.Fix(&h, 0)
		}
	}

	idxs := make([]int, len(h.ids))
	for i := len(h.ids) - 1; i >= 0; i-- {
		idxs[i] = heap.Pop(&h).(int)
	}
	sortExpertIndices(idxs, probs)

	return idxs
}

func sortExpertIndices(idxs []int, probs []float32) {
	slices.SortFunc(idxs, func(a, b int) int {
		return compareExpertRank(probs, a, b)
	})
}

// Higher prob first; ties broken by lower expert index.
func compareExpertRank(probs []float32, a, b int) int {
	if probs[a] > probs[b] {
		return -1
	}

	if probs[a] < probs[b] {
		return 1
	}

	return a - b
}

type expertRankHeap struct {
	probs []float32
	ids   []int
}

func (h *expertRankHeap) Len() int {
	return len(h.ids)
}

// Root = worst kept expert (lowest rank).
func (h *expertRankHeap) Less(i, j int) bool {
	return compareExpertRank(h.probs, h.ids[i], h.ids[j]) > 0
}

func (h *expertRankHeap) Swap(i, j int) {
	h.ids[i], h.ids[j] = h.ids[j], h.ids[i]
}

func (h *expertRankHeap) Push(x any) {
	h.ids = append(h.ids, x.(int))
}

func (h *expertRankHeap) Pop() any {
	old := h.ids
	n := len(old)
	x := old[n-1]
	h.ids = old[:n-1]
	return x
}
