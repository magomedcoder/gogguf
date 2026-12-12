package moe

import (
	"math"
	"testing"
)

func TestRouteSigmoidBiasSelectionOnly(t *testing.T) {
	logits := []float32{0, 0, 0, 10} // expert 3 wins on unbiased sigmoid
	bias := []float32{5, 0, 0, 0}    // bias steers selection to expert 0
	cp := append([]float32(nil), logits...)
	idxs, w := Route(cp, RouteParams{
		K:      1,
		Gating: GatingSigmoid,
		Bias:   bias,
	})
	if len(idxs) != 1 || idxs[0] != 0 {
		t.Fatalf("idxs=%v want [0]", idxs)
	}

	// weight must be unbiased sigmoid(0)=0.5, not sigmoid(0)+5
	want := float32(1 / (1 + math.Exp(0)))
	if math.Abs(float64(w[0]-want)) > 1e-5 {
		t.Fatalf("weight=%v want unbiased %v", w[0], want)
	}
}

func TestRouteGroupMask(t *testing.T) {
	// 4 experts, 2 groups of 2. Prefer group 1 via scores, then pick top-1
	logits := []float32{10, 9, 1, 0}
	idxs, _ := Route(append([]float32(nil), logits...), RouteParams{
		K:          1,
		Gating:     GatingSoftmax,
		NGroups:    2,
		GroupsUsed: 1,
	})
	if len(idxs) != 1 || idxs[0] != 0 {
		t.Fatalf("idxs=%v want expert 0 from winning group", idxs)
	}

	// Bias after gating flips group winner to group 1 (experts 2,3)
	logits = []float32{2, 1, 2, 1}
	bias := []float32{-10, -10, 10, 10}
	idxs, _ = Route(append([]float32(nil), logits...), RouteParams{
		K:          2,
		Gating:     GatingSoftmax,
		Bias:       bias,
		NGroups:    2,
		GroupsUsed: 1,
	})
	if len(idxs) != 2 || idxs[0] != 2 || idxs[1] != 3 {
		t.Fatalf("idxs=%v want [2 3] from biased group", idxs)
	}
}
