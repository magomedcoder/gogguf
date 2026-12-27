package attention

import (
	"math"
	"testing"

	"github.com/magomedcoder/gogguf/pkg/compute/vec"
)

func TestAttentionHeadDim128MatchesScalarPath(t *testing.T) {
	nHeads, nKV, headDim, seq := 4, 2, 128, 17
	qDim := nHeads * headDim
	kvDim := nKV * headDim
	q := make([]float32, qDim)
	k := make([]float32, seq*kvDim)
	v := make([]float32, seq*kvDim)
	for i := range q {
		q[i] = float32(i%13)*0.03 - 0.2
	}

	for i := range k {
		k[i] = float32((i*3)%17)*0.02 - 0.15
		v[i] = float32((i*5)%19)*0.02 - 0.1
	}

	got := make([]float32, qDim)
	scores := make([]float32, seq)
	if err := AttentionScoresInto(got, q, k, v, scores, seq, nHeads, nKV, headDim); err != nil {
		t.Fatal(err)
	}

	scale := float32(1 / math.Sqrt(float64(headDim)))
	group := nHeads / nKV
	want := make([]float32, qDim)
	hs := make([]float32, seq)
	for h := range nHeads {
		kvHead := h / group
		qOff := h * headDim
		for tok := range seq {
			kOff := tok*kvDim + kvHead*headDim
			hs[tok] = vec.Dot(q[qOff:qOff+headDim], k[kOff:kOff+headDim]) * scale
		}

		SoftmaxInPlace(hs)
		outOff := h * headDim
		for i := range headDim {
			var sum float32
			for tok := range seq {
				sum += hs[tok] * v[tok*kvDim+kvHead*headDim+i]
			}
			want[outOff+i] = sum
		}
	}

	var maxAbs float64
	for i := range want {
		d := math.Abs(float64(got[i] - want[i]))
		if d > maxAbs {
			maxAbs = d
		}
	}
	if maxAbs > 1e-4 {
		t.Fatalf("maxAbs=%v got0=%v want0=%v", maxAbs, got[0], want[0])
	}
}

func TestAttentionBatchHeadDim128MatchesSerial(t *testing.T) {
	nHeads, nKV, headDim := 4, 2, 128
	past, batch := 3, 5
	total := past + batch
	qDim := nHeads * headDim
	kvDim := nKV * headDim

	q := make([]float32, batch*qDim)
	k := make([]float32, total*kvDim)
	v := make([]float32, total*kvDim)
	for i := range q {
		q[i] = float32(i%13)*0.03 - 0.2
	}

	for i := range k {
		k[i] = float32((i*3)%17)*0.02 - 0.15
		v[i] = float32((i*5)%19)*0.02 - 0.1
	}

	dstB := make([]float32, batch*qDim)
	scores := make([]float32, total)
	if err := AttentionScoresBatchCausalInto(dstB, q, k, v, scores, past, batch, nHeads, nKV, headDim); err != nil {
		t.Fatal(err)
	}

	dst1 := make([]float32, qDim)
	sc1 := make([]float32, total)
	for b := range batch {
		causal := past + b + 1
		if err := AttentionScoresInto(dst1, q[b*qDim:(b+1)*qDim], k[:causal*kvDim], v[:causal*kvDim], sc1, causal, nHeads, nKV, headDim); err != nil {
			t.Fatal(err)
		}
		
		for i := range qDim {
			if math.Abs(float64(dstB[b*qDim+i]-dst1[i])) > 1e-4 {
				t.Fatalf("b=%d i=%d batch=%v serial=%v", b, i, dstB[b*qDim+i], dst1[i])
			}
		}
	}
}
