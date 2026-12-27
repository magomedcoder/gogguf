package vec

import (
	"math"
	"testing"
)

func TestScoresQKIntoMatchesDot(t *testing.T) {
	for _, headDim := range []int{1, 4, 7, 8, 12, 64, 128} {
		for _, nKeys := range []int{1, 2, 5, 33} {
			kStride := headDim + 3
			kOff := 2
			q := make([]float32, headDim)
			k := make([]float32, kOff+(nKeys-1)*kStride+headDim)
			dst := make([]float32, nKeys)
			for i := range q {
				q[i] = float32(i%9)*0.1 - 0.4
			}

			for i := range k {
				k[i] = float32(i%11)*0.07 - 0.3
			}

			const scale = float32(0.125)
			ScoresQKInto(dst, q, k, kOff, kStride, headDim, nKeys, scale)
			for key := range nKeys {
				off := kOff + key*kStride
				want := Dot(q, k[off:off+headDim]) * scale
				if math.Abs(float64(dst[key]-want)) > 1e-5*(1+math.Abs(float64(want))) {
					t.Fatalf("headDim=%d nKeys=%d t=%d got=%v want=%v", headDim, nKeys, key, dst[key], want)
				}
			}
		}
	}
}

func BenchmarkScoresQK(b *testing.B) {
	const headDim, nKeys, nKV = 128, 512, 8
	kStride := nKV * headDim
	q := make([]float32, headDim)
	k := make([]float32, nKeys*kStride)
	dst := make([]float32, nKeys)
	for i := range q {
		q[i] = 0.01
	}

	for i := range k {
		k[i] = 0.02
	}

	b.ResetTimer()
	for range b.N {
		ScoresQKInto(dst, q, k, 0, kStride, headDim, nKeys, 0.088388)
	}
}

func BenchmarkScoresQKGo(b *testing.B) {
	const headDim, nKeys, nKV = 128, 512, 8
	kStride := nKV * headDim
	q := make([]float32, headDim)
	k := make([]float32, nKeys*kStride)
	dst := make([]float32, nKeys)
	for i := range q {
		q[i] = 0.01
	}
	
	for i := range k {
		k[i] = 0.02
	}

	b.ResetTimer()
	for range b.N {
		scoresQKGo(dst, q, k, 0, kStride, headDim, nKeys, 0.088388)
	}
}
