package rope

import (
	"math"
	"sync"
)

// RoPECosSin fills cos/sin tables for ApplyRoPEHeads (len >= headDim/2)
func RoPECosSin(cos, sin []float32, headDim, pos int, freqBase float32) {
	RoPECosSinScaled(cos, sin, headDim, pos, freqBase, RoPEScale{})
}

type ropeTableKey struct {
	nRot, pos                 int
	freqBase, freqScale, attn float32
}

var ropeTableMu sync.Mutex
var ropeTableCache struct {
	key ropeTableKey
	cos []float32
	sin []float32
	has bool
}

// RoPECosSinScaled like RoPECosSin with LongRoPE / freq_scale / attn_factor
func RoPECosSinScaled(cos, sin []float32, nRot, pos int, freqBase float32, scale RoPEScale) {
	half := nRot / 2
	if len(cos) < half || len(sin) < half {
		return
	}

	freqScale, attnFactor, factors := scale.normalized()
	if len(factors) == 0 {
		key := ropeTableKey{nRot: nRot, pos: pos, freqBase: freqBase, freqScale: freqScale, attn: attnFactor}
		ropeTableMu.Lock()
		if ropeTableCache.has && ropeTableCache.key == key && len(ropeTableCache.cos) >= half {
			copy(cos[:half], ropeTableCache.cos[:half])
			copy(sin[:half], ropeTableCache.sin[:half])
			ropeTableMu.Unlock()
			return
		}
		ropeTableMu.Unlock()
	}

	n := float64(nRot)
	p := float64(pos)
	fb := float64(freqBase)
	fs := float64(freqScale)
	af := float64(attnFactor)

	for i := range half {
		ff := 1.0
		if i < len(factors) && factors[i] != 0 {
			ff = float64(factors[i])
		}

		theta := fs * p * math.Pow(fb, -2*float64(i)/n) / ff
		cos[i] = float32(math.Cos(theta) * af)
		sin[i] = float32(math.Sin(theta) * af)
	}

	if len(factors) == 0 {
		ropeTableMu.Lock()
		if cap(ropeTableCache.cos) < half {
			ropeTableCache.cos = make([]float32, half)
			ropeTableCache.sin = make([]float32, half)
		} else {
			ropeTableCache.cos = ropeTableCache.cos[:half]
			ropeTableCache.sin = ropeTableCache.sin[:half]
		}

		copy(ropeTableCache.cos, cos[:half])
		copy(ropeTableCache.sin, sin[:half])

		ropeTableCache.key = ropeTableKey{nRot: nRot, pos: pos, freqBase: freqBase, freqScale: freqScale, attn: attnFactor}
		ropeTableCache.has = true
		ropeTableMu.Unlock()
	}
}
