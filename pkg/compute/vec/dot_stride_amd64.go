//go:build amd64

package vec

func init() {
	if HasAVX2() {
		dotStrideBlock = dotStrideBlockAVX2
		scoresQK = scoresQKAVX2
	}
}

func dotStrideBlockAVX2(dst, weights, v []float32, vOff, vStride, n int) {
	d := len(dst)
	clear(dst)
	if n <= 0 || d == 0 || n > len(weights) {
		return
	}

	d8 := d &^ 7
	if d8 > 0 {
		dotStrideBlockAVX2Asm(&dst[0], d8, &weights[0], &v[vOff], vStride, n)
	}

	for i := d8; i < d; i++ {
		var sum float32
		for t := range n {
			sum += weights[t] * v[vOff+t*vStride+i]
		}
		dst[i] = sum
	}
}

func scoresQKAVX2(dst, q, k []float32, kOff, kStride, headDim, nKeys int, scale float32) {
	if nKeys <= 0 || headDim <= 0 {
		return
	}

	d8 := headDim &^ 7
	if d8 == 0 {
		scoresQKGo(dst, q, k, kOff, kStride, headDim, nKeys, scale)
		return
	}

	scoresQKAVX2Asm(&dst[0], &q[0], &k[kOff], kStride, d8, nKeys, scale)
	if d8 == headDim {
		return
	}

	for t := range nKeys {
		off := kOff + t*kStride
		var extra float32
		for i := d8; i < headDim; i++ {
			extra += q[i] * k[off+i]
		}
		dst[t] += extra * scale
	}
}

//go:noescape
func dotStrideBlockAVX2Asm(dst *float32, d int, weights *float32, v *float32, vStride, n int)

//go:noescape
func scoresQKAVX2Asm(dst *float32, q *float32, k *float32, kStride, headDim, nKeys int, scale float32)
