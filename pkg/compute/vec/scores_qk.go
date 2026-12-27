package vec

// ScoresQKInto writes dst[t] = scale * Dot(q[:headDim], k[kOff+t*kStride:][:headDim]) for t in [0,nKeys).
func ScoresQKInto(dst, q, k []float32, kOff, kStride, headDim, nKeys int, scale float32) {
	scoresQK(dst, q, k, kOff, kStride, headDim, nKeys, scale)
}

var scoresQK = scoresQKGo

func scoresQKGo(dst, q, k []float32, kOff, kStride, headDim, nKeys int, scale float32) {
	if nKeys <= 0 || headDim <= 0 {
		return
	}

	q = q[:headDim]
	for t := range nKeys {
		off := kOff + t*kStride
		dst[t] = Dot(q, k[off:off+headDim]) * scale
	}
}
