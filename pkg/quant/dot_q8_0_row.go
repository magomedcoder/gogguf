package quant

// DotRowQ8_0Fast dots a full Q8_0 weight row (blocksPerRow blocks) with vec [cols].
// Caller must guarantee raw length and cols = blocksPerRow * QK8_0.
func DotRowQ8_0Fast(raw []byte, vec []float32, blocksPerRow int) float32 {
	return dotRowQ8_0(raw, vec, blocksPerRow)
}

var dotRowQ8_0 = dotRowQ8_0Go

func dotRowQ8_0Go(raw []byte, vec []float32, blocksPerRow int) float32 {
	var sum float32
	for b := range blocksPerRow {
		sum += dotBlockQ8_0(raw[b*BlockQ8_0Size:], vec[b*QK8_0:])
	}

	return sum
}
