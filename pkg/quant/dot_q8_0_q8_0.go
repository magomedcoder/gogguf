package quant

import "encoding/binary"

// DotBlockQ8_0Q8_0Fast dots two Q8_0 blocks: sum(qw*qx)*dw*dx.
// Caller must guarantee both slices are at least BlockQ8_0Size.
func DotBlockQ8_0Q8_0Fast(w, x []byte) float32 {
	return dotBlockQ8_0Q8_0(w, x)
}

// DotRowQ8_0Q8_0Fast dots a weight row against a quantized activation row.
func DotRowQ8_0Q8_0Fast(wRow, xQ []byte, blocksPerRow int) float32 {
	return dotRowQ8_0Q8_0(wRow, xQ, blocksPerRow)
}

var (
	dotBlockQ8_0Q8_0 = dotBlockQ8_0Q8_0Go
	dotRowQ8_0Q8_0   = dotRowQ8_0Q8_0Go
)

func dotBlockQ8_0Q8_0Go(w, x []byte) float32 {
	dw := FP16ToFP32(binary.LittleEndian.Uint16(w[0:2]))
	dx := FP16ToFP32(binary.LittleEndian.Uint16(x[0:2]))
	qw := w[2:]
	qx := x[2:]
	var sum int32
	for i := range QK8_0 {
		sum += int32(int8(qw[i])) * int32(int8(qx[i]))
	}

	return float32(sum) * dw * dx
}

func dotRowQ8_0Q8_0Go(wRow, xQ []byte, blocksPerRow int) float32 {
	var sum float32
	for b := range blocksPerRow {
		off := b * BlockQ8_0Size
		sum += dotBlockQ8_0Q8_0(wRow[off:], xQ[off:])
	}

	return sum
}
