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

// GemvQ8_0Q8_0Tile4 writes 4 row dots of Q8_0 weights vs one Q8_0 activation row.
// stride is bytes between consecutive weight rows (blocksPerRow * BlockQ8_0Size).
func GemvQ8_0Q8_0Tile4(w []byte, xQ []byte, blocksPerRow, stride int, out []float32) {
	gemvQ8_0Q8_0Tile4(w, xQ, blocksPerRow, stride, out)
}

// GemmQ8_0Q8_0Tile4 writes 4 weight-row dots against nBatch quantized activation rows.
// xQ layout: token b at b*xStride. out layout: out[b*outStride+r] for r in 0..3.
func GemmQ8_0Q8_0Tile4(w, xQ []byte, blocksPerRow, wStride, xStride, nBatch int, out []float32, outStride int) {
	gemmQ8_0Q8_0Tile4(w, xQ, blocksPerRow, wStride, xStride, nBatch, out, outStride)
}

// Q8_0GEMVUsesQuantActs reports whether MatMulVec Q8_0 quantizes activations to Q8_0.
func Q8_0GEMVUsesQuantActs() bool {
	return q8GEMVQuantActs
}

var (
	dotBlockQ8_0Q8_0  = dotBlockQ8_0Q8_0Go
	dotRowQ8_0Q8_0    = dotRowQ8_0Q8_0Go
	gemvQ8_0Q8_0Tile4 = gemvQ8_0Q8_0Tile4Go
	gemmQ8_0Q8_0Tile4 = gemmQ8_0Q8_0Tile4Go
	q8GEMVQuantActs   bool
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

func gemvQ8_0Q8_0Tile4Go(w []byte, xQ []byte, blocksPerRow, stride int, out []float32) {
	out[0] = dotRowQ8_0Q8_0(w, xQ, blocksPerRow)
	out[1] = dotRowQ8_0Q8_0(w[stride:], xQ, blocksPerRow)
	out[2] = dotRowQ8_0Q8_0(w[2*stride:], xQ, blocksPerRow)
	out[3] = dotRowQ8_0Q8_0(w[3*stride:], xQ, blocksPerRow)
}

func gemmQ8_0Q8_0Tile4Go(w, xQ []byte, blocksPerRow, wStride, xStride, nBatch int, out []float32, outStride int) {
	var tile [4]float32
	for b := range nBatch {
		gemvQ8_0Q8_0Tile4(w, xQ[b*xStride:], blocksPerRow, wStride, tile[:])
		out[b*outStride+0] = tile[0]
		out[b*outStride+1] = tile[1]
		out[b*outStride+2] = tile[2]
		out[b*outStride+3] = tile[3]
	}
}
