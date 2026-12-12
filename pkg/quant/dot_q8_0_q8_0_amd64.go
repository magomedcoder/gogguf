//go:build amd64

package quant

import "encoding/binary"

func init() {
	if cpuHasAVX2() {
		dotBlockQ8_0Q8_0 = dotBlockQ8_0Q8_0AVX2
		// Prefer block-AVX2 + Go row loop over full-row F16C asm: measured faster
		// on i5-14400F (avoids per-block VCVTPH2PS + serial hsum in one big kernel).
		dotRowQ8_0Q8_0 = dotRowQ8_0Q8_0AVX2Blocks
	}
	if cpuHasAVXVNNI() {
		dotBlockQ8_0Q8_0 = dotBlockQ8_0Q8_0VNNI
		dotRowQ8_0Q8_0 = dotRowQ8_0Q8_0VNNIBlocks
	}
}

func dotRowQ8_0Q8_0AVX2Blocks(wRow, xQ []byte, nBlocks int) float32 {
	var sum float32
	for b := range nBlocks {
		off := b * BlockQ8_0Size
		sum += dotBlockQ8_0Q8_0AVX2(wRow[off:], xQ[off:])
	}
	return sum
}

func dotRowQ8_0Q8_0VNNIBlocks(wRow, xQ []byte, nBlocks int) float32 {
	var sum float32
	for b := range nBlocks {
		off := b * BlockQ8_0Size
		sum += dotBlockQ8_0Q8_0VNNI(wRow[off:], xQ[off:])
	}
	return sum
}

func dotBlockQ8_0Q8_0AVX2(w, x []byte) float32 {
	dw := FP16ToFP32(binary.LittleEndian.Uint16(w[0:2]))
	dx := FP16ToFP32(binary.LittleEndian.Uint16(x[0:2]))
	sumi := dotQ8IntAVX2Asm(&w[2], &x[2])
	return float32(sumi) * dw * dx
}

func dotBlockQ8_0Q8_0VNNI(w, x []byte) float32 {
	dw := FP16ToFP32(binary.LittleEndian.Uint16(w[0:2]))
	dx := FP16ToFP32(binary.LittleEndian.Uint16(x[0:2]))
	sumi := dotQ8IntVNNIAsm(&w[2], &x[2])
	return float32(sumi) * dw * dx
}

func dotRowQ8_0Q8_0AVX2(wRow, xQ []byte, nBlocks int) float32 {
	if nBlocks == 0 {
		return 0
	}
	return dotRowQ8_0Q8_0AVX2Asm(&wRow[0], &xQ[0], nBlocks)
}

func dotRowQ8_0Q8_0VNNI(wRow, xQ []byte, nBlocks int) float32 {
	if nBlocks == 0 {
		return 0
	}
	return dotRowQ8_0Q8_0VNNIAsm(&wRow[0], &xQ[0], nBlocks)
}

//go:noescape
func cpuHasAVXVNNI() bool

//go:noescape
func dotQ8IntAVX2Asm(qw, qx *byte) int32

//go:noescape
func dotQ8IntVNNIAsm(qw, qx *byte) int32

//go:noescape
func dotRowQ8_0Q8_0AVX2Asm(w, x *byte, nBlocks int) float32

//go:noescape
func dotRowQ8_0Q8_0VNNIAsm(w, x *byte, nBlocks int) float32
