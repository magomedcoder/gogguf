//go:build amd64

package quant

import "encoding/binary"

func init() {
	if cpuHasAVX2() && cpuHasF16C() {
		dotBlockQ8_0Q8_0 = dotBlockQ8_0Q8_0AVX2
		dotRowQ8_0Q8_0 = dotRowQ8_0Q8_0AVX2
		gemvQ8_0Q8_0Tile4 = gemvQ8_0Q8_0Tile4AVX2
		gemmQ8_0Q8_0Tile4 = gemmQ8_0Q8_0Tile4AVX2
		q8GEMVQuantActs = true
	}
	if cpuHasAVXVNNI() && cpuHasF16C() {
		dotBlockQ8_0Q8_0 = dotBlockQ8_0Q8_0VNNI
		dotRowQ8_0Q8_0 = dotRowQ8_0Q8_0VNNI
		gemvQ8_0Q8_0Tile4 = gemvQ8_0Q8_0Tile4VNNI
		gemmQ8_0Q8_0Tile4 = gemmQ8_0Q8_0Tile4VNNI
		q8GEMVQuantActs = true
	}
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

func gemvQ8_0Q8_0Tile4AVX2(w []byte, xQ []byte, nBlocks, stride int, out []float32) {
	if nBlocks == 0 {
		out[0], out[1], out[2], out[3] = 0, 0, 0, 0
		return
	}
	gemvQ8_0Q8_0Tile4AVX2Asm(&w[0], &xQ[0], nBlocks, stride, &out[0])
}

func gemvQ8_0Q8_0Tile4VNNI(w []byte, xQ []byte, nBlocks, stride int, out []float32) {
	if nBlocks == 0 {
		out[0], out[1], out[2], out[3] = 0, 0, 0, 0
		return
	}
	gemvQ8_0Q8_0Tile4VNNIAsm(&w[0], &xQ[0], nBlocks, stride, &out[0])
}

func gemmQ8_0Q8_0Tile4AVX2(w, xQ []byte, nBlocks, wStride, xStride, nBatch int, out []float32, outStride int) {
	if nBlocks == 0 || nBatch == 0 {
		for b := range nBatch {
			out[b*outStride+0] = 0
			out[b*outStride+1] = 0
			out[b*outStride+2] = 0
			out[b*outStride+3] = 0
		}
		return
	}

	gemmQ8_0Q8_0Tile4AVX2Asm(&w[0], &xQ[0], nBlocks, wStride, xStride, nBatch, &out[0], outStride)
}

func gemmQ8_0Q8_0Tile4VNNI(w, xQ []byte, nBlocks, wStride, xStride, nBatch int, out []float32, outStride int) {
	if nBlocks == 0 || nBatch == 0 {
		for b := range nBatch {
			out[b*outStride+0] = 0
			out[b*outStride+1] = 0
			out[b*outStride+2] = 0
			out[b*outStride+3] = 0
		}
		return
	}
	
	gemmQ8_0Q8_0Tile4VNNIAsm(&w[0], &xQ[0], nBlocks, wStride, xStride, nBatch, &out[0], outStride)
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

//go:noescape
func gemvQ8_0Q8_0Tile4AVX2Asm(w, x *byte, nBlocks, stride int, out *float32)

//go:noescape
func gemvQ8_0Q8_0Tile4VNNIAsm(w, x *byte, nBlocks, stride int, out *float32)

//go:noescape
func gemmQ8_0Q8_0Tile4AVX2Asm(w, x *byte, nBlocks, wStride, xStride, nBatch int, out *float32, outStride int)

//go:noescape
func gemmQ8_0Q8_0Tile4VNNIAsm(w, x *byte, nBlocks, wStride, xStride, nBatch int, out *float32, outStride int)
