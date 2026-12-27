//go:build amd64

package quant

import (
	"encoding/binary"
	"math"
	"testing"
)

func TestGemmQ8_0Q8_0Tile4AsmMatchesGemv(t *testing.T) {
	if !cpuHasAVX2() || !cpuHasF16C() {
		t.Skip("AVX2+F16C required")
	}

	const nBlocks, nBatch = 8, 5
	wStride := nBlocks * BlockQ8_0Size
	w := make([]byte, 4*wStride)
	x := make([]float32, nBatch*nBlocks*QK8_0)
	for r := range 4 {
		for b := range nBlocks {
			off := r*wStride + b*BlockQ8_0Size
			binary.LittleEndian.PutUint16(w[off:], 0x3c00)
			for i := range QK8_0 {
				w[off+2+i] = byte(int8((r+b+i)%9 - 4))
			}
		}
	}
	
	for i := range x {
		x[i] = float32(i%7)*0.15 - 0.4
	}

	xQ := make([]byte, nBatch*wStride)
	for b := range nBatch {
		if err := QuantizeQ8_0Into(xQ[b*wStride:], x[b*nBlocks*QK8_0:], nBlocks*QK8_0); err != nil {
			t.Fatal(err)
		}
	}

	const outStride = 7
	gotAVX := make([]float32, nBatch*outStride)
	gemmQ8_0Q8_0Tile4AVX2Asm(&w[0], &xQ[0], nBlocks, wStride, wStride, nBatch, &gotAVX[0], outStride)
	for b := range nBatch {
		var tile [4]float32
		gemvQ8_0Q8_0Tile4Go(w, xQ[b*wStride:], nBlocks, wStride, tile[:])
		for r := range 4 {
			if math.Abs(float64(gotAVX[b*outStride+r]-tile[r])) > 1e-4 {
				t.Fatalf("avx2 b=%d r=%d gemm=%v gemv=%v", b, r, gotAVX[b*outStride+r], tile[r])
			}
		}
	}

	if cpuHasAVXVNNI() {
		gotVNNI := make([]float32, nBatch*outStride)
		gemmQ8_0Q8_0Tile4VNNIAsm(&w[0], &xQ[0], nBlocks, wStride, wStride, nBatch, &gotVNNI[0], outStride)
		for b := range nBatch {
			var tile [4]float32
			gemvQ8_0Q8_0Tile4Go(w, xQ[b*wStride:], nBlocks, wStride, tile[:])
			for r := range 4 {
				if math.Abs(float64(gotVNNI[b*outStride+r]-tile[r])) > 1e-4 {
					t.Fatalf("vnni b=%d r=%d gemm=%v gemv=%v", b, r, gotVNNI[b*outStride+r], tile[r])
				}
			}
		}
	}
}
