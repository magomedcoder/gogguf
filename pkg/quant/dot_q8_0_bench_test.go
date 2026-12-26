package quant

import (
	"encoding/binary"
	"testing"
)

func BenchmarkDotBlockQ8_0(b *testing.B) {
	var block [BlockQ8_0Size]byte
	block[2] = 1
	block[3] = 2
	x := make([]float32, QK8_0)
	for i := range x {
		x[i] = 0.01
	}

	b.ResetTimer()
	for range b.N {
		_, _ = DotBlockQ8_0(block[:], x)
	}
}

func BenchmarkDotRowQ8_0(b *testing.B) {
	const nBlocks = 64
	raw := make([]byte, nBlocks*BlockQ8_0Size)
	x := make([]float32, nBlocks*QK8_0)
	for bIdx := range nBlocks {
		binary.LittleEndian.PutUint16(raw[bIdx*BlockQ8_0Size:], 0x3c00)
	}

	for i := range x {
		x[i] = 0.1
	}

	b.ResetTimer()

	for range b.N {
		_ = DotRowQ8_0Fast(raw, x, nBlocks)
	}
}

func BenchmarkQuantizeQ8_0(b *testing.B) {
	const n = 2048
	x := make([]float32, n)
	for i := range x {
		x[i] = float32(i%17)*0.1 - 0.8
	}

	dst := make([]byte, (n/QK8_0)*BlockQ8_0Size)
	b.ResetTimer()
	for range b.N {
		_ = QuantizeQ8_0Into(dst, x, n)
	}
}

func BenchmarkDotRowQ8_0Q8_0(b *testing.B) {
	const nBlocks = 64
	raw := make([]byte, nBlocks*BlockQ8_0Size)
	x := make([]float32, nBlocks*QK8_0)
	for bIdx := range nBlocks {
		binary.LittleEndian.PutUint16(raw[bIdx*BlockQ8_0Size:], 0x3c00)
		for i := range QK8_0 {
			raw[bIdx*BlockQ8_0Size+2+i] = byte(int8(i%7 - 3))
			x[bIdx*QK8_0+i] = 0.1
		}
	}

	xQ := make([]byte, nBlocks*BlockQ8_0Size)
	_ = QuantizeQ8_0Into(xQ, x, len(x))
	b.ResetTimer()
	for range b.N {
		_ = DotRowQ8_0Q8_0Fast(raw, xQ, nBlocks)
	}
}

func BenchmarkGemvQ8_0Q8_0Tile4(b *testing.B) {
	const nBlocks = 64
	stride := nBlocks * BlockQ8_0Size
	raw := make([]byte, 4*stride)
	x := make([]float32, nBlocks*QK8_0)
	for i := range x {
		x[i] = 0.1
	}
	
	xQ := make([]byte, stride)
	_ = QuantizeQ8_0Into(xQ, x, len(x))
	var out [4]float32
	b.ResetTimer()
	for range b.N {
		GemvQ8_0Q8_0Tile4(raw, xQ, nBlocks, stride, out[:])
	}
}
