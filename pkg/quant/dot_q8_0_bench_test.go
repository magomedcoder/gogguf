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
