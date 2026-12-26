package quant

import (
	"encoding/binary"
	"math"
	"testing"
)

func TestQ8Q8RowMatchesScalar(t *testing.T) {
	const nBlocks = 64
	raw := make([]byte, nBlocks*BlockQ8_0Size)
	x := make([]float32, nBlocks*QK8_0)
	for b := range nBlocks {
		binary.LittleEndian.PutUint16(raw[b*BlockQ8_0Size:], 0x3c00)
		for i := range QK8_0 {
			raw[b*BlockQ8_0Size+2+i] = byte(int8((b+i)%9 - 4))
			x[b*QK8_0+i] = float32((b+i)%7)*0.15 - 0.4
		}
	}

	xQ := make([]byte, nBlocks*BlockQ8_0Size)
	if err := QuantizeQ8_0Into(xQ, x, len(x)); err != nil {
		t.Fatal(err)
	}

	got := DotRowQ8_0Q8_0Fast(raw, xQ, nBlocks)
	var want float32
	for b := range nBlocks {
		want += dotBlockQ8_0Q8_0Go(raw[b*BlockQ8_0Size:], xQ[b*BlockQ8_0Size:])
	}
	
	if math.Abs(float64(got-want)) > 1e-3 {
		t.Fatalf("asm/simd row=%v scalar=%v", got, want)
	}
}
