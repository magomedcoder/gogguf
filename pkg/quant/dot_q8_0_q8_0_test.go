package quant

import (
	"encoding/binary"
	"math"
	"testing"
)

func TestQuantizeQ8_0RoundTrip(t *testing.T) {
	x := make([]float32, QK8_0)
	for i := range x {
		x[i] = float32(i-16) * 0.37
	}

	dst := make([]byte, BlockQ8_0Size)
	if err := QuantizeQ8_0Into(dst, x, QK8_0); err != nil {
		t.Fatal(err)
	}

	got, err := DequantBlockQ8_0(dst)
	if err != nil {
		t.Fatal(err)
	}

	for i := range QK8_0 {
		if math.Abs(float64(got[i]-x[i])) > 0.4 { // ~1/127 scale
			t.Fatalf("i=%d got=%v want≈%v", i, got[i], x[i])
		}
	}
}

func TestDotQ8_0Q8_0MatchesFloat(t *testing.T) {
	w := make([]byte, BlockQ8_0Size)
	binary.LittleEndian.PutUint16(w[0:2], 0x3c00) // d=1
	for i := range QK8_0 {
		w[2+i] = byte(int8(i - 16))
	}

	x := make([]float32, QK8_0)
	for i := range x {
		x[i] = float32(i%7)*0.15 - 0.4
	}

	xQ := make([]byte, BlockQ8_0Size)
	if err := QuantizeQ8_0Into(xQ, x, QK8_0); err != nil {
		t.Fatal(err)
	}

	got := DotBlockQ8_0Q8_0Fast(w, xQ)
	wantF, err := DotBlockQ8_0(w, x)
	if err != nil {
		t.Fatal(err)
	}

	// Q8*Q8 vs float·Q8: small quantization noise on x
	if math.Abs(float64(got-wantF)) > 0.5 {
		t.Fatalf("q8q8=%v float=%v", got, wantF)
	}
}

func TestQuantizeQ8_0AVX2MatchesRoundTrip(t *testing.T) {
	const n = 8 * QK8_0
	x := make([]float32, n)
	for i := range x {
		x[i] = float32((i*17)%31-15) * 0.11
	}

	dst := make([]byte, (n/QK8_0)*BlockQ8_0Size)
	if err := QuantizeQ8_0Into(dst, x, n); err != nil {
		t.Fatal(err)
	}

	got, err := DequantQ8_0(dst, n)
	if err != nil {
		t.Fatal(err)
	}

	for i := range n {
		if math.Abs(float64(got[i]-x[i])) > 0.4 {
			t.Fatalf("i=%d got=%v want≈%v", i, got[i], x[i])
		}
	}
}

func TestGemmQ8_0Q8_0Tile4MatchesGemv(t *testing.T) {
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
	got := make([]float32, nBatch*outStride)
	GemmQ8_0Q8_0Tile4(w, xQ, nBlocks, wStride, wStride, nBatch, got, outStride)
	for b := range nBatch {
		var tile [4]float32
		GemvQ8_0Q8_0Tile4(w, xQ[b*wStride:], nBlocks, wStride, tile[:])
		for r := range 4 {
			if math.Abs(float64(got[b*outStride+r]-tile[r])) > 1e-4 {
				t.Fatalf("b=%d r=%d gemm=%v gemv=%v", b, r, got[b*outStride+r], tile[r])
			}
		}
	}
}

func TestGemvQ8_0Q8_0Tile4MatchesRows(t *testing.T) {
	const nBlocks = 8
	stride := nBlocks * BlockQ8_0Size
	w := make([]byte, 4*stride)
	x := make([]float32, nBlocks*QK8_0)
	for r := range 4 {
		for b := range nBlocks {
			off := r*stride + b*BlockQ8_0Size
			binary.LittleEndian.PutUint16(w[off:], 0x3c00)
			for i := range QK8_0 {
				w[off+2+i] = byte(int8((r+b+i)%9 - 4))
			}
		}
	}
	for i := range x {
		x[i] = float32(i%7)*0.15 - 0.4
	}

	xQ := make([]byte, nBlocks*BlockQ8_0Size)
	if err := QuantizeQ8_0Into(xQ, x, len(x)); err != nil {
		t.Fatal(err)
	}

	var tile [4]float32
	GemvQ8_0Q8_0Tile4(w, xQ, nBlocks, stride, tile[:])
	for r := range 4 {
		want := DotRowQ8_0Q8_0Fast(w[r*stride:], xQ, nBlocks)
		if math.Abs(float64(tile[r]-want)) > 1e-3 {
			t.Fatalf("row %d tile=%v row=%v", r, tile[r], want)
		}
	}
}

func TestDotRowQ8_0Q8_0(t *testing.T) {
	const nBlocks = 8
	w := make([]byte, nBlocks*BlockQ8_0Size)
	x := make([]float32, nBlocks*QK8_0)
	for b := range nBlocks {
		off := b * BlockQ8_0Size
		binary.LittleEndian.PutUint16(w[off:], 0x3c00)
		for i := range QK8_0 {
			w[off+2+i] = byte(int8((b+i)%9 - 4))
			x[b*QK8_0+i] = float32((b+i)%5)*0.2 - 0.4
		}
	}

	xQ := make([]byte, nBlocks*BlockQ8_0Size)
	if err := QuantizeQ8_0Into(xQ, x, len(x)); err != nil {
		t.Fatal(err)
	}

	got := DotRowQ8_0Q8_0Fast(w, xQ, nBlocks)
	var want float32
	for b := range nBlocks {
		want += DotBlockQ8_0Q8_0Fast(w[b*BlockQ8_0Size:], xQ[b*BlockQ8_0Size:])
	}

	if math.Abs(float64(got-want)) > 1e-3 {
		t.Fatalf("row=%v sumBlocks=%v", got, want)
	}
}

func TestFP32ToFP16RoundTrip(t *testing.T) {
	for _, v := range []float32{0, 1, -1, 0.5, 127, 0.0078125} {
		h := FP32ToFP16(v)
		got := FP16ToFP32(h)
		if math.Abs(float64(got-v)) > 0.01*math.Max(1, math.Abs(float64(v)))+1e-3 {
			t.Fatalf("%v -> %v", v, got)
		}
	}
}
