package quant

import (
	"encoding/binary"
	"fmt"
)

// BlockQ6_KSize - Q6_K block size in bytes
const BlockQ6_KSize = 210

// DequantBlockQ6_K dequantizes one Q6_K block to 256 float32
func DequantBlockQ6_K(block []byte) ([QK_K]float32, error) {
	if len(block) < BlockQ6_KSize {
		return [QK_K]float32{}, fmt.Errorf("quant: Q6_K block too short: %d bytes", len(block))
	}

	ql := block[0:128]
	qh := block[128:192]
	scBytes := block[192:208]
	d := FP16ToFP32(binary.LittleEndian.Uint16(block[208:210]))

	var out [QK_K]float32
	y := 0
	qlOff, qhOff, scOff := 0, 0, 0
	for n := 0; n < QK_K; n += 128 {
		for l := range 32 {
			is := l / 16
			q1 := int8((ql[qlOff+l+0]&0xF)|((qh[qhOff+l]>>0)&3)<<4) - 32
			q2 := int8((ql[qlOff+l+32]&0xF)|((qh[qhOff+l]>>2)&3)<<4) - 32
			q3 := int8((ql[qlOff+l+0]>>4)|((qh[qhOff+l]>>4)&3)<<4) - 32
			q4 := int8((ql[qlOff+l+32]>>4)|((qh[qhOff+l]>>6)&3)<<4) - 32
			out[y+l+0] = d * float32(int8(scBytes[scOff+is+0])) * float32(q1)
			out[y+l+32] = d * float32(int8(scBytes[scOff+is+2])) * float32(q2)
			out[y+l+64] = d * float32(int8(scBytes[scOff+is+4])) * float32(q3)
			out[y+l+96] = d * float32(int8(scBytes[scOff+is+6])) * float32(q4)
		}
		y += 128
		qlOff += 64
		qhOff += 32
		scOff += 8
	}

	return out, nil
}

// DequantQ6_KInto dequantizes Q6_K buffer to dst [n]
func DequantQ6_KInto(dst []float32, data []byte, n int) error {
	if n < 0 {
		return fmt.Errorf("quant: n=%d", n)
	}

	if n == 0 {
		return nil
	}

	if len(dst) < n {
		return fmt.Errorf("quant: dst too short")
	}

	want := (n + QK_K - 1) / QK_K * BlockQ6_KSize
	if len(data) < want {
		return fmt.Errorf("quant: insufficient Q6_K data: need %d, have %d", want, len(data))
	}

	for i := 0; i < n; i += QK_K {
		block, err := DequantBlockQ6_K(data[i/QK_K*BlockQ6_KSize:])
		if err != nil {
			return err
		}

		copy(dst[i:min(i+QK_K, n)], block[:min(QK_K, n-i)])
	}

	return nil
}

// DequantQ6_K dequantizes Q6_K buffer to n float32
func DequantQ6_K(data []byte, n int) ([]float32, error) {
	out := make([]float32, n)
	if err := DequantQ6_KInto(out, data, n); err != nil {
		return nil, err
	}

	return out, nil
}

// DotBlockQ6_K - dot product of Q6_K block with 256 float32 (fused; no temp [256]float32)
func DotBlockQ6_K(block []byte, x []float32) (float32, error) {
	if len(block) < BlockQ6_KSize {
		return 0, fmt.Errorf("quant: Q6_K block too short: %d bytes", len(block))
	}
	if len(x) < QK_K {
		return 0, fmt.Errorf("quant: vector shorter than Q6_K")
	}

	ql := block[0:128]
	qh := block[128:192]
	scBytes := block[192:208]
	d := FP16ToFP32(binary.LittleEndian.Uint16(block[208:210]))

	var sum float32
	y := 0
	qlOff, qhOff, scOff := 0, 0, 0
	for n := 0; n < QK_K; n += 128 {
		for l := range 32 {
			is := l / 16
			q1 := int8((ql[qlOff+l+0]&0xF)|((qh[qhOff+l]>>0)&3)<<4) - 32
			q2 := int8((ql[qlOff+l+32]&0xF)|((qh[qhOff+l]>>2)&3)<<4) - 32
			q3 := int8((ql[qlOff+l+0]>>4)|((qh[qhOff+l]>>4)&3)<<4) - 32
			q4 := int8((ql[qlOff+l+32]>>4)|((qh[qhOff+l]>>6)&3)<<4) - 32
			sum += d * float32(int8(scBytes[scOff+is+0])) * float32(q1) * x[y+l+0]
			sum += d * float32(int8(scBytes[scOff+is+2])) * float32(q2) * x[y+l+32]
			sum += d * float32(int8(scBytes[scOff+is+4])) * float32(q3) * x[y+l+64]
			sum += d * float32(int8(scBytes[scOff+is+6])) * float32(q4) * x[y+l+96]
		}
		y += 128
		qlOff += 64
		qhOff += 32
		scOff += 8
	}

	return sum, nil
}
