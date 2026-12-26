package quant

import (
	"encoding/binary"
	"fmt"
	"math"
)

// QuantizeQ8_0Into packs float32 x[n] into Q8_0 blocks in dst.
// n must be a multiple of QK8_0. dst must hold (n/QK8_0)*BlockQ8_0Size bytes.
func QuantizeQ8_0Into(dst []byte, x []float32, n int) error {
	if n < 0 || n%QK8_0 != 0 {
		return fmt.Errorf("quant: QuantizeQ8_0 n=%d not multiple of %d", n, QK8_0)
	}

	blocks := n / QK8_0
	want := blocks * BlockQ8_0Size
	if len(dst) < want {
		return fmt.Errorf("quant: QuantizeQ8_0 dst too short")
	}

	if len(x) < n {
		return fmt.Errorf("quant: QuantizeQ8_0 x too short")
	}

	if blocks == 0 {
		return nil
	}

	quantizeQ8_0Blocks(dst, x, blocks)
	return nil
}

var quantizeQ8_0Blocks = quantizeQ8_0BlocksGo

func quantizeQ8_0BlocksGo(dst []byte, x []float32, blocks int) {
	for b := range blocks {
		quantizeBlockQ8_0(dst[b*BlockQ8_0Size:], x[b*QK8_0:])
	}
}

func quantizeBlockQ8_0(dst []byte, x []float32) {
	amax := float32(0)
	for i := range QK8_0 {
		v := x[i]
		if v < 0 {
			v = -v
		}

		if v > amax {
			amax = v
		}
	}

	d := amax / 127
	id := float32(0)
	if d > 0 {
		id = 1 / d
	}

	binary.LittleEndian.PutUint16(dst[0:2], FP32ToFP16(d))

	for i := range QK8_0 {
		// nearest int in [-127, 127] without math.Round
		v := int(x[i]*id + copysignHalf(x[i]))
		if v > 127 {
			v = 127
		} else if v < -127 {
			v = -127
		}

		dst[2+i] = byte(int8(v))
	}
}

func copysignHalf(x float32) float32 {
	if x >= 0 {
		return 0.5
	}

	return -0.5
}

// FP32ToFP16 converts float32 to IEEE half (round-to-nearest-even for normals).
func FP32ToFP16(f float32) uint16 {
	bits := math.Float32bits(f)
	sign := uint16((bits >> 16) & 0x8000)
	exp := int((bits>>23)&0xff) - 127 + 15
	mant := bits & 0x7fffff

	if exp <= 0 {
		if exp < -10 {
			return sign
		}
		mant |= 0x800000
		t := 14 - exp
		mant = (mant + (1 << (t - 1))) >> t
		return sign | uint16(mant)
	}
	if exp >= 31 {
		return sign | 0x7c00 // Inf
	}

	return sign | uint16(exp<<10) | uint16((mant+0x1000)>>13)
}
