//go:build amd64

package quant

// Float DotRow stays on per-block AVX2 (dotBlockQ8_0): full-row F16C asm was measured ~5-6* slower on i5-14400F. Keep F16C detect symbol for experiments

func init() {
	_ = cpuHasF16C
	_ = dotRowQ8_0FloatAVX2Asm
}

//go:noescape
func cpuHasF16C() bool

//go:noescape
func dotRowQ8_0FloatAVX2Asm(raw *byte, x *float32, nBlocks int) float32
