//go:build amd64

package quant

func init() {
	if cpuHasAVX2() && cpuHasF16C() {
		quantizeQ8_0Blocks = quantizeQ8_0BlocksAVX2
	}
}

func quantizeQ8_0BlocksAVX2(dst []byte, x []float32, blocks int) {
	quantizeRowQ8_0AVX2Asm(&dst[0], &x[0], blocks)
}

//go:noescape
func quantizeRowQ8_0AVX2Asm(dst *byte, x *float32, nBlocks int)
