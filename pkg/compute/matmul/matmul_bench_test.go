package matmul

import "testing"

func BenchmarkMatMulVec(b *testing.B) {
	cols, rows := 1024, 512
	matrix := make([]float32, rows*cols)
	vec := make([]float32, cols)
	for i := range matrix {
		matrix[i] = 0.001
	}

	for i := range vec {
		vec[i] = 0.002
	}

	b.ResetTimer()
	for range b.N {
		_, _ = MatMulVec(matrix, rows, cols, vec)
	}
}

func BenchmarkMatMulVecQ8_0(b *testing.B) {
	cols, rows := 2048, 2048
	raw := make([]byte, rows*(cols/32)*34)
	vec := make([]float32, cols)
	out := make([]float32, rows)
	for i := range vec {
		vec[i] = 0.01
	}
	b.ResetTimer()

	for range b.N {
		_ = MatMulVecQ8_0Into(raw, rows, cols, vec, out)
	}
}

func BenchmarkMatMulMatQ8_0(b *testing.B) {
	cols, rows, batch := 2048, 2048, 32
	raw := make([]byte, rows*(cols/32)*34)
	x := make([]float32, batch*cols)
	out := make([]float32, batch*rows)
	for i := range x {
		x[i] = 0.01
	}
	b.ResetTimer()
	
	for range b.N {
		_ = MatMulMatQ8_0Into(raw, rows, cols, x, batch, out)
	}
}
