package vec

import "math"

// SiLUInPlace x[i] = x[i] / (1 + exp(-x[i]))
func SiLUInPlace(x []float32) {
	for i, v := range x {
		x[i] = v / (1 + float32(math.Exp(float64(-v))))
	}
}
