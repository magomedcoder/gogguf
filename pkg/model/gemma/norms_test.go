package gemma

import "testing"

func TestAddOneInPlace(t *testing.T) {
	w := []float32{0.1, -0.5, 0}
	addOneInPlace(w)
	want := []float32{1.1, 0.5, 1}
	for i := range want {
		if w[i] != want[i] {
			t.Fatalf("[%d]=%v want %v", i, w[i], want[i])
		}
	}
}
