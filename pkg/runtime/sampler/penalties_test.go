package sampler

import "testing"

func TestApplyPresencePenalty(t *testing.T) {
	logits := []float32{2, 1, 3}
	ApplyPresencePenalty(logits, []int{2, 2}, 0.5)
	if logits[2] != 2.5 {
		t.Fatalf("presence: logits[2]=%v, want 2.5", logits[2])
	}

	if logits[0] != 2 || logits[1] != 1 {
		t.Fatalf("other tokens: %v", logits)
	}
}

func TestApplyFrequencyPenalty(t *testing.T) {
	logits := []float32{2, 1, 3}
	ApplyFrequencyPenalty(logits, []int{2, 2, 2}, 0.5)
	if logits[2] != 1.5 { // 3 - 3*0.5
		t.Fatalf("frequency: logits[2]=%v, want 1.5", logits[2])
	}
	if logits[0] != 2 || logits[1] != 1 {
		t.Fatalf("unseen tokens must not change: %v", logits)
	}

	// penalty == 0 is a no-op
	before := []float32{1, 2, 3}
	got := append([]float32(nil), before...)
	ApplyFrequencyPenalty(got, []int{0, 0}, 0)
	for i := range before {
		if got[i] != before[i] {
			t.Fatalf("penalty=0: logits[%d]=%v, want %v", i, got[i], before[i])
		}
	}

	// negative penalty boosts frequent tokens
	logits = []float32{0, 0, 0}
	ApplyFrequencyPenalty(logits, []int{1, 1}, -1)
	if logits[1] != 2 {
		t.Fatalf("negative frequency: logits[1]=%v, want 2", logits[1])
	}
}

func TestApplyLogitBias(t *testing.T) {
	logits := []float32{0, 1, 2}
	ApplyLogitBias(logits, map[int]float32{1: 5, 9: 1})
	if logits[1] != 6 {
		t.Fatalf("bias: logits[1]=%v, want 6", logits[1])
	}

	if logits[0] != 0 || logits[2] != 2 {
		t.Fatalf("other: %v", logits)
	}
}

func TestApplyRepeatPenalty(t *testing.T) {
	logits := []float32{2, 1, 3}
	history := []int{2}

	ApplyRepeatPenalty(logits, history, 2, 64)

	if logits[2] >= 3 {
		t.Fatalf("repeated token 2 must be penalized, logits[2]=%v", logits[2])
	}

	if logits[0] != 2 || logits[1] != 1 {
		t.Fatalf("non-repeated tokens must not change: %v", logits)
	}
}

func TestApplyRepeatPenaltyDisabled(t *testing.T) {
	logits := []float32{2, 1, 3}
	want := []float32{2, 1, 3}
	ApplyRepeatPenalty(logits, []int{2}, 1, 64)
	for i := range want {
		if logits[i] != want[i] {
			t.Fatalf("penalty=1: logits[%d]=%v, want %v", i, logits[i], want[i])
		}
	}
}

func TestApplyMinP(t *testing.T) {
	logits := []float32{0, 0, 10}
	ApplyMinP(logits, 0.5)

	if logits[2] <= -1e9 {
		t.Fatal("token with max prob must not be filtered")
	}

	if logits[0] > -1e9 || logits[1] > -1e9 {
		t.Fatalf("weak tokens must be filtered: %v", logits)
	}
}

func TestMinPInChain(t *testing.T) {
	logits := []float32{10, 9, 0, -10}

	s := New(Config{
		Temp: 1,
		MinP: 0.5,
		Seed: 1,
	})
	for range 50 {
		got := s(logits)
		if got > 1 {
			t.Fatalf("min-p filtered weak tokens but selected index %d", got)
		}
	}
}
