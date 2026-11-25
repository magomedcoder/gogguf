package server

import "testing"

func TestBaseGenerateParamsFrequencyNotRepeat(t *testing.T) {
	freq := 0.8
	pres := -0.5
	p := baseGenerateParams(16, 0, nil, nil, nil, &freq, &pres, nil, nil)
	if p.RepeatPenalty != 1 {
		t.Fatalf("API must not map frequency_penalty to RepeatPenalty: got %v", p.RepeatPenalty)
	}

	if p.FrequencyPenalty != 0.8 {
		t.Fatalf("FrequencyPenalty = %v, want 0.8", p.FrequencyPenalty)
	}

	if p.PresencePenalty != -0.5 {
		t.Fatalf("PresencePenalty = %v, want -0.5", p.PresencePenalty)
	}

	// clamp −2..2
	hi := 9.0
	lo := -9.0
	p = baseGenerateParams(8, 0, nil, nil, nil, &hi, &lo, nil, nil)
	if p.FrequencyPenalty != 2 || p.PresencePenalty != -2 {
		t.Fatalf("clamp: freq=%v presence=%v", p.FrequencyPenalty, p.PresencePenalty)
	}

	// nil -> off
	p = baseGenerateParams(8, 0, nil, nil, nil, nil, nil, nil, nil)
	if p.FrequencyPenalty != 0 || p.PresencePenalty != 0 || p.RepeatPenalty != 1 {
		t.Fatalf("nil penalties: %+v", p)
	}
}
