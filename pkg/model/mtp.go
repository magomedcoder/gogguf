package model

// MTPModel is an optional draft / next-token prediction head (qwen4exp)
type MTPModel interface {
	HasMTP() bool

	SetMTPEnabled(on bool)

	MTPEnabled() bool

	// ForwardMTP runs the draft head using the last trunk HC residual
	ForwardMTP(tokenID int, hiddenHC []float32, pos int) ([]float32, error)

	LastHCFlat() []float32
}
