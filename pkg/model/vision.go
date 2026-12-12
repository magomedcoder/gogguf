package model

// VisionCapable is implemented by architectures that can attach a CLIP/mmproj GGUF and encode image bytes to visual token embeddings.
type VisionCapable interface {
	HasVision() bool

	AttachVisionMMProj(path string) error

	EncodeImageTokens(imageBytes []byte) ([][]float32, error)
}

// VisualPrefill runs the transformer on precomputed embeddings (e.g. visual tokens) starting at startPos; returns last-step logits. Used to inject mmproj output into KV.
type VisualPrefill interface {
	ForwardEmbeddings(embs [][]float32, startPos int) ([]float32, error)
}
