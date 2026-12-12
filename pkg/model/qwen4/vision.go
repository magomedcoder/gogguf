package qwen4

import (
	"fmt"

	"github.com/magomedcoder/gogguf/pkg/model/mmproj"
)

// VisionAdapter is the shared CLIP/mmproj adapter
type VisionAdapter = mmproj.Adapter

// LoadVisionMMProj opens a CLIP/mmproj GGUF alongside the text model
func LoadVisionMMProj(path string) (*VisionAdapter, error) {
	return mmproj.Load(path)
}

// AttachVision registers an mmproj adapter on the model
func (m *Model) AttachVision(v *VisionAdapter) {
	m.vision = v
}

// AttachVisionMMProj loads a CLIP/mmproj GGUF and attaches it (model.VisionCapable).
func (m *Model) AttachVisionMMProj(path string) error {
	v, err := LoadVisionMMProj(path)
	if err != nil {
		return err
	}
	m.AttachVision(v)

	return nil
}

// HasVision reports whether an mmproj is attached
func (m *Model) HasVision() bool {
	return m.vision != nil
}

// EncodeImageTokens projects image bytes to visual token embeddings [n_tok][projDim]
func (m *Model) EncodeImageTokens(imageBytes []byte) ([][]float32, error) {
	if m.vision == nil {
		return nil, fmt.Errorf("qwen4: no mmproj attached")
	}

	return m.vision.Encode(imageBytes)
}
