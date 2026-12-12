package runtime

import (
	"fmt"

	"github.com/magomedcoder/gogguf/pkg/model"
)

func attachMMProj(m model.Model, path string) error {
	vc, ok := m.(model.VisionCapable)
	if !ok {
		return fmt.Errorf("runtime: mmproj is not supported for %T", m)
	}

	return vc.AttachVisionMMProj(path)
}
