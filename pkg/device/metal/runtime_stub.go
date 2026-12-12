//go:build darwin && !(metal && cgo)

package metal

// openGPU without metal+cgo: Open still builds on macOS, Ready() stays false.
func openGPU() (gpu, string, error) {
	return nil, "Metal (scaffold, macOS)", nil
}
