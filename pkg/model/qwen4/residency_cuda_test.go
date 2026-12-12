//go:build cuda

package qwen4_test

import (
	"os"
	"testing"

	"github.com/magomedcoder/gogguf/pkg/device"
	"github.com/magomedcoder/gogguf/pkg/format"
	"github.com/magomedcoder/gogguf/pkg/model/qwen4"
	"github.com/magomedcoder/gogguf/pkg/weights"
)

func TestCUDAPartialOffloadSmoke(t *testing.T) {
	g, err := device.OpenCUDA()
	if err != nil {
		t.Skip("CUDA unavailable:", err)
	}

	path := os.Getenv("GOGGUF_QWEN4_GGUF")
	if path == "" {
		path = "./models/micro-qwen4exp-realqsa-Q4_K_M.gguf"
	}

	if _, err := os.Stat(path); err != nil {
		t.Skip("qwen4 GGUF missing")
	}

	mr, err := format.OpenFileMapped(path)
	if err != nil {
		t.Fatal(err)
	}
	defer mr.Close()

	m, err := qwen4.Load(weights.New(mr.Reader), g, 999, 0, 1)
	if err != nil {
		_ = g.Close()
		t.Fatal(err)
	}
	defer m.Close()

	t.Log("offload:", m.GPUOffloadStatus())

	if _, err := m.Forward([]int{1, 2}, 0); err != nil {
		t.Fatal(err)
	}
}
