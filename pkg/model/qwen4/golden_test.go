package qwen4_test

import (
	"bytes"
	"image"
	"image/color"
	"image/png"
	"os"
	"path/filepath"
	"testing"

	"github.com/magomedcoder/gogguf/pkg/format"
	"github.com/magomedcoder/gogguf/pkg/model/qwen4"
	"github.com/magomedcoder/gogguf/pkg/weights"
)

func microPath(t *testing.T) string {
	t.Helper()
	if p := os.Getenv("GOGGUF_QWEN4_GGUF"); p != "" {
		return p
	}

	candidates := []string{
		filepath.Join("models", "micro-qwen4exp-realqsa-Q4_K_M.gguf"),
		filepath.Join("..", "..", "models", "micro-qwen4exp-realqsa-Q4_K_M.gguf"),
		"./models/micro-qwen4exp-realqsa-Q4_K_M.gguf",
	}

	for _, c := range candidates {
		if _, err := os.Stat(c); err == nil {
			return c
		}
	}
	t.Skip("set GOGGUF_QWEN4_GGUF or place models/micro-qwen4exp-realqsa-Q4_K_M.gguf")

	return ""
}

// TestGoldenLoadAndGreedySmoke loads qwen4exp and runs a short greedy forward.
// Pair with llama.cpp: llama-cli -m $GGUF -n 8 --temp 0 -p "Hello" and compare token IDs.
func TestGoldenLoadAndGreedySmoke(t *testing.T) {
	path := microPath(t)
	mr, err := format.OpenFileMapped(path)
	if err != nil {
		t.Fatal(err)
	}
	defer mr.Close()

	m, err := qwen4.Load(weights.New(mr.Reader), nil, 0, 0, 4)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()

	cfg := m.Config()
	if cfg.HCCount < 2 || cfg.ExpertCount == 0 {
		t.Fatalf("unexpected cfg: hc=%d experts=%d", cfg.HCCount, cfg.ExpertCount)
	}

	prompt := []int{1, 2, 3, 4, 5}
	logits, err := m.Forward(prompt, 0)
	if err != nil {
		t.Fatal(err)
	}
	if len(logits) != cfg.VocabSize {
		t.Fatalf("logits len=%d vocab=%d", len(logits), cfg.VocabSize)
	}

	// Determinism: same prompt twice -> same argmax
	m.ResetCache()
	logits2, err := m.Forward(prompt, 0)
	if err != nil {
		t.Fatal(err)
	}

	a1, a2 := argmax(logits), argmax(logits2)
	if a1 != a2 {
		t.Fatalf("non-deterministic greedy: %d vs %d", a1, a2)
	}

	t.Logf("greedy argmax=%d layers=%d n_batch=%d offload=%s", a1, cfg.NumLayers, m.PrefillBatchSize(), m.GPUOffloadStatus())
}

func TestVisionMMProjEncode(t *testing.T) {
	mm := os.Getenv("GOGGUF_QWEN4_MMPROJ")
	if mm == "" {
		mm = "./models/micro-qwen4exp-realqsa-mmproj.gguf"
	}

	if _, err := os.Stat(mm); err != nil {
		t.Skip("mmproj not found")
	}

	v, err := qwen4.LoadVisionMMProj(mm)
	if err != nil {
		t.Fatal(err)
	}
	defer v.Close()

	img := image.NewRGBA(image.Rect(0, 0, 8, 8))
	for y := range 8 {
		for x := range 8 {
			img.Set(x, y, color.RGBA{
				R: uint8(x * 20),
				G: uint8(y * 20),
				B: 128,
				A: 255,
			})
		}
	}

	var buf bytes.Buffer
	if err := png.Encode(&buf, img); err != nil {
		t.Fatal(err)
	}

	toks, err := v.Encode(buf.Bytes())
	if err != nil {
		t.Fatal(err)
	}

	if len(toks) == 0 {
		t.Fatal("no visual tokens")
	}

	if len(toks[0]) != v.ProjDim() {
		t.Fatalf("proj dim %d want %d", len(toks[0]), v.ProjDim())
	}

	t.Logf("visual tokens=%d dim=%d", len(toks), len(toks[0]))
}

func argmax(v []float32) int {
	best, bi := v[0], 0
	for i := 1; i < len(v); i++ {
		if v[i] > best {
			best, bi = v[i], i
		}
	}

	return bi
}
