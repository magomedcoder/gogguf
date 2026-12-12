package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"runtime/pprof"
	"time"

	"github.com/magomedcoder/gogguf"
	"github.com/magomedcoder/gogguf/pkg/debug/profile"
	"github.com/magomedcoder/gogguf/pkg/model"
)

const profileUsage = `profile - wall-clock op breakdown for prefill/decode (vs llama.cpp diagnosis)

Usage:
  tools profile -m model.gguf -p "prompt" [-n 64] [-ngl 0] [--json]
  tools profile -m model.gguf -p "..." -n 64 --cpuprofile=cpu.pprof --layers

`

func runProfile(args []string) error {
	fs := flag.NewFlagSet("profile", flag.ContinueOnError)
	modelPath := fs.String("m", "", "path to GGUF file")
	prompt := fs.String("p", "Hello, how are you?", "prompt text")
	maxTokens := fs.Int("n", 64, "decode tokens to measure")
	ngl := fs.Int("ngl", 0, "GPU layers (0 = CPU)")
	nBatch := fs.Int("b", 32, "prefill chunk size")
	fs.IntVar(nBatch, "n-batch", 32, "alias for -b")
	ctxLen := fs.Int("c", 0, "max GPU KV length (0 = auto)")
	dev := fs.String("dev", "", "GPU device id(s)")
	tensorSplit := fs.String("tensor-split", "", "layer proportions per device")
	chat := fs.Bool("chat", false, "wrap prompt in chat template")
	thinking := fs.Bool("thinking", false, "Qwen3 thinking mode (with --chat)")
	jsonOut := fs.Bool("json", false, "JSON report")
	showLayers := fs.Bool("layers", false, "include per-layer wall times")
	cpuProfile := fs.String("cpuprofile", "", "write pprof CPU profile to file")
	memProfile := fs.String("memprofile", "", "write pprof heap profile to file after run")
	warmup := fs.Int("warmup", 1, "warmup runs (not profiled)")

	fs.Usage = func() {
		fmt.Fprint(os.Stderr, profileUsage)
		fs.PrintDefaults()
	}
	if err := fs.Parse(args); err != nil {
		return err
	}

	if *modelPath == "" {
		fs.Usage()
		return fmt.Errorf("specify model via -m")
	}

	devices, tsplit, err := gogguf.ParseGPUDevices(*dev, *tensorSplit)
	if err != nil {
		return err
	}

	engine, err := gogguf.LoadMapped(*modelPath, gogguf.LoadOptions{
		NGL:         *ngl,
		GPUMaxSeq:   *ctxLen,
		NBatch:      *nBatch,
		GPUDevices:  devices,
		TensorSplit: tsplit,
	})
	if err != nil {
		return err
	}
	defer engine.Close()

	promptText, err := resolveBenchPrompt(engine, *prompt, *chat, *thinking)
	if err != nil {
		return err
	}

	prof := profile.New()
	setter, ok := engine.Model.(model.ProfilerSetter)
	if !ok {
		return fmt.Errorf("profile: architecture %q does not support SetProfiler (wired for qwen3)", engine.Architecture())
	}
	setter.SetProfiler(prof)

	ctx, err := engine.NewContext()
	if err != nil {
		return err
	}

	for range *warmup {
		if _, err := runProfileOnce(ctx, promptText, *maxTokens, nil); err != nil {
			return fmt.Errorf("warmup: %w", err)
		}
	}

	if *cpuProfile != "" {
		f, err := os.Create(*cpuProfile)
		if err != nil {
			return err
		}
		defer f.Close()

		if err := pprof.StartCPUProfile(f); err != nil {
			return err
		}

		defer pprof.StopCPUProfile()
	}

	prof.Reset()
	prof.Enable(true)
	wall0 := time.Now()
	bench, err := runProfileOnce(ctx, promptText, *maxTokens, prof)
	wall := time.Since(wall0)
	prof.Enable(false)
	if err != nil {
		return err
	}

	if *memProfile != "" {
		f, err := os.Create(*memProfile)
		if err != nil {
			return err
		}
		defer f.Close()

		_ = pprof.WriteHeapProfile(f)
	}

	meta := profile.Meta{
		NGL:    *ngl,
		NBatch: *nBatch,
	}
	rep := prof.Snapshot(meta)
	if !*showLayers {
		rep.Layers = nil
	}

	if *jsonOut {
		out := map[string]any{
			"model":         *modelPath,
			"arch":          engine.Architecture(),
			"prompt_tokens": bench.promptTokens,
			"decode_tokens": bench.decodeTokens,
			"prefill_ms":    round2(bench.prefillMS),
			"decode_ms":     round2(bench.decodeMS),
			"wall_ms":       round2(float64(wall.Milliseconds())),
			"prefill_tps":   round2(bench.prefillTPS),
			"decode_tps":    round2(bench.decodeTPS),
			"profile":       rep,
			"hints":         rep.FormatHints(),
		}
		enc := json.NewEncoder(os.Stdout)
		enc.SetIndent("", "  ")
		return enc.Encode(out)
	}

	fmt.Printf("Model: %s (%s)\n", *modelPath, engine.Architecture())
	if *ngl > 0 {
		fmt.Printf("GPU offload: %d layers\n", *ngl)
	} else {
		fmt.Println("Device: CPU")
	}

	fmt.Printf("Prefill (%d tok): %.1f ms (%.1f tok/s)\n", bench.promptTokens, bench.prefillMS, bench.prefillTPS)
	fmt.Printf("Decode (%d tok): %.1f ms (%.1f tok/s)\n", bench.decodeTokens, bench.decodeMS, bench.decodeTPS)
	fmt.Printf("Wall: %.1f ms\n", float64(wall.Milliseconds()))
	if *cpuProfile != "" {
		fmt.Printf("CPU pprof: %s  (go tool pprof -http=:8080 %s)\n", *cpuProfile, *cpuProfile)
	}

	if err := rep.WriteText(os.Stdout); err != nil {
		return err
	}

	if hints := rep.FormatHints(); hints != "" {
		fmt.Fprintln(os.Stdout, "\nHints")
		fmt.Fprint(os.Stdout, hints)
	}

	return nil
}

type profileBench struct {
	promptTokens int
	decodeTokens int
	prefillMS    float64
	decodeMS     float64
	prefillTPS   float64
	decodeTPS    float64
}

func runProfileOnce(ctx *gogguf.Context, prompt string, maxTokens int, prof *profile.Collector) (profileBench, error) {
	if prof != nil {
		prof.SetPhase(profile.PhasePrefill)
	}

	t0 := time.Now()
	sess, err := ctx.StartGeneration(prompt)
	if err != nil {
		return profileBench{}, err
	}
	prefillDur := time.Since(t0)

	if prof != nil {
		prof.SetPhase(profile.PhaseDecode)
	}

	t1 := time.Now()
	decodeTokens := 0
	for range maxTokens {
		id, err := sess.DecodeStep(gogguf.Greedy)
		if err != nil {
			return profileBench{}, err
		}

		if id < 0 {
			break
		}
		decodeTokens++
	}

	decodeDur := time.Since(t1)

	promptTokens := sess.PromptTokenCount()
	prefillMS := durationMS(prefillDur)
	decodeMS := durationMS(decodeDur)
	prefillTPS, decodeTPS := 0.0, 0.0
	if prefillMS > 0 && promptTokens > 0 {
		prefillTPS = float64(promptTokens) / (prefillMS / 1000)
	}

	if decodeMS > 0 && decodeTokens > 0 {
		decodeTPS = float64(decodeTokens) / (decodeMS / 1000)
	}

	return profileBench{
		promptTokens: promptTokens,
		decodeTokens: decodeTokens,
		prefillMS:    prefillMS,
		decodeMS:     decodeMS,
		prefillTPS:   prefillTPS,
		decodeTPS:    decodeTPS,
	}, nil
}
