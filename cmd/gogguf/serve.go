package main

import (
	"context"
	"flag"
	"fmt"
	"os"
	"os/signal"
	"strings"

	"github.com/magomedcoder/gogguf"
	"github.com/magomedcoder/gogguf/pkg/server"
)

// stringList accumulates repeated flag values (e.g. -m a -m b).
type stringList []string

func (s *stringList) String() string {
	return strings.Join(*s, ",")
}

func (s *stringList) Set(v string) error {
	*s = append(*s, v)
	return nil
}

func runServe(args []string) error {
	fs := flag.NewFlagSet("serve", flag.ContinueOnError)
	var modelPaths stringList
	fs.Var(&modelPaths, "m", "path to GGUF file (repeatable for multi-model)")
	var hfRepo string
	fs.StringVar(&hfRepo, "hf", "", "Hugging Face repo[:quant], e.g. Qwen/Qwen3-4B-GGUF:Q8_0 (single model only)")
	fs.StringVar(&hfRepo, "hf-repo", "", "alias for -hf")
	host := fs.String("host", "127.0.0.1:8000", "HTTP server address")
	ngl := fs.Int("ngl", 0, nglUsage)
	nBatch := fs.Int("b", 32, "prefill chunk size (n_batch); dense=GEMM; MoE/MLA=serial tok/chunk; SWA=windowed")
	fs.IntVar(nBatch, "n-batch", 32, "alias for -b")
	dev := fs.String("dev", "", "GPU for offload: \"1\" or \"0,1\" (multi-GPU layer split)")
	tensorSplit := fs.String("tensor-split", "", "layer proportions per device with -dev 0,1, e.g. 0.6,0.4")
	mtp := fs.Bool("mtp", false, "qwen4exp: enable MTP draft head")
	mmproj := fs.String("mmproj", "", "qwen4exp: path to CLIP/mmproj GGUF")
	apiKey := fs.String("api-key", "", "API key (Bearer / X-API-Key); empty = no auth")
	rateLimit := fs.Int("rate-limit", 0, "requests per minute per IP (0 = unlimited)")

	if err := fs.Parse(args); err != nil {
		return err
	}

	devices, tsplit, err := gogguf.ParseGPUDevices(*dev, *tensorSplit)
	if err != nil {
		return err
	}

	paths, err := resolveServeModelPaths(modelPaths, hfRepo)
	if err != nil {
		return fmt.Errorf("%w\nusage: gogguf serve -m file.gguf [-m other.gguf]|-hf owner/repo[:quant] [--host 127.0.0.1:8000]", err)
	}

	loadOpts := gogguf.LoadOptions{
		NGL:         *ngl,
		NBatch:      *nBatch,
		GPUDevices:  devices,
		TensorSplit: tsplit,
		EnableMTP:   *mtp,
		MMProj:      *mmproj,
	}

	specs := make([]server.ModelSpec, 0, len(paths))
	engines := make([]*gogguf.Engine, 0, len(paths))
	for _, path := range paths {
		engine, err := gogguf.LoadMapped(path, loadOpts)
		if err != nil {
			for _, e := range engines {
				_ = e.Close()
			}
			return err
		}
		engines = append(engines, engine)
		specs = append(specs, server.ModelSpec{Engine: engine, Path: path})
	}
	defer func() {
		for _, e := range engines {
			_ = e.Close()
		}
	}()

	srv, err := server.NewMulti(specs, server.Options{
		APIKey:             *apiKey,
		RateLimitPerMinute: *rateLimit,
	})
	if err != nil {
		return err
	}

	ctx, stop := signal.NotifyContext(context.Background(), append([]os.Signal{os.Interrupt}, extraShutdownSignals()...)...)
	defer stop()

	fmt.Fprintf(os.Stderr, "gogguf serve: %s (models: %s)", *host, strings.Join(paths, ", "))
	if *ngl > 0 && len(engines) > 0 {
		fmt.Fprintf(os.Stderr, " GPU offload: %d layers on %s", *ngl, engines[0].GPUDescription())
	}

	if *nBatch > 1 && len(engines) > 0 {
		if eff := engines[0].PrefillBatchSize(); eff < *nBatch {
			fmt.Fprintf(os.Stderr, " n_batch=%d(requested %d; arch clamp)", eff, *nBatch)
		} else {
			fmt.Fprintf(os.Stderr, " n_batch=%d", eff)
		}
	}

	if *apiKey != "" {
		fmt.Fprintf(os.Stderr, " api-key=on")
	}

	if *rateLimit > 0 {
		fmt.Fprintf(os.Stderr, " rate-limit=%d/min", *rateLimit)
	}

	fmt.Fprintln(os.Stderr)

	return srv.Run(ctx, *host)
}

// resolveServeModelPaths returns one or more local GGUF paths.
// Multi-model is -m only; -hf is single and mutually exclusive with any -m.
func resolveServeModelPaths(ms []string, hfRepo string) ([]string, error) {
	hfRepo = strings.TrimSpace(hfRepo)
	clean := make([]string, 0, len(ms))
	for _, m := range ms {
		m = strings.TrimSpace(m)
		if m != "" {
			clean = append(clean, m)
		}
	}

	switch {
	case len(clean) > 0 && hfRepo != "":
		return nil, fmt.Errorf("specify either -m or -hf, not both")
	case len(clean) > 0:
		return clean, nil
	case hfRepo != "":
		path, err := resolveModelPath("", hfRepo)
		if err != nil {
			return nil, err
		}
		return []string{path}, nil
	default:
		return nil, fmt.Errorf("specify model via -m file.gguf [-m other.gguf] or -hf owner/repo[:quant]")
	}
}
