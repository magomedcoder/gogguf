package runtime

import (
	"fmt"
	"io"

	"github.com/magomedcoder/gogguf/pkg/format"
	"github.com/magomedcoder/gogguf/pkg/runtime/sampler"
	"github.com/magomedcoder/gogguf/pkg/tokenizer"
)

// GenerateParams holds generation parameters.
type GenerateParams struct {
	MaxTokens        int
	Sampler          sampler.Func
	RepeatPenalty    float32 // 1.0 = disabled (llama.cpp-style; CLI --repeat-penalty)
	RepeatLastN      int     // history window for repeat penalty (0 = 64)
	PresencePenalty  float32 // OpenAI presence_penalty; 0 = disabled
	FrequencyPenalty float32 // OpenAI frequency_penalty; 0 = disabled (logit -= count*penalty)
	LogitBias        map[int]float32
	Stop             []string
	OnToken          func(tokenID int) bool
	Logprobs         bool     // record per-token logprobs during GenerateSteps
	TopLogprobs      int      // 0..20; number of alternatives per token when Logprobs
	EnableMTP        bool     // qwen4exp: sample next step from MTP draft logits after each accept
	Images           [][]byte // optional image bytes for VisionCapable + VisualPrefill
}

// TokenLogprob is OpenAI-style logprob info for one generated token.
type TokenLogprob struct {
	TokenID int
	Logprob float64
	Top     []sampler.TopToken
}

// Context runs prefill and autoregressive decode.
type Context struct {
	engine *Engine
	tok    *tokenizer.Tokenizer
}

// NewContext creates an inference context.
func (e *Engine) NewContext() (*Context, error) {
	if e.tok == nil {
		return nil, fmt.Errorf("runtime: tokenizer not loaded")
	}

	return &Context{
		engine: e,
		tok:    e.tok,
	}, nil
}

// Encode converts text to token IDs (no automatic BOS).
func (c *Context) Encode(text string) ([]int, error) {
	return c.tok.Encode(text)
}

// EncodeForInference encodes text with BOS for architectures that need it (llama).
func (c *Context) EncodeForInference(text string) ([]int, error) {
	return c.encodeForInference(text)
}

func (c *Context) encodeForInference(text string) ([]int, error) {
	ids, err := c.tok.Encode(text)
	if err != nil {
		return nil, err
	}

	if !needsBOSPrefix(c.engine.meta, ids) {
		return ids, nil
	}

	bos := c.tok.BOS()
	if bos < 0 {
		return ids, nil
	}

	return append([]int{bos}, ids...), nil
}

func needsBOSPrefix(meta format.Metadata, ids []int) bool {
	if meta == nil {
		return false
	}

	arch, err := meta.String("general.architecture")
	if err != nil {
		return false
	}

	if arch != "llama" {
		return false
	}

	bos := meta.IntOptional(format.MetaTokBOS, -1)
	if bos < 0 {
		return false
	}

	if len(ids) > 0 && ids[0] == bos {
		return false
	}

	return true
}

// DecodeToken converts a single token ID to text.
func (c *Context) DecodeToken(id int) string {
	return c.tok.Decode([]int{id})
}

// Generate runs prefill + decode and returns generated text.
func (c *Context) Generate(prompt string, params GenerateParams) (string, error) {
	if params.Sampler == nil {
		params.Sampler = sampler.Greedy
	}

	if params.MaxTokens <= 0 {
		params.MaxTokens = 128
	}

	sess, err := c.StartGenerationMultimodal(prompt, params.Images)
	if err != nil {
		return "", err
	}

	if err := sess.GenerateSteps(params); err != nil {
		return "", err
	}

	return sess.GeneratedText(), nil
}

// GenerateStream writes generated token IDs to w as decode progresses.
func (c *Context) GenerateStream(prompt string, params GenerateParams, w io.Writer) error {
	params.OnToken = func(id int) bool {
		_, err := io.WriteString(w, c.tok.Decode([]int{id}))
		return err == nil
	}

	_, err := c.Generate(prompt, params)
	return err
}
