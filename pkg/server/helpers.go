package server

import (
	"encoding/base64"
	"encoding/json"
	"fmt"
	"net/http"
	"strconv"
	"strings"
	"uuid"

	"github.com/magomedcoder/gogguf/pkg/jsonschema"
)

const requestIDHeader = "X-Request-Id"

func newRequestID() string {
	return "req_" + uuid.New().String()
}

func withRequestID(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		id := strings.TrimSpace(r.Header.Get(requestIDHeader))
		if id == "" {
			id = newRequestID()
		}

		w.Header().Set(requestIDHeader, id)

		next.ServeHTTP(w, r)
	})
}

func systemFingerprint(modelID string) string {
	modelID = strings.TrimSpace(modelID)
	if modelID == "" {
		modelID = "model"
	}

	sum := uint32(2166136261)
	for i := 0; i < len(modelID); i++ {
		sum ^= uint32(modelID[i])
		sum *= 16777619
	}

	return fmt.Sprintf("fp_gogguf_%08x", sum)
}

// parseLogitBias decodes OpenAI logit_bias: {"token_id": bias, ...}
func parseLogitBias(raw json.RawMessage) (map[int]float32, error) {
	if len(raw) == 0 || string(raw) == "null" {
		return nil, nil
	}

	var asMap map[string]float64
	if err := unmarshalWire(raw, &asMap); err != nil {
		return nil, fmt.Errorf("logit_bias must be an object of token_id -> float: %w", err)
	}

	out := make(map[int]float32, len(asMap))
	for k, v := range asMap {
		id, err := strconv.Atoi(k)
		if err != nil {
			return nil, fmt.Errorf("logit_bias key %q is not a token id", k)
		}

		out[id] = float32(v)
	}

	return out, nil
}

// parsedRF is the decoded OpenAI response_format.
type parsedRF struct {
	Type   string // text | json_object | json_schema
	Name   string
	Schema any // JSON Schema object for json_schema
	Strict bool
}

func (p parsedRF) buffersOutput() bool {
	return p.Type == "json_object" || p.Type == "json_schema"
}

type responseFormatWire struct {
	Type       string          `json:"type"`
	JSONSchema json.RawMessage `json:"json_schema"`
}

type jsonSchemaSpec struct {
	Name   string          `json:"name"`
	Schema json.RawMessage `json:"schema"`
	Strict *bool           `json:"strict"`
}

// parseResponseFormat decodes text / json_object / json_schema.
func parseResponseFormat(raw json.RawMessage) (parsedRF, error) {
	if len(raw) == 0 || string(raw) == "null" {
		return parsedRF{Type: "text"}, nil
	}

	var rf responseFormatWire
	if err := unmarshalWire(raw, &rf); err != nil {
		return parsedRF{}, fmt.Errorf("response_format: %w", err)
	}

	switch strings.ToLower(strings.TrimSpace(rf.Type)) {
	case "", "text":
		return parsedRF{Type: "text"}, nil
	case "json_object":
		return parsedRF{Type: "json_object"}, nil
	case "json_schema":
		if len(rf.JSONSchema) == 0 || string(rf.JSONSchema) == "null" {
			return parsedRF{}, fmt.Errorf("response_format.json_schema is required")
		}
		var spec jsonSchemaSpec
		if err := unmarshalWire(rf.JSONSchema, &spec); err != nil {
			return parsedRF{}, fmt.Errorf("response_format.json_schema: %w", err)
		}
		name := strings.TrimSpace(spec.Name)
		if name == "" {
			return parsedRF{}, fmt.Errorf("response_format.json_schema.name is required")
		}
		if len(spec.Schema) == 0 || string(spec.Schema) == "null" {
			return parsedRF{}, fmt.Errorf("response_format.json_schema.schema is required")
		}
		var schema any
		if err := unmarshalWire(spec.Schema, &schema); err != nil {
			return parsedRF{}, fmt.Errorf("response_format.json_schema.schema: %w", err)
		}
		if _, ok := schema.(map[string]any); !ok {
			return parsedRF{}, fmt.Errorf("response_format.json_schema.schema must be a JSON object")
		}
		out := parsedRF{Type: "json_schema", Name: name, Schema: schema}
		if spec.Strict != nil {
			out.Strict = *spec.Strict
		}
		return out, nil
	default:
		return parsedRF{}, fmt.Errorf("response_format.type %q is not supported", rf.Type)
	}
}

func stripJSONFences(text string) string {
	s := strings.TrimSpace(text)
	if !strings.HasPrefix(s, "```") {
		return s
	}
	s = strings.TrimPrefix(s, "```json")
	s = strings.TrimPrefix(s, "```JSON")
	s = strings.TrimPrefix(s, "```")
	if before, _, ok := strings.CutLast(s, "```"); ok {
		s = before
	}
	return strings.TrimSpace(s)
}

func ensureJSONObjectOutput(text string) error {
	s := stripJSONFences(text)
	if s == "" {
		return fmt.Errorf("response_format=json_object: empty completion")
	}

	var v any
	if err := unmarshalWire([]byte(s), &v); err != nil {
		return fmt.Errorf("response_format=json_object: completion is not valid JSON")
	}

	switch v.(type) {
	case map[string]any, []any:
		return nil
	default:
		return fmt.Errorf("response_format=json_object: completion must be a JSON object or array")
	}
}

func ensureJSONSchemaOutput(text string, schema any) error {
	s := stripJSONFences(text)
	if s == "" {
		return fmt.Errorf("response_format=json_schema: empty completion")
	}

	var v any
	if err := unmarshalWire([]byte(s), &v); err != nil {
		return fmt.Errorf("response_format=json_schema: completion is not valid JSON")
	}

	if err := jsonschema.Validate(v, schema); err != nil {
		return fmt.Errorf("response_format=json_schema: %w", err)
	}
	return nil
}

func responseFormatPromptNudge(rf parsedRF) string {
	switch rf.Type {
	case "json_object":
		return "\n\nRespond with a single valid JSON object or array only, no markdown fences."
	case "json_schema":
		raw, err := json.Marshal(rf.Schema)
		if err != nil {
			raw = []byte("{}")
		}
		var b strings.Builder
		b.WriteString("\n\nRespond with a single JSON value that validates against this JSON Schema")
		if rf.Name != "" {
			b.WriteString(` (name="`)
			b.WriteString(rf.Name)
			b.WriteString(`")`)
		}
		b.WriteString(". No markdown fences.\nSchema:\n")
		b.Write(raw)
		return b.String()
	default:
		return ""
	}
}

func presencePenaltyValue(p *float64) float32 {
	if p == nil {
		return 0
	}

	v := float32(*p)
	if v < -2 {
		return -2
	}

	if v > 2 {
		return 2
	}

	return v
}

// contentHasMultimodal reports image/audio/etc parts that we reject with 400
func contentHasMultimodal(raw json.RawMessage) bool {
	if len(raw) == 0 || raw[0] == '"' {
		return false
	}

	var parts []struct {
		Type string `json:"type"`
	}
	if err := unmarshalWire(raw, &parts); err != nil {
		return false
	}

	for _, p := range parts {
		t := strings.ToLower(strings.TrimSpace(p.Type))
		if t != "" && t != "text" {
			return true
		}
	}

	return false
}

// extractImageBytes collects image_url parts as raw bytes (data: URLs only)
func extractImageBytes(raw json.RawMessage) ([][]byte, error) {
	if len(raw) == 0 || raw[0] == '"' {
		return nil, nil
	}

	var parts []struct {
		Type     string `json:"type"`
		ImageURL *struct {
			URL string `json:"url"`
		} `json:"image_url"`
	}
	if err := unmarshalWire(raw, &parts); err != nil {
		return nil, nil
	}

	var out [][]byte
	for _, p := range parts {
		if strings.ToLower(strings.TrimSpace(p.Type)) != "image_url" || p.ImageURL == nil {
			continue
		}

		b, err := decodeImageURL(p.ImageURL.URL)
		if err != nil {
			return nil, err
		}

		if len(b) > 0 {
			out = append(out, b)
		}
	}

	return out, nil
}

func decodeImageURL(url string) ([]byte, error) {
	url = strings.TrimSpace(url)
	if url == "" {
		return nil, nil
	}

	if !strings.HasPrefix(url, "data:") {
		return nil, fmt.Errorf("only data: image_url is supported (got %q)", truncateStr(url, 48))
	}

	comma := strings.IndexByte(url, ',')
	if comma < 0 {
		return nil, fmt.Errorf("invalid data: image_url")
	}

	meta, payload := url[:comma], url[comma+1:]
	if !strings.Contains(meta, ";base64") {
		return nil, fmt.Errorf("data: image_url must be base64")
	}

	return base64.StdEncoding.DecodeString(payload)
}

func truncateStr(s string, n int) string {
	if len(s) <= n {
		return s
	}

	return s[:n] + "…"
}
