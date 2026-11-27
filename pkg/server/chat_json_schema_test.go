package server

import (
	"bytes"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/magomedcoder/gogguf/pkg/runtime"
)

func TestChatCompletionsJSONSchemaValidation(t *testing.T) {
	h := New(&runtime.Engine{}, "/models/demo.gguf").Handler()
	cases := []struct {
		name string
		body string
		want int
	}{
		{
			name: "missing json_schema object",
			body: `{"messages":[{"role":"user","content":"hi"}],"response_format":{"type":"json_schema"}}`,
			want: 400,
		},
		{
			name: "missing name",
			body: `{"messages":[{"role":"user","content":"hi"}],"response_format":{"type":"json_schema","json_schema":{"schema":{"type":"object"}}}}`,
			want: 400,
		},
		{
			name: "schema not object",
			body: `{"messages":[{"role":"user","content":"hi"}],"response_format":{"type":"json_schema","json_schema":{"name":"x","schema":"string"}}}`,
			want: 400,
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", bytes.NewBufferString(tc.body))
			req.Header.Set("Content-Type", "application/json")
			rec := httptest.NewRecorder()
			h.ServeHTTP(rec, req)
			if rec.Code != tc.want {
				t.Fatalf("status = %d, want %d, body=%s", rec.Code, tc.want, rec.Body.String())
			}
			if !strings.Contains(rec.Body.String(), "invalid_request_error") {
				t.Fatalf("expected invalid_request_error: %s", rec.Body.String())
			}
		})
	}
}

func TestResponseFormatPromptNudgeSchema(t *testing.T) {
	nudge := responseFormatPromptNudge(parsedRF{
		Type:   "json_schema",
		Name:   "math",
		Schema: map[string]any{"type": "object"},
	})
	if !strings.Contains(nudge, `name="math"`) || !strings.Contains(nudge, `"type":"object"`) {
		t.Fatalf("nudge = %q", nudge)
	}
	if responseFormatPromptNudge(parsedRF{Type: "text"}) != "" {
		t.Fatal("text should not nudge")
	}
}
