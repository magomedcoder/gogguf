package server

import (
	"bytes"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/magomedcoder/gogguf/pkg/runtime"
)

func TestChatCompletionsToolsValidation(t *testing.T) {
	h := New(&runtime.Engine{}, "/models/demo.gguf").Handler()
	cases := []struct {
		name string
		body string
		want int
	}{
		{
			name: "invalid tool type",
			body: `{"messages":[{"role":"user","content":"hi"}],"tools":[{"type":"browser","function":{"name":"x"}}]}`,
			want: 400,
		},
		{
			name: "missing function name",
			body: `{"messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function","function":{"name":""}}]}`,
			want: 400,
		},
		{
			name: "bad tool_choice string",
			body: `{"messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function","function":{"name":"x"}}],"tool_choice":"maybe"}`,
			want: 400,
		},
		{
			name: "named tool_choice missing name",
			body: `{"messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function","function":{"name":"x"}}],"tool_choice":{"type":"function","function":{}}}`,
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

func TestChatStreamToolCallDeltaShape(t *testing.T) {
	// OpenAI-compatible minimum: first delta carries id/type/name; second carries arguments.
	nameChunk := chatStreamChunk{
		Choices: []chatStreamChoice{{
			Index: 0,
			Delta: chatStreamDelta{
				ToolCalls: []chatStreamToolCall{{
					Index: 0,
					ID:    "call_0",
					Type:  "function",
					Function: chatStreamToolFunction{
						Name: "get_weather",
					},
				}},
			},
		}},
	}
	argsChunk := chatStreamChunk{
		Choices: []chatStreamChoice{{
			Index: 0,
			Delta: chatStreamDelta{
				ToolCalls: []chatStreamToolCall{{
					Index: 0,
					Function: chatStreamToolFunction{
						Arguments: `{"location":"Moscow"}`,
					},
				}},
			},
		}},
	}

	rawName, err := json.Marshal(nameChunk)
	if err != nil {
		t.Fatal(err)
	}

	rawArgs, err := json.Marshal(argsChunk)
	if err != nil {
		t.Fatal(err)
	}

	var parsedName map[string]any
	if err := json.Unmarshal(rawName, &parsedName); err != nil {
		t.Fatal(err)
	}

	tc0 := parsedName["choices"].([]any)[0].(map[string]any)["delta"].(map[string]any)["tool_calls"].([]any)[0].(map[string]any)
	if tc0["id"] != "call_0" || tc0["type"] != "function" {
		t.Fatalf("name chunk: %v", tc0)
	}

	fn := tc0["function"].(map[string]any)
	if fn["name"] != "get_weather" {
		t.Fatalf("name = %v", fn["name"])
	}

	if _, ok := fn["arguments"]; ok {
		t.Fatalf("name chunk should omit empty arguments: %v", fn)
	}

	var parsedArgs map[string]any
	if err := json.Unmarshal(rawArgs, &parsedArgs); err != nil {
		t.Fatal(err)
	}

	tc1 := parsedArgs["choices"].([]any)[0].(map[string]any)["delta"].(map[string]any)["tool_calls"].([]any)[0].(map[string]any)
	fn1 := tc1["function"].(map[string]any)
	if fn1["arguments"] != `{"location":"Moscow"}` {
		t.Fatalf("arguments = %v", fn1["arguments"])
	}

	if _, ok := fn1["name"]; ok {
		t.Fatalf("args chunk should omit name: %v", fn1)
	}
}
