package server

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/magomedcoder/gogguf/pkg/runtime"
)

func TestParseLogitBias(t *testing.T) {
	got, err := parseLogitBias(json.RawMessage(`{"42":1.5,"7":-2}`))
	if err != nil {
		t.Fatal(err)
	}

	if got[42] != 1.5 || got[7] != -2 {
		t.Fatalf("got %#v", got)
	}
}

func TestParseResponseFormat(t *testing.T) {
	got, err := parseResponseFormat(json.RawMessage(`{"type":"json_object"}`))
	if err != nil || got.Type != "json_object" {
		t.Fatalf("got %+v %v", got, err)
	}

	if _, err := parseResponseFormat(json.RawMessage(`{"type":"json_schema"}`)); err == nil {
		t.Fatal("expected missing json_schema body")
	}

	schemaBody := `{"type":"json_schema","json_schema":{"name":"math","strict":true,"schema":{"type":"object","properties":{"answer":{"type":"string"}},"required":["answer"]}}}`
	got, err = parseResponseFormat(json.RawMessage(schemaBody))
	if err != nil {
		t.Fatal(err)
	}
	if got.Type != "json_schema" || got.Name != "math" || !got.Strict {
		t.Fatalf("got %+v", got)
	}
	sch, ok := got.Schema.(map[string]any)
	if !ok || sch["type"] != "object" {
		t.Fatalf("schema = %#v", got.Schema)
	}

	if _, err := parseResponseFormat(json.RawMessage(`{"type":"json_schema","json_schema":{"name":"x","schema":[]}}`)); err == nil {
		t.Fatal("expected schema object error")
	}
	if _, err := parseResponseFormat(json.RawMessage(`{"type":"json_schema","json_schema":{"schema":{"type":"object"}}}`)); err == nil {
		t.Fatal("expected name required")
	}
}

func TestEnsureJSONSchemaOutput(t *testing.T) {
	schema := map[string]any{
		"type": "object",
		"properties": map[string]any{
			"answer": map[string]any{"type": "string"},
		},
		"required":             []any{"answer"},
		"additionalProperties": false,
	}
	if err := ensureJSONSchemaOutput(`{"answer":"42"}`, schema); err != nil {
		t.Fatal(err)
	}
	if err := ensureJSONSchemaOutput("```json\n{\"answer\":\"42\"}\n```", schema); err != nil {
		t.Fatal(err)
	}
	if err := ensureJSONSchemaOutput(`{"answer":42}`, schema); err == nil {
		t.Fatal("expected type fail")
	}
	if err := ensureJSONSchemaOutput(`{"answer":"x","extra":1}`, schema); err == nil {
		t.Fatal("expected additionalProperties fail")
	}
}

func TestEnsureJSONObjectOutput(t *testing.T) {
	if err := ensureJSONObjectOutput(`{"a":1}`); err != nil {
		t.Fatal(err)
	}

	if err := ensureJSONObjectOutput("```json\n[1,2]\n```"); err != nil {
		t.Fatal(err)
	}

	if err := ensureJSONObjectOutput("hello"); err == nil {
		t.Fatal("expected error")
	}
}

func TestContentHasMultimodal(t *testing.T) {
	if contentHasMultimodal(json.RawMessage(`"hi"`)) {
		t.Fatal("string content")
	}

	if !contentHasMultimodal(json.RawMessage(`[{"type":"image_url","image_url":{"url":"x"}}]`)) {
		t.Fatal("expected multimodal")
	}
}

func TestRequestIDAndFingerprintHeaders(t *testing.T) {
	h := New(&runtime.Engine{}, "/models/demo.gguf").Handler()
	rec := httptest.NewRecorder()
	req := httptest.NewRequest(http.MethodGet, "/v1/models", nil)
	req.Header.Set(requestIDHeader, "client-req")
	h.ServeHTTP(rec, req)
	if got := rec.Header().Get(requestIDHeader); got != "client-req" {
		t.Fatalf("X-Request-Id = %q", got)
	}

	if fp := systemFingerprint("demo"); fp == "" || fp[:9] != "fp_gogguf" {
		t.Fatalf("fingerprint = %q", fp)
	}
}
