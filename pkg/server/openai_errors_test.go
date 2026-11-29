package server

import (
	"bytes"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/magomedcoder/gogguf/pkg/runtime"
)

func decodeAPIError(t *testing.T, rec *httptest.ResponseRecorder) apiErrorBody {
	t.Helper()
	var wrap apiErrorResponse
	if err := json.NewDecoder(rec.Body).Decode(&wrap); err != nil {
		t.Fatalf("decode: %v body=%s", err, rec.Body.String())
	}

	if wrap.Error.Message == "" || wrap.Error.Type == "" {
		t.Fatalf("incomplete error envelope: %+v", wrap.Error)
	}

	return wrap.Error
}

func TestOpenAIErrorEnvelopeMux404405(t *testing.T) {
	h := New(&runtime.Engine{}, "/models/demo.gguf").Handler()

	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/v1/health", nil))
	if rec.Code != http.StatusNotFound {
		t.Fatalf("404 status=%d body=%s", rec.Code, rec.Body.String())
	}

	if ct := rec.Header().Get("Content-Type"); ct != "application/json" {
		t.Fatalf("Content-Type=%q", ct)
	}

	errBody := decodeAPIError(t, rec)
	if errBody.Type != "invalid_request_error" || errBody.Message != "not found" {
		t.Fatalf("404 envelope=%+v", errBody)
	}

	rec = httptest.NewRecorder()
	h.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, "/v1/models", nil))
	if rec.Code != http.StatusMethodNotAllowed {
		t.Fatalf("405 status=%d body=%s", rec.Code, rec.Body.String())
	}

	errBody = decodeAPIError(t, rec)
	if errBody.Type != "invalid_request_error" || errBody.Message != "method not allowed" {
		t.Fatalf("405 envelope=%+v", errBody)
	}
}

func TestOpenAIErrorEnvelopeHandlerErrors(t *testing.T) {
	h := New(&runtime.Engine{}, "/models/demo.gguf", Options{APIKey: "secret"}).Handler()

	// 401 auth
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/v1/models", nil))
	if rec.Code != http.StatusUnauthorized {
		t.Fatalf("401 status=%d", rec.Code)
	}

	errBody := decodeAPIError(t, rec)
	if errBody.Type != "authentication_error" {
		t.Fatalf("401 type=%q", errBody.Type)
	}

	// 400 validation (with auth)
	rec = httptest.NewRecorder()
	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", bytes.NewBufferString(`{"messages":[]}`))
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Authorization", "Bearer secret")
	h.ServeHTTP(rec, req)
	if rec.Code != http.StatusBadRequest {
		t.Fatalf("400 status=%d body=%s", rec.Code, rec.Body.String())
	}

	errBody = decodeAPIError(t, rec)
	if errBody.Type != "invalid_request_error" {
		t.Fatalf("400 type=%q", errBody.Type)
	}

	// 404 model retrieve keeps handler message (not mux rewrite)
	h2 := New(&runtime.Engine{}, "/models/demo.gguf").Handler()
	rec = httptest.NewRecorder()
	h2.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/v1/models/missing", nil))
	if rec.Code != http.StatusNotFound {
		t.Fatalf("model 404 status=%d", rec.Code)
	}

	errBody = decodeAPIError(t, rec)
	if errBody.Message != "model not found" {
		t.Fatalf("expected handler message, got %+v", errBody)
	}
}

func TestNonOpenAIRoutesJSONError(t *testing.T) {
	h := New(&runtime.Engine{}, "").Handler()
	for _, path := range []string{"/v1/reset", "/v1/health", "/v1/moderations"} {
		rec := httptest.NewRecorder()
		h.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, path, nil))
		if rec.Code != http.StatusNotFound {
			t.Fatalf("%s: status=%d", path, rec.Code)
		}
		
		errBody := decodeAPIError(t, rec)
		if errBody.Type != "invalid_request_error" {
			t.Fatalf("%s: %+v", path, errBody)
		}
	}
}
