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

func TestNewMultiModelsListAndRetrieve(t *testing.T) {
	srv, err := NewMulti([]ModelSpec{
		{
			Engine: &runtime.Engine{},
			Path:   "/models/alpha.gguf",
			ID:     "alpha",
		},
		{
			Engine: &runtime.Engine{},
			Path:   "/models/beta.gguf",
			ID:     "beta",
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	h := srv.Handler()

	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/v1/models", nil))
	if rec.Code != http.StatusOK {
		t.Fatalf("status=%d body=%s", rec.Code, rec.Body.String())
	}

	var list modelsResponse
	if err := json.NewDecoder(rec.Body).Decode(&list); err != nil {
		t.Fatal(err)
	}

	if len(list.Data) != 2 || list.Data[0].ID != "alpha" || list.Data[1].ID != "beta" {
		t.Fatalf("list=%+v", list.Data)
	}

	rec = httptest.NewRecorder()
	h.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/v1/models/beta", nil))
	if rec.Code != http.StatusOK {
		t.Fatalf("retrieve status=%d", rec.Code)
	}
	var one modelRef
	if err := json.NewDecoder(rec.Body).Decode(&one); err != nil {
		t.Fatal(err)
	}

	if one.ID != "beta" {
		t.Fatalf("id=%q", one.ID)
	}

	rec = httptest.NewRecorder()
	h.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/v1/models/missing", nil))
	if rec.Code != http.StatusNotFound {
		t.Fatalf("missing status=%d", rec.Code)
	}
}

func TestNewMultiDuplicateID(t *testing.T) {
	_, err := NewMulti([]ModelSpec{
		{
			Path: "/a.gguf",
			ID:   "same",
		},
		{
			Path: "/b.gguf",
			ID:   "same",
		},
	})
	if err == nil || !strings.Contains(err.Error(), "duplicate") {
		t.Fatalf("err=%v", err)
	}
}

func TestResolveSlotDefaultAndUnknown(t *testing.T) {
	srv, err := NewMulti([]ModelSpec{
		{
			Path: "/models/alpha.gguf",
			ID:   "alpha",
		},
		{
			Path: "/models/beta.gguf",
			ID:   "beta",
		},
	})
	if err != nil {
		t.Fatal(err)
	}

	slot, err := srv.resolveSlot("")
	if err != nil || slot.id != "alpha" {
		t.Fatalf("default=%v err=%v", slot, err)
	}

	slot, err = srv.resolveSlot("beta")
	if err != nil || slot.id != "beta" {
		t.Fatalf("beta=%v err=%v", slot, err)
	}

	if _, err := srv.resolveSlot("nope"); err == nil {
		t.Fatal("expected unknown model error")
	}
}

func TestChatCompletionsUnknownModel(t *testing.T) {
	srv, err := NewMulti([]ModelSpec{
		{
			Engine: &runtime.Engine{},
			Path:   "/models/alpha.gguf",
			ID:     "alpha",
		},
	})
	if err != nil {
		t.Fatal(err)
	}

	body := `{"model":"missing","messages":[{"role":"user","content":"hi"}]}`
	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", bytes.NewBufferString(body))
	req.Header.Set("Content-Type", "application/json")
	rec := httptest.NewRecorder()
	srv.Handler().ServeHTTP(rec, req)
	if rec.Code != http.StatusBadRequest {
		t.Fatalf("status=%d body=%s", rec.Code, rec.Body.String())
	}

	if !strings.Contains(rec.Body.String(), "invalid_request_error") {
		t.Fatalf("body=%s", rec.Body.String())
	}
}

func TestDeriveModelIDFromPath(t *testing.T) {
	if got := deriveModelID(nil, "/models/Qwen3-4B-Q8_0.gguf"); got != "Qwen3-4B-Q8_0" {
		t.Fatalf("got %q", got)
	}
}

func TestSessionsIsolatedPerSlot(t *testing.T) {
	srv, err := NewMulti([]ModelSpec{
		{
			Engine: &runtime.Engine{},
			Path:   "/a.gguf",
			ID:     "a",
		},
		{
			Engine: &runtime.Engine{},
			Path:   "/b.gguf",
			ID:     "b",
		},
	})
	if err != nil {
		t.Fatal(err)
	}

	a := srv.byID["a"]
	b := srv.byID["b"]
	a.sessions = map[string]*runtime.Conversation{"s": {}}
	if len(b.sessions) != 0 {
		t.Fatal("slot b should not share sessions with a")
	}

	sentinel := &runtime.Conversation{}
	a.kvConv = sentinel
	if b.kvConv == sentinel {
		t.Fatal("slots must not share kvConv")
	}
}
