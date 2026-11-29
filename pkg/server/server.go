package server

import (
	"context"
	"fmt"
	"net/http"
	"path/filepath"
	"strings"
	"sync"
	"time"

	"github.com/magomedcoder/gogguf/pkg/runtime"
)

// Options configures the HTTP server (auth, rate limit, model id)
type Options struct {
	APIKey             string // empty = no auth
	RateLimitPerMinute int    // 0 = unlimited; token bucket per IP
	ModelID            string // OpenAI model id for single-model New; empty = metadata name or path basename
}

// SessionIDHeader selects a multi-turn conversation when set (OpenAI `user` is a fallback key).
const SessionIDHeader = "X-Session-Id"

// ModelSpec describes one loaded GGUF for NewMulti.
type ModelSpec struct {
	Engine *runtime.Engine
	Path   string
	ID     string // optional override; empty -> general.name or basename
}

type modelSlot struct {
	engine  *runtime.Engine
	path    string
	id      string
	created int64

	sessionsMu sync.Mutex
	sessions   map[string]*runtime.Conversation
	kvConv     *runtime.Conversation // conversation whose token history matches this engine KV
}

type Server struct {
	slots   []*modelSlot
	byID    map[string]*modelSlot
	apiKey  string
	limiter *rateLimiter
	created int64

	inferMu sync.Mutex // serializes generation across all models
}

// New creates a single-model server. modelPath is used when Options.ModelID and metadata name are empty.
func New(engine *runtime.Engine, modelPath string, opts ...Options) *Server {
	var o Options
	if len(opts) > 0 {
		o = opts[0]
	}
	s, err := NewMulti([]ModelSpec{{
		Engine: engine,
		Path:   modelPath,
		ID:     o.ModelID,
	}}, o)
	if err != nil {
		// single-slot construction should not fail; return empty server for safety
		return &Server{
			byID:    map[string]*modelSlot{},
			apiKey:  o.APIKey,
			limiter: newRateLimiter(o.RateLimitPerMinute),
			created: time.Now().Unix(),
		}
	}
	return s
}

// NewMulti creates a server with one or more eagerly loaded models. The first entry is the default.
func NewMulti(models []ModelSpec, opts ...Options) (*Server, error) {
	var o Options
	if len(opts) > 0 {
		o = opts[0]
	}

	if len(models) == 0 {
		return nil, fmt.Errorf("server: at least one model is required")
	}

	created := time.Now().Unix()
	s := &Server{
		slots:   make([]*modelSlot, 0, len(models)),
		byID:    make(map[string]*modelSlot, len(models)),
		apiKey:  o.APIKey,
		limiter: newRateLimiter(o.RateLimitPerMinute),
		created: created,
	}

	for i, m := range models {
		id := strings.TrimSpace(m.ID)
		if id == "" && i == 0 && strings.TrimSpace(o.ModelID) != "" && len(models) == 1 {
			id = strings.TrimSpace(o.ModelID)
		}

		if id == "" {
			id = deriveModelID(m.Engine, m.Path)
		}

		if _, dup := s.byID[id]; dup {
			return nil, fmt.Errorf("server: duplicate model id %q", id)
		}

		slot := &modelSlot{
			engine:  m.Engine,
			path:    m.Path,
			id:      id,
			created: created,
		}
		s.slots = append(s.slots, slot)
		s.byID[id] = slot
	}

	return s, nil
}

func deriveModelID(engine *runtime.Engine, modelPath string) string {
	if engine != nil {
		if meta := engine.Metadata(); meta != nil {
			if name, err := meta.String("general.name"); err == nil && name != "" {
				return name
			}
		}
	}
	if modelPath != "" {
		base := filepath.Base(modelPath)
		return strings.TrimSuffix(base, filepath.Ext(base))
	}

	return "model"
}

func (s *Server) defaultSlot() *modelSlot {
	if len(s.slots) == 0 {
		return nil
	}

	return s.slots[0]
}

// resolveSlot picks a model by OpenAI `model` field. Empty -> default (first loaded).
func (s *Server) resolveSlot(requested string) (*modelSlot, error) {
	id := strings.TrimSpace(requested)
	if id == "" {
		slot := s.defaultSlot()
		if slot == nil {
			return nil, fmt.Errorf("no model loaded")
		}
		return slot, nil
	}

	slot, ok := s.byID[id]
	if !ok {
		return nil, fmt.Errorf("model %q not found", id)
	}

	return slot, nil
}

func (s *Server) Handler() http.Handler {
	mux := http.NewServeMux()
	// OpenAI-compatible surface only
	mux.HandleFunc("GET /v1/models", s.handleModels)
	mux.HandleFunc("GET /v1/models/{model}", s.handleModel)
	mux.HandleFunc("POST /v1/chat/completions", s.handleChatCompletions)
	mux.HandleFunc("POST /v1/completions", s.handleCompletions)
	mux.HandleFunc("POST /v1/embeddings", s.handleEmbeddings)

	var h http.Handler = mux
	h = withOpenAIErrorEnvelope(h) // mux 404/405 plaintext -> JSON writeAPIError
	h = withRateLimit(h, s.limiter)
	h = withAPIKey(h, s.apiKey)
	h = withRequestID(h)

	return h
}

// withOpenAIErrorEnvelope rewrites ServeMux's plaintext 404/405 into the OpenAI JSON error shape.
func withOpenAIErrorEnvelope(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		rw := &openaiErrorWriter{ResponseWriter: w}
		next.ServeHTTP(rw, r)
		rw.flush()
	})
}

// openaiErrorWriter delays WriteHeader for 404/405 so the mux body can be discarded and replaced with writeAPIError.
type openaiErrorWriter struct {
	http.ResponseWriter
	status      int
	headerSent  bool
	jsonWritten bool
}

func (w *openaiErrorWriter) WriteHeader(code int) {
	if w.headerSent || w.jsonWritten {
		return
	}

	w.status = code
	if code == http.StatusNotFound || code == http.StatusMethodNotAllowed {
		return // delay; flush() or first Write will emit JSON
	}

	w.headerSent = true
	w.ResponseWriter.WriteHeader(code)
}

func (w *openaiErrorWriter) Write(p []byte) (int, error) {
	if w.jsonWritten {
		return len(p), nil
	}

	if w.status == http.StatusNotFound || w.status == http.StatusMethodNotAllowed {
		// Handlers set application/json before WriteHeader; mux 404/405 is plaintext.
		if strings.Contains(w.Header().Get("Content-Type"), "application/json") {
			w.passThroughHeader()
			return w.ResponseWriter.Write(p)
		}

		w.writeMuxError()
		return len(p), nil // discard mux plaintext
	}

	w.passThroughHeader()
	return w.ResponseWriter.Write(p)
}

func (w *openaiErrorWriter) Flush() {
	if f, ok := w.ResponseWriter.(http.Flusher); ok {
		f.Flush()
	}
}

func (w *openaiErrorWriter) Unwrap() http.ResponseWriter {
	return w.ResponseWriter
}

func (w *openaiErrorWriter) passThroughHeader() {
	if w.headerSent || w.jsonWritten {
		return
	}

	if w.status == 0 {
		w.status = http.StatusOK
	}

	w.headerSent = true
	w.ResponseWriter.WriteHeader(w.status)
}

func (w *openaiErrorWriter) flush() {
	if w.jsonWritten || w.headerSent {
		return
	}

	if w.status == http.StatusNotFound || w.status == http.StatusMethodNotAllowed {
		if strings.Contains(w.Header().Get("Content-Type"), "application/json") {
			w.passThroughHeader()
			return
		}

		w.writeMuxError()
		return
	}

	if w.status != 0 {
		w.passThroughHeader()
	}
}

func (w *openaiErrorWriter) writeMuxError() {
	if w.jsonWritten {
		return
	}

	w.jsonWritten = true
	msg := "not found"
	if w.status == http.StatusMethodNotAllowed {
		msg = "method not allowed"
	}

	writeAPIError(w.ResponseWriter, w.status, msg, "invalid_request_error")
}

func (s *Server) ListenAndServe(addr string) error {
	srv := &http.Server{
		Addr:                addr,
		Handler:             s.Handler(),
		ReadHeaderTimeout:   10 * time.Second,
		MaxHeaderValueCount: http.DefaultMaxHeaderValueCount,
	}
	return srv.ListenAndServe()
}

// Run blocks until ctx.Done() or ListenAndServe returns an error.
func (s *Server) Run(ctx context.Context, addr string) error {
	srv := &http.Server{
		Addr:                addr,
		Handler:             s.Handler(),
		ReadHeaderTimeout:   10 * time.Second,
		MaxHeaderValueCount: http.DefaultMaxHeaderValueCount,
	}

	errCh := make(chan error, 1)
	go func() { errCh <- srv.ListenAndServe() }()

	select {
	case err := <-errCh:
		if err != nil && err != http.ErrServerClosed {
			return err
		}
	case <-ctx.Done():
	}

	shutdownCtx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	return srv.Shutdown(shutdownCtx)
}

type modelsResponse struct {
	Object string     `json:"object"`
	Data   []modelRef `json:"data"`
}

type modelRef struct {
	ID              string `json:"id"`
	Object          string `json:"object"`
	Created         int64  `json:"created"`
	OwnedBy         string `json:"owned_by"`
	Architecture    string `json:"architecture,omitempty"`
	ContextLength   int    `json:"context_length,omitempty"`
	EmbeddingLength int    `json:"embedding_length,omitempty"`
}

// resolveModelID returns the default model id (first slot). Kept for callers/tests.
func (s *Server) resolveModelID() string {
	if slot := s.defaultSlot(); slot != nil {
		return slot.id
	}
	return "model"
}

func (slot *modelSlot) modelRef() modelRef {
	ref := modelRef{
		ID:      slot.id,
		Object:  "model",
		Created: slot.created,
		OwnedBy: "gogguf",
	}
	if slot.engine != nil {
		ref.Architecture = slot.engine.Architecture()
		ref.ContextLength = slot.engine.ContextLength()
		ref.EmbeddingLength = slot.engine.EmbeddingLength()
	}
	return ref
}

func sessionIDFromRequest(r *http.Request, user string) string {
	if id := strings.TrimSpace(r.Header.Get(SessionIDHeader)); id != "" {
		return id
	}

	if u := strings.TrimSpace(user); u != "" {
		return "user:" + u
	}

	return ""
}

func (slot *modelSlot) newConversation() (*runtime.Conversation, error) {
	if slot.engine == nil {
		return nil, fmt.Errorf("model %q: engine is nil", slot.id)
	}

	ctx, err := slot.engine.NewContext()
	if err != nil {
		return nil, err
	}
	return ctx.NewConversation(), nil
}

// conversationForSession returns a per-request Conversation or one keyed by sessionID on this slot.
func (slot *modelSlot) conversationForSession(sessionID string) (*runtime.Conversation, error) {
	if sessionID == "" {
		return slot.newConversation()
	}

	slot.sessionsMu.Lock()
	defer slot.sessionsMu.Unlock()

	if conv, ok := slot.sessions[sessionID]; ok {
		return conv, nil
	}

	conv, err := slot.newConversation()
	if err != nil {
		return nil, err
	}

	if slot.sessions == nil {
		slot.sessions = make(map[string]*runtime.Conversation)
	}
	slot.sessions[sessionID] = conv
	return conv, nil
}

// ensureKV loads this slot's KV-cache to match conv.
func (slot *modelSlot) ensureKV(conv *runtime.Conversation) error {
	if slot.kvConv == conv {
		return nil
	}

	if err := conv.LoadKVCache(); err != nil {
		return err
	}

	slot.kvConv = conv
	return nil
}

func responseModelName(requested string, slot *modelSlot) string {
	if id := strings.TrimSpace(requested); id != "" {
		return id
	}

	return slot.id
}

func (s *Server) handleModels(w http.ResponseWriter, r *http.Request) {
	data := make([]modelRef, 0, len(s.slots))
	for _, slot := range s.slots {
		data = append(data, slot.modelRef())
	}

	writeJSON(w, modelsResponse{
		Object: "list",
		Data:   data,
	})
}

func (s *Server) handleModel(w http.ResponseWriter, r *http.Request) {
	id := r.PathValue("model")
	slot, ok := s.byID[id]
	if !ok {
		writeAPIError(w, http.StatusNotFound, "model not found", "invalid_request_error")
		return
	}
	writeJSON(w, slot.modelRef())
}

type apiErrorResponse struct {
	Error apiErrorBody `json:"error"`
}

type apiErrorBody struct {
	Message string `json:"message"`
	Type    string `json:"type"`
	Code    string `json:"code,omitempty"`
}

func writeJSON(w http.ResponseWriter, v any) {
	w.Header().Set("Content-Type", "application/json")
	data, _ := marshalWire(v)
	_, _ = w.Write(data)
}

func writeAPIError(w http.ResponseWriter, status int, message, typ string) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	data, _ := marshalWire(apiErrorResponse{
		Error: apiErrorBody{
			Message: message,
			Type:    typ,
		},
	})
	_, _ = w.Write(data)
}
