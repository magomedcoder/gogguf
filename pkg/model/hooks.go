package model

import (
	"github.com/magomedcoder/gogguf/pkg/debug"
	"github.com/magomedcoder/gogguf/pkg/debug/profile"
)

// DebugHookSetter is implemented by architectures that expose forward-pass debug callbacks.
type DebugHookSetter interface {
	SetDebugHooks(h *debug.Hooks)
}

// ProfilerSetter is implemented by architectures that can record op wall timings.
// Unlike debug hooks, profiling does not disable GPU residency.
type ProfilerSetter interface {
	SetProfiler(p *profile.Collector)
}
