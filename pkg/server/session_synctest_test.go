package server

import (
	"sync"
	"testing"
	"testing/synctest"

	"github.com/magomedcoder/gogguf/pkg/runtime"
)

func TestSessionsMapConcurrent(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		srv := New(&runtime.Engine{}, "")
		slot := srv.defaultSlot()
		slot.sessions = map[string]*runtime.Conversation{
			"a": {},
		}

		var wg sync.WaitGroup
		for i := range 64 {
			id := "a"
			if i%2 == 0 {
				id = "b"
			}
			wg.Go(func() {
				slot.sessionsMu.Lock()
				defer slot.sessionsMu.Unlock()
				if _, ok := slot.sessions[id]; !ok {
					slot.sessions[id] = &runtime.Conversation{}
				}
			})
		}
		wg.Wait()

		slot.sessionsMu.Lock()
		defer slot.sessionsMu.Unlock()
		if len(slot.sessions) != 2 {
			t.Fatalf("sessions=%d, want 2", len(slot.sessions))
		}
	})
}
