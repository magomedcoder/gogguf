//go:build integration

package integration

import (
	"os"
	"testing"
)

// requireGGUFPath returns the first existing path that starts with GGUF magic.
// If a candidate exists but is not GGUF (e.g. HTML error page from a bad download), the test fails.
func requireGGUFPath(t *testing.T, skipMsg string, candidates ...string) string {
	t.Helper()

	for _, p := range candidates {
		fi, err := os.Stat(p)
		if err != nil || fi.IsDir() {
			continue
		}

		f, err := os.Open(p)
		if err != nil {
			continue
		}

		var magic [4]byte
		n, _ := f.Read(magic[:])
		_ = f.Close()
		if n == 4 && string(magic[:]) == "GGUF" {
			return p
		}
		
		t.Fatalf("%s exists but is not a GGUF file (magic %q); re-download the model (HF often returns an HTML error page on rate-limit)", p, string(magic[:n]))
	}
	t.Skip(skipMsg)

	return ""
}
