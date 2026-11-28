package main

import "testing"

func TestResolveServeModelPaths(t *testing.T) {
	got, err := resolveServeModelPaths([]string{"a.gguf", "b.gguf"}, "")
	if err != nil || len(got) != 2 || got[0] != "a.gguf" || got[1] != "b.gguf" {
		t.Fatalf("got=%v err=%v", got, err)
	}

	if _, err := resolveServeModelPaths([]string{"a.gguf"}, "owner/repo"); err == nil {
		t.Fatal("expected -m and -hf conflict")
	}

	if _, err := resolveServeModelPaths(nil, ""); err == nil {
		t.Fatal("expected missing model")
	}
}
