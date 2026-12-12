package model

import (
	"strings"
	"testing"

	"github.com/magomedcoder/gogguf/pkg/format"
)

func TestIsMistralModel(t *testing.T) {
	r := &format.Reader{Metadata: format.Metadata{
		"general.architecture": "mistral",
	}}
	if !isMistralModel(r) {
		t.Fatal("expected mistral architecture")
	}

	r2 := &format.Reader{Metadata: format.Metadata{
		"general.architecture": "llama",
		"general.name":         "Mistral-7B-Instruct",
	}}
	if !isMistralModel(r2) {
		t.Fatal("expected mistral by name")
	}

	r3 := &format.Reader{Metadata: format.Metadata{
		"general.architecture": "llama",
	}}
	if isMistralModel(r3) {
		t.Fatal("plain llama must not look like mistral")
	}
}

func TestIsMixtralModel(t *testing.T) {
	r := &format.Reader{Metadata: format.Metadata{
		"general.architecture": "llama",
		"llama.expert_count":   int32(8),
	}}
	if !isMixtralModel(r) {
		t.Fatal("expected mixtral by expert_count")
	}
}

func TestLoadRejectsRemovedArches(t *testing.T) {
	for _, arch := range []string{
		"mistral", "phi2", "phi3",
		"qwen2", "qwen2moe", "llava",
		"bert", "nomic-bert", "jina-bert-v2",
	} {
		r := &format.Reader{Metadata: format.Metadata{
			"general.architecture": arch,
		}}
		_, err := Load(r, Options{})
		if err == nil || !strings.Contains(err.Error(), "no longer supported") {
			t.Fatalf("%s: want no longer supported, got %v", arch, err)
		}
	}

	r := &format.Reader{Metadata: format.Metadata{
		"general.architecture": "llama",
		"general.name":         "Mixtral-8x7B",
		"llama.expert_count":   int32(8),
	}}
	_, err := Load(r, Options{})
	if err == nil || !strings.Contains(err.Error(), "Mistral/Mixtral") {
		t.Fatalf("mixtral-via-llama: want reject, got %v", err)
	}
}
