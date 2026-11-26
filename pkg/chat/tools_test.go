package chat

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestValidateTools(t *testing.T) {
	if err := ValidateTools(nil); err != nil {
		t.Fatal(err)
	}

	if err := ValidateTools([]Tool{{
		Type:     "function",
		Function: ToolFunction{
			Name: "get_weather",
		},
	}}); err != nil {
		t.Fatal(err)
	}

	if err := ValidateTools([]Tool{{
		Function: ToolFunction{
			Name: "echo",
	},
	}}); err != nil {
		t.Fatal(err)
	}

	if err := ValidateTools([]Tool{{
		Type:     "browser",
		Function: ToolFunction{
			Name: "x",
	},
	}}); err == nil {
		t.Fatal("expected type error")
	}

	if err := ValidateTools([]Tool{{
		Type:     "function",
		Function: ToolFunction{
			Name: "  ",
		},
	}}); err == nil {
		t.Fatal("expected empty name error")
	}
}

func TestValidateToolChoice(t *testing.T) {
	if err := ValidateToolChoice(nil); err != nil {
		t.Fatal(err)
	}

	for _, s := range []string{"", "auto", "none", "required"} {
		if err := ValidateToolChoice(s); err != nil {
			t.Fatalf("%q: %v", s, err)
		}
	}

	if err := ValidateToolChoice("maybe"); err == nil {
		t.Fatal("expected unsupported string")
	}

	if err := ValidateToolChoice(map[string]any{
		"type":     "function",
		"function": map[string]any{"name": "get_weather"},
	}); err != nil {
		t.Fatal(err)
	}

	if err := ValidateToolChoice(map[string]any{
		"type":     "function",
		"function": map[string]any{"name": ""},
	}); err == nil {
		t.Fatal("expected named tool without name")
	}

	if err := ValidateToolChoice(42); err == nil {
		t.Fatal("expected type error")
	}
}

func TestApplyToolCallPolicyParallelAndNamed(t *testing.T) {
	base := ParsedAssistant{
		Content: "hi",
		ToolCalls: []ToolCall{
			{
				Type: "function",
				 Function: FunctionCall{
					Name: "a", 
					Arguments: `{}`,
				}},
			{
				Type: "function", 
				Function: FunctionCall{
					Name: "b",
					 Arguments: `{}`,
					}},
			{
				Type: "function", 
				Function: FunctionCall{
					Name: "a", 
					Arguments: `{"x":1}`,
				}},
		},
	}

	got := ApplyToolCallPolicy(base, ToolChoiceAuto, false)
	if len(got.ToolCalls) != 1 || got.ToolCalls[0].Function.Name != "a" {
		t.Fatalf("parallel=false: %+v", got.ToolCalls)
	}

	if got.ToolCalls[0].ID != "call_0" {
		t.Fatalf("id = %q", got.ToolCalls[0].ID)
	}

	named := ApplyToolCallPolicy(base, map[string]any{
		"type":     "function",
		"function": map[string]any{"name": "b"},
	}, true)
	if len(named.ToolCalls) != 1 || named.ToolCalls[0].Function.Name != "b" {
		t.Fatalf("named filter: %+v", named.ToolCalls)
	}

	requiredEmpty := ApplyToolCallPolicy(ParsedAssistant{Content: "no tools"}, ToolChoiceRequired, true)
	if requiredEmpty.HasToolCalls() || requiredEmpty.Content != "no tools" {
		t.Fatalf("required with no calls should keep content: %+v", requiredEmpty)
	}
}

func TestFormatMessagesToolChoiceNoneOmitsTools(t *testing.T) {
	tools := []Tool{{
		Type:     "function",
		Function: ToolFunction{
			Name: "secret_tool", 
			Description: "should not appear",
		},
	}}
	got, err := FormatMessages([]Message{
		{
			Role: "user",
			 Content: "hi",
			},
			 }, Options{
		Tools:      tools,
		ToolChoice: ToolChoiceNone,
	})
	if err != nil {
		t.Fatal(err)
	}

	if strings.Contains(got, "secret_tool") {
		t.Fatalf("tool_choice=none must omit tools from prompt: %q", got)
	}

	if !strings.Contains(got, "hi") {
		t.Fatalf("expected user content: %q", got)
	}
}

func TestRenderToolsJinjaErrorFailLoud(t *testing.T) {
	meta := map[string]any{
		"tokenizer.chat_template": `{{ tools | broken_filter }}`,
	}
	_, err := Render(meta, []Message{
		{
			Role: "user",
			 Content: "hi",
			 },
			 }, true, Options{
		Tools: []Tool{
			{
				Type: "function", 
				Function: ToolFunction{
					Name: "x",
				},
				},
				},
	})
	if err == nil {
		t.Fatal("expected Jinja error with tools")
	}

	if !strings.Contains(err.Error(), "tools") {
		t.Fatalf("err = %v", err)
	}

	// Without tools, broken template still falls back (no silent wrong tools prompt).
	out, err := Render(meta, []Message{{Role: "user", Content: "hi"}}, true, Options{})
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(out, "hi") {
		t.Fatalf("fallback out = %q", out)
	}
}

func TestFormatMessagesQwenToolUseGolden(t *testing.T) {
	tmplBytes, err := os.ReadFile(filepath.Join("testdata", "qwen_tool_use.jinja"))
	if err != nil {
		t.Fatal(err)
	}

	meta := map[string]any{
		"tokenizer.chat_template":          "UNUSED_BASE",
		"tokenizer.chat_template.tool_use": string(tmplBytes),
	}

	got, err := FormatMessages([]Message{
		{
			Role: "user", 
			Content: "Weather?",
		},
			}, Options{
		Metadata: meta,
		Tools: []Tool{{
			Type: "function",
			Function: ToolFunction{
				Name:        "get_weather",
				Description: "Get weather",
				Parameters:  map[string]any{"type": "object"},
			},
		}},
		ToolChoice:        ToolChoiceAuto,
		ParallelToolCalls: true,
	})
	if err != nil {
		t.Fatal(err)
	}

	for _, want := range []string{
		"<tools>",
		"get_weather",
		"</tools>",
		"<|im_start|>user\nWeather?<|im_end|>",
		"<|im_start|>assistant\n",
	} {
		if !strings.Contains(got, want) {
			t.Fatalf("missing %q in:\n%s", want, got)
		}
	}

	if strings.Contains(got, "UNUSED_BASE") {
		t.Fatal("should use tool_use template, not base")
	}
}
