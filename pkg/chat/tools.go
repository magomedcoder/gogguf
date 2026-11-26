package chat

import (
	"encoding/json"
	"fmt"
	"strings"
)

// Tool describes a tool in OpenAI style.
type Tool struct {
	Type     string       `json:"type"`
	Function ToolFunction `json:"function"`
}

// ToolFunction is the schema for a tool function.
type ToolFunction struct {
	Name        string `json:"name"`
	Description string `json:"description,omitempty"`
	Parameters  any    `json:"parameters,omitempty"`
}

// ToolCall is a tool invocation in an assistant reply.
type ToolCall struct {
	ID       string       `json:"id,omitempty"`
	Type     string       `json:"type"`
	Function FunctionCall `json:"function"`
}

// FunctionCall holds name and arguments (JSON string, as in OpenAI API).
type FunctionCall struct {
	Name      string `json:"name"`
	Arguments string `json:"arguments"`
}

// ToolChoiceAuto / ToolChoiceNone / ToolChoiceRequired are standard tool_choice values.
const (
	ToolChoiceAuto     = "auto"
	ToolChoiceNone     = "none"
	ToolChoiceRequired = "required"
)

// NormalizeToolChoice converts tool_choice to a Jinja value (string or object).
func NormalizeToolChoice(choice any) any {
	if choice == nil {
		return ToolChoiceAuto
	}

	switch v := choice.(type) {
	case string:
		if v == "" {
			return ToolChoiceAuto
		}
		return v
	default:
		return choice
	}
}

// HasTools reports whether Options defines tools.
func HasTools(opts Options) bool {
	return len(opts.Tools) > 0
}

// ValidateTools checks OpenAI-style tools: type must be "function" (or empty) and name non-empty.
func ValidateTools(tools []Tool) error {
	for i, t := range tools {
		if t.Type != "" && t.Type != "function" {
			return fmt.Errorf("tools[%d]: type must be \"function\", got %q", i, t.Type)
		}
		
		if strings.TrimSpace(t.Function.Name) == "" {
			return fmt.Errorf("tools[%d]: function.name is required", i)
		}
	}

	return nil
}

// ValidateToolChoice checks tool_choice: "auto"|"none"|"required" or {"type":"function","function":{"name":"..."}}.
func ValidateToolChoice(choice any) error {
	if choice == nil {
		return nil
	}

	switch v := choice.(type) {
	case string:
		switch v {
		case "", ToolChoiceAuto, ToolChoiceNone, ToolChoiceRequired:
			return nil
		default:
			return fmt.Errorf("tool_choice: unsupported string %q (want auto|none|required or a named function object)", v)
		}
	case map[string]any:
		typ, _ := v["type"].(string)
		if typ != "" && typ != "function" {
			return fmt.Errorf("tool_choice.type must be \"function\"")
		}

		fn, _ := v["function"].(map[string]any)
		if fn == nil {
			return fmt.Errorf("tool_choice.function is required for a named tool")
		}

		name, _ := fn["name"].(string)
		if strings.TrimSpace(name) == "" {
			return fmt.Errorf("tool_choice.function.name is required")
		}
		return nil
	default:
		return fmt.Errorf("tool_choice: unsupported type %T", choice)
	}
}

// ToolChoiceIsNone reports tool_choice == "none".
func ToolChoiceIsNone(choice any) bool {
	s, ok := choice.(string)
	return ok && s == ToolChoiceNone
}

// NamedToolChoice returns the forced function name when tool_choice is a named function object.
func NamedToolChoice(choice any) (string, bool) {
	m, ok := choice.(map[string]any)
	if !ok {
		return "", false
	}

	fn, _ := m["function"].(map[string]any)
	if fn == nil {
		return "", false
	}

	name, _ := fn["name"].(string)
	name = strings.TrimSpace(name)
	if name == "" {
		return "", false
	}

	return name, true
}

// ApplyToolCallPolicy enforces named tool_choice filter and parallel_tool_calls=false (keep first call).
func ApplyToolCallPolicy(p ParsedAssistant, choice any, parallel bool) ParsedAssistant {
	if name, ok := NamedToolChoice(choice); ok {
		filtered := make([]ToolCall, 0, len(p.ToolCalls))
		for _, tc := range p.ToolCalls {
			if tc.Function.Name == name {
				filtered = append(filtered, tc)
			}
		}

		p.ToolCalls = filtered
	}

	if !parallel && len(p.ToolCalls) > 1 {
		p.ToolCalls = p.ToolCalls[:1]
	}

	for i := range p.ToolCalls {
		p.ToolCalls[i].ID = fmt.Sprintf("call_%d", i)
		if p.ToolCalls[i].Type == "" {
			p.ToolCalls[i].Type = "function"
		}
	}

	return p
}

func toolCallArgumentsForTemplate(args string) any {
	args = strings.TrimSpace(args)
	if args == "" {
		return map[string]any{}
	}

	var obj any
	if err := json.Unmarshal([]byte(args), &obj); err == nil {
		return obj
	}

	return args
}

func formatToolCallXML(tc ToolCall) string {
	args := toolCallArgumentsForTemplate(tc.Function.Arguments)
	payload := map[string]any{
		"name":      tc.Function.Name,
		"arguments": args,
	}

	b, err := json.Marshal(payload)
	if err != nil {
		b = fmt.Appendf(nil, `{"name":%q,"arguments":{}}`, tc.Function.Name)
	}

	return "<tool_call>\n" + string(b) + "\n</tool_call>"
}

func formatAssistantBody(msg Message) string {
	if len(msg.ToolCalls) == 0 {
		return msg.Content
	}

	body := msg.Content
	for _, tc := range msg.ToolCalls {
		if body != "" && !strings.HasSuffix(body, "\n") {
			body += "\n"
		}

		body += formatToolCallXML(tc)
	}

	return body
}
