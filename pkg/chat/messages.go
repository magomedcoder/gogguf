package chat

// FormatMessages formats a dialog into the chat template.
// tool_choice "none" clears Tools so they are not injected into the prompt.
// When tools are set and a GGUF chat_template exists, Jinja render errors are returned (no silent wrong prompt).
func FormatMessages(messages []Message, opts Options) (string, error) {
	if len(messages) == 0 {
		return "", nil
	}

	opts.ToolChoice = NormalizeToolChoice(opts.ToolChoice)
	if ToolChoiceIsNone(opts.ToolChoice) {
		opts.Tools = nil
	}

	if opts.Metadata != nil && HasTemplateMeta(opts.Metadata) {
		prompt, err := Render(opts.Metadata, messages, true, opts)
		if err != nil {
			if HasTools(opts) {
				return "", err
			}
			// without tools: fall through to architecture fallbacks
		} else if prompt != "" {
			return prompt, nil
		}
	}

	if isLlamaArchitecture(opts.Metadata) {
		return formatLlamaFallback(messages, opts), nil
	}

	return formatMessagesFallback(messages, opts), nil
}

func formatMessagesFallback(messages []Message, opts Options) string {
	return renderChatML(messages, true, opts)
}
