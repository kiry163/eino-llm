package chatcompletions

import (
	"encoding/json"
	"fmt"
	"strings"

	"github.com/cloudwego/eino/schema"
)

type wireRequest struct {
	Model         string             `json:"model"`
	Messages      []wireMessage      `json:"messages"`
	Tools         []wireTool         `json:"tools,omitempty"`
	ToolChoice    any                `json:"tool_choice,omitempty"`
	Stream        bool               `json:"stream,omitempty"`
	StreamOptions *wireStreamOptions `json:"stream_options,omitempty"`
	Temperature   *float32           `json:"temperature,omitempty"`
	TopP          *float32           `json:"top_p,omitempty"`
	MaxTokens     *int               `json:"max_tokens,omitempty"`
	Stop          []string           `json:"stop,omitempty"`
}

type wireStreamOptions struct {
	IncludeUsage bool `json:"include_usage"`
}

type wireMessage struct {
	Role             string         `json:"role"`
	Content          any            `json:"content,omitempty"`
	ToolCalls        []wireToolCall `json:"tool_calls,omitempty"`
	ToolCallID       string         `json:"tool_call_id,omitempty"`
	ReasoningContent string         `json:"reasoning_content,omitempty"`
}

type wireContentPart struct {
	Type     string        `json:"type"`
	Text     string        `json:"text,omitempty"`
	ImageURL *wireImageURL `json:"image_url,omitempty"`
	FileID   string        `json:"file_id,omitempty"`
}

type wireImageURL struct {
	URL    string `json:"url"`
	Detail string `json:"detail,omitempty"`
}

type wireTool struct {
	Type     string                 `json:"type"`
	Function wireFunctionDefinition `json:"function"`
}

type wireFunctionDefinition struct {
	Name        string `json:"name"`
	Description string `json:"description,omitempty"`
	Parameters  any    `json:"parameters,omitempty"`
}

type wireToolCall struct {
	ID       string           `json:"id"`
	Type     string           `json:"type"`
	Function wireFunctionCall `json:"function"`
}

type wireFunctionCall struct {
	Name      string `json:"name"`
	Arguments string `json:"arguments"`
}

func usesOssImageURL(messages []wireMessage) bool {
	for _, message := range messages {
		parts, ok := message.Content.([]wireContentPart)
		if !ok {
			continue
		}
		for _, part := range parts {
			if part.ImageURL != nil && strings.HasPrefix(strings.ToLower(strings.TrimSpace(part.ImageURL.URL)), "oss://") {
				return true
			}
		}
	}
	return false
}

func buildMessages(in []*schema.Message, kind Kind) ([]wireMessage, error) {
	out := make([]wireMessage, 0, len(in))
	for i, msg := range in {
		if msg == nil {
			return nil, fmt.Errorf("messages[%d] is nil", i)
		}
		converted, err := buildMessage(msg, kind)
		if err != nil {
			return nil, fmt.Errorf("messages[%d] (%s): %w", i, msg.Role, err)
		}
		out = append(out, converted)
	}
	return out, nil
}

func buildMessage(msg *schema.Message, kind Kind) (wireMessage, error) {
	switch msg.Role {
	case schema.System, schema.User, schema.Assistant, schema.Tool:
	default:
		return wireMessage{}, fmt.Errorf("unsupported message role %q", msg.Role)
	}

	wire := wireMessage{
		Role:       string(msg.Role),
		ToolCallID: msg.ToolCallID,
	}
	if msg.Role == schema.Assistant && msg.ReasoningContent != "" {
		wire.ReasoningContent = msg.ReasoningContent
	}

	var (
		parts []wireContentPart
		err   error
	)
	switch {
	case len(msg.UserInputMultiContent) > 0:
		parts, err = buildInputParts(msg.Role, msg.UserInputMultiContent, kind)
	case len(msg.AssistantGenMultiContent) > 0:
		parts, err = buildOutputParts(msg.Role, msg.AssistantGenMultiContent, kind)
	case len(msg.MultiContent) > 0:
		parts, err = buildLegacyParts(msg.Role, msg.MultiContent, kind)
	}
	if err != nil {
		return wireMessage{}, err
	}
	if len(parts) > 0 {
		wire.Content = parts
	} else if msg.Content != "" || msg.Role == schema.Tool {
		wire.Content = msg.Content
	}

	if msg.Role == schema.Assistant && len(msg.ToolCalls) > 0 {
		wire.ToolCalls = make([]wireToolCall, 0, len(msg.ToolCalls))
		for _, call := range msg.ToolCalls {
			callType := call.Type
			if callType == "" {
				callType = "function"
			}
			wire.ToolCalls = append(wire.ToolCalls, wireToolCall{
				ID:   call.ID,
				Type: callType,
				Function: wireFunctionCall{
					Name:      call.Function.Name,
					Arguments: call.Function.Arguments,
				},
			})
		}
	}

	return wire, nil
}

func buildInputParts(role schema.RoleType, parts []schema.MessageInputPart, kind Kind) ([]wireContentPart, error) {
	out := make([]wireContentPart, 0, len(parts))
	for _, part := range parts {
		switch part.Type {
		case schema.ChatMessagePartTypeText:
			out = append(out, wireContentPart{Type: "text", Text: part.Text})
		case schema.ChatMessagePartTypeImageURL:
			if part.Image == nil {
				return nil, fmt.Errorf("image part is missing image data")
			}
			converted, err := buildInputImage(role, part.Image, kind)
			if err != nil {
				return nil, err
			}
			out = append(out, converted)
		default:
			return nil, fmt.Errorf("unsupported message part type %q", part.Type)
		}
	}
	return out, nil
}

func buildOutputParts(role schema.RoleType, parts []schema.MessageOutputPart, kind Kind) ([]wireContentPart, error) {
	if role != schema.Assistant {
		return nil, fmt.Errorf("assistant output parts require assistant role, got %q", role)
	}
	out := make([]wireContentPart, 0, len(parts))
	for _, part := range parts {
		switch part.Type {
		case schema.ChatMessagePartTypeText:
			out = append(out, wireContentPart{Type: "text", Text: part.Text})
		default:
			return nil, fmt.Errorf("unsupported assistant content part type %q", part.Type)
		}
	}
	return out, nil
}

func buildLegacyParts(role schema.RoleType, parts []schema.ChatMessagePart, kind Kind) ([]wireContentPart, error) {
	out := make([]wireContentPart, 0, len(parts))
	for _, part := range parts {
		switch part.Type {
		case schema.ChatMessagePartTypeText:
			out = append(out, wireContentPart{Type: "text", Text: part.Text})
		case schema.ChatMessagePartTypeImageURL:
			if part.ImageURL == nil {
				return nil, fmt.Errorf("image_url part is missing image_url")
			}
			if role == schema.Assistant {
				return nil, fmt.Errorf("assistant messages do not support image input")
			}
			url := strings.TrimSpace(part.ImageURL.URL)
			if url == "" {
				return nil, fmt.Errorf("image_url part has empty url")
			}
			out = append(out, wireContentPart{
				Type: "image_url",
				ImageURL: &wireImageURL{
					URL:    url,
					Detail: string(part.ImageURL.Detail),
				},
			})
		default:
			return nil, fmt.Errorf("unsupported legacy message part type %q", part.Type)
		}
	}
	return out, nil
}

func buildInputImage(role schema.RoleType, image *schema.MessageInputImage, kind Kind) (wireContentPart, error) {
	if role == schema.Assistant {
		return wireContentPart{}, fmt.Errorf("assistant messages do not support image input")
	}
	common := image.MessagePartCommon
	if common.FileID != nil && strings.TrimSpace(*common.FileID) != "" {
		if kind == KindDeepSeek {
			return wireContentPart{Type: "file", FileID: strings.TrimSpace(*common.FileID)}, nil
		}
		return wireContentPart{}, fmt.Errorf("qwen does not support provider file_id references")
	}
	if common.URL != nil && strings.TrimSpace(*common.URL) != "" {
		return wireContentPart{
			Type: "image_url",
			ImageURL: &wireImageURL{
				URL:    strings.TrimSpace(*common.URL),
				Detail: string(image.Detail),
			},
		}, nil
	}
	if common.Base64Data != nil && *common.Base64Data != "" {
		if strings.TrimSpace(common.MIMEType) == "" {
			return wireContentPart{}, fmt.Errorf("mimetype is required when using base64 image data")
		}
		return wireContentPart{
			Type: "image_url",
			ImageURL: &wireImageURL{
				URL:    "data:" + common.MIMEType + ";base64," + *common.Base64Data,
				Detail: string(image.Detail),
			},
		}, nil
	}
	return wireContentPart{}, fmt.Errorf("image part requires url, base64 data, or file id")
}

func buildTools(tools []*schema.ToolInfo) ([]wireTool, error) {
	if len(tools) == 0 {
		return nil, nil
	}
	out := make([]wireTool, 0, len(tools))
	for i, info := range tools {
		if info == nil {
			return nil, fmt.Errorf("tools[%d] is nil", i)
		}
		var parameters any
		if info.ParamsOneOf != nil {
			parameterSchema, err := info.ParamsOneOf.ToJSONSchema()
			if err != nil {
				return nil, fmt.Errorf("tool %q parameters: %w", info.Name, err)
			}
			parameters = parameterSchema
		}
		out = append(out, wireTool{
			Type: "function",
			Function: wireFunctionDefinition{
				Name:        info.Name,
				Description: info.Desc,
				Parameters:  parameters,
			},
		})
	}
	return out, nil
}

func buildToolChoice(choice *schema.ToolChoice, allowedNames []string, tools []*schema.ToolInfo) (any, error) {
	if choice == nil {
		return nil, nil
	}
	switch *choice {
	case schema.ToolChoiceForbidden:
		return "none", nil
	case schema.ToolChoiceAllowed:
		return "auto", nil
	case schema.ToolChoiceForced:
		if len(tools) == 0 {
			return nil, fmt.Errorf("tool_choice is forced but no tools are provided")
		}
		name := ""
		if len(allowedNames) == 1 {
			name = allowedNames[0]
		} else if len(tools) == 1 && tools[0] != nil {
			name = tools[0].Name
		}
		if name != "" {
			return map[string]any{
				"type":     "function",
				"function": map[string]any{"name": name},
			}, nil
		}
		return "required", nil
	default:
		return nil, fmt.Errorf("unsupported tool_choice %q", *choice)
	}
}

func marshalRequest(request *wireRequest, extraFields map[string]any) ([]byte, error) {
	encoded, err := json.Marshal(request)
	if err != nil {
		return nil, fmt.Errorf("encode request: %w", err)
	}
	if len(extraFields) == 0 {
		return encoded, nil
	}
	var fields map[string]json.RawMessage
	if err := json.Unmarshal(encoded, &fields); err != nil {
		return nil, fmt.Errorf("decode request for extra fields: %w", err)
	}
	for key, value := range extraFields {
		raw, err := json.Marshal(value)
		if err != nil {
			return nil, fmt.Errorf("encode extra field %q: %w", key, err)
		}
		fields[key] = raw
	}
	return json.Marshal(fields)
}
