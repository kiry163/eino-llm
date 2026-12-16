package chatcompletions

import (
	"strings"

	"github.com/cloudwego/eino/components/model"
	"github.com/cloudwego/eino/schema"
)

type wireResponse struct {
	ID      string       `json:"id"`
	Choices []wireChoice `json:"choices"`
	Usage   *wireUsage   `json:"usage"`
}

type wireChoice struct {
	Index        int                 `json:"index"`
	Message      wireResponseMessage `json:"message"`
	Delta        wireResponseMessage `json:"delta"`
	FinishReason string              `json:"finish_reason"`
}

type wireResponseMessage struct {
	Role             string                 `json:"role"`
	Content          *string                `json:"content"`
	ReasoningContent string                 `json:"reasoning_content"`
	Reasoning        string                 `json:"reasoning"`
	ToolCalls        []wireResponseToolCall `json:"tool_calls"`
}

type wireResponseToolCall struct {
	Index    *int             `json:"index"`
	ID       string           `json:"id"`
	Type     string           `json:"type"`
	Function wireFunctionCall `json:"function"`
}

type wireUsage struct {
	PromptTokens            int                          `json:"prompt_tokens"`
	CompletionTokens        int                          `json:"completion_tokens"`
	TotalTokens             int                          `json:"total_tokens"`
	PromptTokensDetails     *wirePromptTokensDetails     `json:"prompt_tokens_details"`
	CompletionTokensDetails *wireCompletionTokensDetails `json:"completion_tokens_details"`
	PromptCacheHitTokens    int                          `json:"prompt_cache_hit_tokens"`
}

type wirePromptTokensDetails struct {
	CachedTokens int `json:"cached_tokens"`
}

type wireCompletionTokensDetails struct {
	ReasoningTokens int `json:"reasoning_tokens"`
}

func (u *wireUsage) toSchema() *schema.TokenUsage {
	if u == nil {
		return nil
	}
	cachedTokens := 0
	if u.PromptTokensDetails != nil {
		cachedTokens = u.PromptTokensDetails.CachedTokens
	}
	if cachedTokens == 0 {
		cachedTokens = u.PromptCacheHitTokens
	}
	reasoningTokens := 0
	if u.CompletionTokensDetails != nil {
		reasoningTokens = u.CompletionTokensDetails.ReasoningTokens
	}
	totalTokens := u.TotalTokens
	if totalTokens == 0 {
		totalTokens = u.PromptTokens + u.CompletionTokens
	}
	return &schema.TokenUsage{
		PromptTokens: u.PromptTokens,
		PromptTokenDetails: schema.PromptTokenDetails{
			CachedTokens: cachedTokens,
		},
		CompletionTokens: u.CompletionTokens,
		TotalTokens:      totalTokens,
		CompletionTokensDetails: schema.CompletionTokensDetails{
			ReasoningTokens: reasoningTokens,
		},
	}
}

func (u *wireUsage) toModel() *model.TokenUsage {
	usage := u.toSchema()
	if usage == nil {
		return nil
	}
	return &model.TokenUsage{
		PromptTokens: usage.PromptTokens,
		PromptTokenDetails: model.PromptTokenDetails{
			CachedTokens: usage.PromptTokenDetails.CachedTokens,
		},
		CompletionTokens: usage.CompletionTokens,
		TotalTokens:      usage.TotalTokens,
		CompletionTokensDetails: model.CompletionTokensDetails{
			ReasoningTokens: usage.CompletionTokensDetails.ReasoningTokens,
		},
	}
}

func firstChoice(choices []wireChoice) (wireChoice, bool) {
	for _, choice := range choices {
		if choice.Index == 0 {
			return choice, true
		}
	}
	if len(choices) > 0 {
		return choices[0], true
	}
	return wireChoice{}, false
}

func toRole(role string) schema.RoleType {
	switch strings.ToLower(strings.TrimSpace(role)) {
	case "assistant":
		return schema.Assistant
	case "user":
		return schema.User
	case "system":
		return schema.System
	case "tool":
		return schema.Tool
	case "":
		return schema.Assistant
	default:
		return schema.RoleType(role)
	}
}

func responseMessage(role string, content *string, reasoningContent, reasoning string, calls []wireResponseToolCall, finishReason string, usage *wireUsage) *schema.Message {
	text := ""
	if content != nil {
		text = *content
	}
	reasoningText := reasoningContent
	if reasoningText == "" {
		reasoningText = reasoning
	}
	return &schema.Message{
		Role:             toRole(role),
		Content:          text,
		ReasoningContent: reasoningText,
		ToolCalls:        toToolCalls(calls),
		ResponseMeta: &schema.ResponseMeta{
			FinishReason: finishReason,
			Usage:        usage.toSchema(),
		},
	}
}

func toToolCalls(calls []wireResponseToolCall) []schema.ToolCall {
	if len(calls) == 0 {
		return nil
	}
	out := make([]schema.ToolCall, 0, len(calls))
	for _, call := range calls {
		callType := call.Type
		if callType == "" {
			callType = "function"
		}
		out = append(out, schema.ToolCall{
			Index: call.Index,
			ID:    call.ID,
			Type:  callType,
			Function: schema.FunctionCall{
				Name:      call.Function.Name,
				Arguments: call.Function.Arguments,
			},
		})
	}
	return out
}
