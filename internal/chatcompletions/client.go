package chatcompletions

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strings"

	"github.com/cloudwego/eino/callbacks"
	"github.com/cloudwego/eino/components"
	"github.com/cloudwego/eino/components/model"
	"github.com/cloudwego/eino/schema"
)

type preparedRequest struct {
	body          []byte
	callbackInput *model.CallbackInput
	headers       map[string]string
}

func (c *Client) prepare(in []*schema.Message, stream bool, opts ...model.Option) (*preparedRequest, error) {
	options := model.GetCommonOptions(&model.Options{
		Model:       &c.model,
		Temperature: c.temperature,
		TopP:        c.topP,
		MaxTokens:   c.maxTokens,
		Stop:        c.stop,
		Tools:       c.tools,
		ToolChoice:  c.toolChoice,
	}, opts...)

	modelName := c.model
	if options.Model != nil && strings.TrimSpace(*options.Model) != "" {
		modelName = strings.TrimSpace(*options.Model)
	}

	messages, err := buildMessages(in, c.kind)
	if err != nil {
		return nil, err
	}
	tools, err := buildTools(options.Tools)
	if err != nil {
		return nil, err
	}
	toolChoice, err := buildToolChoice(options.ToolChoice, options.AllowedToolNames, options.Tools)
	if err != nil {
		return nil, err
	}

	request := &wireRequest{
		Model:       modelName,
		Messages:    messages,
		Tools:       tools,
		ToolChoice:  toolChoice,
		Stream:      stream,
		Temperature: cloneFloat32(options.Temperature),
		TopP:        cloneFloat32(options.TopP),
		MaxTokens:   cloneInt(options.MaxTokens),
		Stop:        append([]string(nil), options.Stop...),
	}
	if stream {
		request.StreamOptions = &wireStreamOptions{IncludeUsage: true}
	}

	extraFields := make(map[string]any, len(c.extraFields)+1)
	if c.enableThinking != nil {
		switch c.kind {
		case KindDeepSeek:
			state := "disabled"
			if *c.enableThinking {
				state = "enabled"
			}
			extraFields["thinking"] = map[string]any{"type": state}
		case KindQwen:
			extraFields["enable_thinking"] = *c.enableThinking
		}
	}
	for key, value := range c.extraFields {
		extraFields[key] = value
	}

	body, err := marshalRequest(request, extraFields)
	if err != nil {
		return nil, err
	}

	callbackInput := &model.CallbackInput{
		Messages:   in,
		Tools:      options.Tools,
		ToolChoice: options.ToolChoice,
		Config: &model.Config{
			Model:       modelName,
			MaxTokens:   derefInt(options.MaxTokens),
			Temperature: derefFloat32(options.Temperature),
			TopP:        derefFloat32(options.TopP),
			Stop:        append([]string(nil), options.Stop...),
		},
	}
	var headers map[string]string
	if c.kind == KindQwen && usesOssImageURL(messages) {
		headers = map[string]string{"X-DashScope-OssResourceResolve": "enable"}
	}
	return &preparedRequest{body: body, callbackInput: callbackInput, headers: headers}, nil
}

func derefInt(value *int) int {
	if value == nil {
		return 0
	}
	return *value
}

func derefFloat32(value *float32) float32 {
	if value == nil {
		return 0
	}
	return *value
}

func (c *Client) doRequest(ctx context.Context, body []byte, stream bool, headers map[string]string) (*http.Response, error) {
	request, err := http.NewRequestWithContext(ctx, http.MethodPost, c.endpoint, bytes.NewReader(body))
	if err != nil {
		return nil, fmt.Errorf("%s: build request: %w", c.typeName, err)
	}
	for key, value := range c.extraHeaders {
		request.Header.Set(key, value)
	}
	for key, value := range headers {
		request.Header.Set(key, value)
	}
	request.Header.Set("Content-Type", "application/json")
	if c.apiKey != "" {
		request.Header.Set("Authorization", "Bearer "+c.apiKey)
	}
	if stream {
		request.Header.Set("Accept", "text/event-stream")
	}
	response, err := c.httpClient.Do(request)
	if err != nil {
		return nil, fmt.Errorf("%s chat completion request failed: %w", c.typeName, err)
	}
	if response.StatusCode < http.StatusOK || response.StatusCode >= http.StatusMultipleChoices {
		defer response.Body.Close()
		detail, _ := io.ReadAll(io.LimitReader(response.Body, 64*1024))
		return nil, fmt.Errorf("%s chat completion failed: HTTP %d: %s",
			c.typeName, response.StatusCode, strings.TrimSpace(string(detail)))
	}
	return response, nil
}

// Generate 发起一次非流式请求。
func (c *Client) Generate(ctx context.Context, in []*schema.Message, opts ...model.Option) (out *schema.Message, err error) {
	ctx = callbacks.EnsureRunInfo(ctx, c.GetType(), components.ComponentOfChatModel)
	prepared, err := c.prepare(in, false, opts...)
	if err != nil {
		return nil, err
	}
	ctx = callbacks.OnStart(ctx, prepared.callbackInput)
	defer func() {
		if err != nil {
			callbacks.OnError(ctx, err)
		}
	}()

	response, err := c.doRequest(ctx, prepared.body, false, prepared.headers)
	if err != nil {
		return nil, err
	}
	defer response.Body.Close()

	raw, err := io.ReadAll(response.Body)
	if err != nil {
		return nil, fmt.Errorf("%s: read response: %w", c.typeName, err)
	}
	var decoded wireResponse
	if unmarshalErr := json.Unmarshal(raw, &decoded); unmarshalErr != nil {
		err = fmt.Errorf("%s: decode response: %w", c.typeName, unmarshalErr)
		return nil, err
	}
	choice, ok := firstChoice(decoded.Choices)
	if !ok {
		err = fmt.Errorf("%s: response has no choices", c.typeName)
		return nil, err
	}
	out = responseMessage(
		choice.Message.Role,
		choice.Message.Content,
		choice.Message.ReasoningContent,
		choice.Message.Reasoning,
		choice.Message.ToolCalls,
		choice.FinishReason,
		decoded.Usage,
	)
	callbacks.OnEnd(ctx, &model.CallbackOutput{
		Message:    out,
		Config:     prepared.callbackInput.Config,
		TokenUsage: decoded.Usage.toModel(),
	})
	return out, nil
}
