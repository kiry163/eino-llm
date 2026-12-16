package deepseek_test

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/cloudwego/eino/callbacks"
	"github.com/cloudwego/eino/components"
	"github.com/cloudwego/eino/components/model"
	"github.com/cloudwego/eino/schema"
	"github.com/kiry163/eino-llm/deepseek"
)

type capturedRequest struct {
	Method        string
	Path          string
	Authorization string
	Body          map[string]any
	Raw           []byte
}

func readCapture(t *testing.T, r *http.Request) capturedRequest {
	t.Helper()
	raw, err := io.ReadAll(r.Body)
	if err != nil {
		t.Fatalf("read request body: %v", err)
	}
	var body map[string]any
	if err := json.Unmarshal(raw, &body); err != nil {
		t.Fatalf("decode request body: %v\n%s", err, raw)
	}
	return capturedRequest{
		Method:        r.Method,
		Path:          r.URL.Path,
		Authorization: r.Header.Get("Authorization"),
		Body:          body,
		Raw:           raw,
	}
}

func lookupToolInfo() *schema.ToolInfo {
	return &schema.ToolInfo{
		Name: "lookup",
		Desc: "look up a value",
		ParamsOneOf: schema.NewParamsOneOfByParams(map[string]*schema.ParameterInfo{
			"q": {Type: schema.String, Desc: "query", Required: true},
		}),
	}
}

func TestGenerateDeepSeekRequestAndResponse(t *testing.T) {
	var captured capturedRequest
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		captured = readCapture(t, r)
		w.Header().Set("Content-Type", "application/json")
		fmt.Fprint(w, `{
			"id":"resp-1",
			"choices":[{
				"index":0,
				"message":{
					"role":"assistant",
					"content":"answer",
					"reasoning_content":"think",
					"tool_calls":[{
						"id":"call_2",
						"type":"function",
						"function":{"name":"lookup","arguments":"{\"q\":\"y\"}"}
					}]
				},
				"finish_reason":"tool_calls"
			}],
			"usage":{
				"prompt_tokens":12,
				"completion_tokens":5,
				"total_tokens":17,
				"prompt_tokens_details":{"cached_tokens":3},
				"completion_tokens_details":{"reasoning_tokens":2}
			}
		}`)
	}))
	defer server.Close()

	chatModel, err := deepseek.NewChatModel(context.Background(), &deepseek.Config{
		APIKey:         "test-key",
		BaseURL:        server.URL + "/v1",
		Model:          "deepseek-flash",
		EnableThinking: boolPtr(true),
		ExtraFields:    map[string]any{"top_k": 20},
	})
	if err != nil {
		t.Fatalf("NewChatModel: %v", err)
	}
	bound, err := chatModel.WithTools([]*schema.ToolInfo{lookupToolInfo()})
	if err != nil {
		t.Fatalf("WithTools: %v", err)
	}

	encodedImage := base64.StdEncoding.EncodeToString([]byte("png"))
	fileID := "file-123"
	messages := []*schema.Message{
		schema.SystemMessage("sys"),
		{
			Role: schema.User,
			UserInputMultiContent: []schema.MessageInputPart{
				{Type: schema.ChatMessagePartTypeText, Text: "describe"},
				{
					Type: schema.ChatMessagePartTypeImageURL,
					Image: &schema.MessageInputImage{
						MessagePartCommon: schema.MessagePartCommon{
							Base64Data: &encodedImage,
							MIMEType:   "image/png",
						},
						Detail: schema.ImageURLDetailLow,
					},
				},
			},
		},
		{
			Role:             schema.Assistant,
			ReasoningContent: "thinking",
			ToolCalls: []schema.ToolCall{{
				ID:   "call_1",
				Type: "function",
				Function: schema.FunctionCall{
					Name:      "lookup",
					Arguments: `{"q":"x"}`,
				},
			}},
		},
		{
			Role:       schema.Tool,
			ToolCallID: "call_1",
			ToolName:   "lookup",
			UserInputMultiContent: []schema.MessageInputPart{
				{Type: schema.ChatMessagePartTypeText, Text: "loaded image"},
				{
					Type: schema.ChatMessagePartTypeImageURL,
					Image: &schema.MessageInputImage{MessagePartCommon: schema.MessagePartCommon{
						Base64Data: &encodedImage,
						MIMEType:   "image/png",
					}},
				},
			},
		},
		{
			Role:       schema.Tool,
			ToolCallID: "call_2",
			UserInputMultiContent: []schema.MessageInputPart{
				{Type: schema.ChatMessagePartTypeText, Text: "loaded file"},
				{
					Type: schema.ChatMessagePartTypeImageURL,
					Image: &schema.MessageInputImage{MessagePartCommon: schema.MessagePartCommon{
						FileID:   &fileID,
						MIMEType: "image/png",
					}},
				},
			},
		},
	}

	var (
		startCount  int
		endCount    int
		errorCount  int
		callbackIn  *model.CallbackInput
		callbackOut *model.CallbackOutput
	)
	handler := callbacks.NewHandlerBuilder().
		OnStartFn(func(ctx context.Context, _ *callbacks.RunInfo, input callbacks.CallbackInput) context.Context {
			startCount++
			callbackIn, _ = input.(*model.CallbackInput)
			return ctx
		}).
		OnEndFn(func(ctx context.Context, _ *callbacks.RunInfo, output callbacks.CallbackOutput) context.Context {
			endCount++
			callbackOut, _ = output.(*model.CallbackOutput)
			return ctx
		}).
		OnErrorFn(func(ctx context.Context, _ *callbacks.RunInfo, _ error) context.Context {
			errorCount++
			return ctx
		}).
		Build()
	ctx := callbacks.InitCallbacks(context.Background(), &callbacks.RunInfo{
		Name:      "test",
		Type:      "DeepSeekChatModel",
		Component: components.ComponentOfChatModel,
	}, handler)

	response, err := bound.Generate(ctx, messages, model.WithToolChoice(schema.ToolChoiceForced))
	if err != nil {
		t.Fatalf("Generate: %v", err)
	}

	if captured.Method != http.MethodPost || captured.Path != "/v1/chat/completions" {
		t.Fatalf("request = %s %s", captured.Method, captured.Path)
	}
	if captured.Authorization != "Bearer test-key" {
		t.Fatalf("Authorization = %q", captured.Authorization)
	}
	if got := captured.Body["model"]; got != "deepseek-flash" {
		t.Fatalf("model = %v", got)
	}
	if got := captured.Body["top_k"]; got != float64(20) {
		t.Fatalf("top_k = %v", got)
	}
	thinking, ok := captured.Body["thinking"].(map[string]any)
	if !ok || thinking["type"] != "enabled" {
		t.Fatalf("thinking = %#v", captured.Body["thinking"])
	}
	if got := captured.Body["tool_choice"].(map[string]any)["function"].(map[string]any)["name"]; got != "lookup" {
		t.Fatalf("tool_choice = %#v", captured.Body["tool_choice"])
	}
	tools := captured.Body["tools"].([]any)
	if len(tools) != 1 {
		t.Fatalf("tools = %#v", tools)
	}

	wireMessages := captured.Body["messages"].([]any)
	if len(wireMessages) != len(messages) {
		t.Fatalf("messages len = %d, want %d", len(wireMessages), len(messages))
	}
	// user image -> data URL image_url
	userContent := wireMessages[1].(map[string]any)["content"].([]any)
	imagePart := userContent[1].(map[string]any)
	if imagePart["type"] != "image_url" {
		t.Fatalf("user image part = %#v", imagePart)
	}
	imageURL := imagePart["image_url"].(map[string]any)
	wantURL := "data:image/png;base64," + encodedImage
	if imageURL["url"] != wantURL || imageURL["detail"] != "low" {
		t.Fatalf("user image_url = %#v", imageURL)
	}

	// tool message keeps tool_call_id and content array with image
	toolMessage := wireMessages[3].(map[string]any)
	if toolMessage["role"] != "tool" || toolMessage["tool_call_id"] != "call_1" {
		t.Fatalf("tool message = %#v", toolMessage)
	}
	toolContent := toolMessage["content"].([]any)
	if toolContent[1].(map[string]any)["type"] != "image_url" {
		t.Fatalf("tool image content = %#v", toolContent)
	}

	// DeepSeek FileID -> file content block
	fileMessage := wireMessages[4].(map[string]any)
	fileContent := fileMessage["content"].([]any)
	filePart := fileContent[1].(map[string]any)
	if filePart["type"] != "file" || filePart["file_id"] != "file-123" {
		t.Fatalf("file content part = %#v", filePart)
	}

	// assistant reasoning_content and tool_calls are replayed
	assistant := wireMessages[2].(map[string]any)
	if assistant["reasoning_content"] != "thinking" || len(assistant["tool_calls"].([]any)) != 1 {
		t.Fatalf("assistant message = %#v", assistant)
	}

	if response.Role != schema.Assistant || response.Content != "answer" || response.ReasoningContent != "think" {
		t.Fatalf("response = %+v", response)
	}
	if len(response.ToolCalls) != 1 || response.ToolCalls[0].ID != "call_2" ||
		response.ToolCalls[0].Function.Name != "lookup" ||
		response.ToolCalls[0].Function.Arguments != `{"q":"y"}` {
		t.Fatalf("response tool calls = %+v", response.ToolCalls)
	}
	if response.ResponseMeta == nil || response.ResponseMeta.FinishReason != "tool_calls" ||
		response.ResponseMeta.Usage == nil {
		t.Fatalf("response meta = %+v", response.ResponseMeta)
	}
	usage := response.ResponseMeta.Usage
	if usage.PromptTokens != 12 || usage.CompletionTokens != 5 || usage.TotalTokens != 17 ||
		usage.PromptTokenDetails.CachedTokens != 3 || usage.CompletionTokensDetails.ReasoningTokens != 2 {
		t.Fatalf("usage = %+v", usage)
	}

	if startCount != 1 || endCount != 1 || errorCount != 0 {
		t.Fatalf("callbacks start=%d end=%d error=%d", startCount, endCount, errorCount)
	}
	if callbackIn == nil || len(callbackIn.Messages) != len(messages) || callbackIn.Config == nil {
		t.Fatalf("callback input = %+v", callbackIn)
	}
	if callbackOut == nil || callbackOut.Message == nil || callbackOut.TokenUsage == nil {
		t.Fatalf("callback output = %+v", callbackOut)
	}
	if callbackOut.TokenUsage.PromptTokens != 12 || callbackOut.TokenUsage.PromptTokenDetails.CachedTokens != 3 ||
		callbackOut.TokenUsage.CompletionTokensDetails.ReasoningTokens != 2 {
		t.Fatalf("callback usage = %+v", callbackOut.TokenUsage)
	}
}

func TestGenerateDeepSeekRejectsAssistantImage(t *testing.T) {
	var requests atomic.Int32
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		requests.Add(1)
		w.WriteHeader(http.StatusInternalServerError)
	}))
	defer server.Close()

	chatModel, err := deepseek.NewChatModel(context.Background(), &deepseek.Config{
		BaseURL: server.URL,
		Model:   "deepseek-flash",
	})
	if err != nil {
		t.Fatalf("NewChatModel: %v", err)
	}
	encoded := base64.StdEncoding.EncodeToString([]byte("png"))
	_, err = chatModel.Generate(context.Background(), []*schema.Message{{
		Role: schema.Assistant,
		UserInputMultiContent: []schema.MessageInputPart{{
			Type: schema.ChatMessagePartTypeImageURL,
			Image: &schema.MessageInputImage{MessagePartCommon: schema.MessagePartCommon{
				Base64Data: &encoded,
				MIMEType:   "image/png",
			}},
		}},
	}})
	if err == nil || !strings.Contains(err.Error(), "assistant") {
		t.Fatalf("error = %v", err)
	}
	if requests.Load() != 0 {
		t.Fatalf("server received %d requests, want 0", requests.Load())
	}
}

func TestStreamDeepSeek(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		captured := readCapture(t, r)
		if captured.Body["stream"] != true {
			t.Errorf("stream = %v", captured.Body["stream"])
		}
		options, _ := captured.Body["stream_options"].(map[string]any)
		if options["include_usage"] != true {
			t.Errorf("stream_options = %#v", captured.Body["stream_options"])
		}
		w.Header().Set("Content-Type", "text/event-stream")
		flusher, _ := w.(http.Flusher)
		chunks := []string{
			`data: {"id":"chatcmpl-1","choices":[{"index":0,"delta":{"role":"assistant","reasoning_content":"think "},"finish_reason":null}]}`,
			`data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"lookup","arguments":"{\"q\":"}}]}}]}`,
			`data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\"x\"}"}}]}}]}`,
			`data: {"choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}`,
			`data: {"choices":[],"usage":{"prompt_tokens":10,"completion_tokens":4,"total_tokens":14,"prompt_cache_hit_tokens":2,"completion_tokens_details":{"reasoning_tokens":1}}}`,
			`data: [DONE]`,
		}
		for _, chunk := range chunks {
			fmt.Fprintln(w, chunk)
			fmt.Fprintln(w)
			if flusher != nil {
				flusher.Flush()
			}
		}
	}))
	defer server.Close()

	chatModel, err := deepseek.NewChatModel(context.Background(), &deepseek.Config{
		BaseURL: server.URL,
		Model:   "deepseek-flash",
	})
	if err != nil {
		t.Fatalf("NewChatModel: %v", err)
	}
	stream, err := chatModel.Stream(context.Background(), []*schema.Message{schema.UserMessage("hi")})
	if err != nil {
		t.Fatalf("Stream: %v", err)
	}
	defer stream.Close()

	var chunks []*schema.Message
	for {
		msg, err := stream.Recv()
		if err == io.EOF {
			break
		}
		if err != nil {
			t.Fatalf("Recv: %v", err)
		}
		chunks = append(chunks, msg)
	}
	if len(chunks) != 5 {
		t.Fatalf("chunks len = %d, want 5", len(chunks))
	}
	merged, err := schema.ConcatMessages(chunks)
	if err != nil {
		t.Fatalf("ConcatMessages: %v", err)
	}
	if merged.ReasoningContent != "think " {
		t.Fatalf("reasoning = %q", merged.ReasoningContent)
	}
	if len(merged.ToolCalls) != 1 {
		t.Fatalf("tool calls = %+v", merged.ToolCalls)
	}
	call := merged.ToolCalls[0]
	if call.ID != "call_1" || call.Type != "function" || call.Function.Name != "lookup" ||
		call.Function.Arguments != `{"q":"x"}` {
		t.Fatalf("merged tool call = %+v", call)
	}
	if merged.ResponseMeta == nil || merged.ResponseMeta.FinishReason != "tool_calls" ||
		merged.ResponseMeta.Usage == nil {
		t.Fatalf("merged meta = %+v", merged.ResponseMeta)
	}
	usage := merged.ResponseMeta.Usage
	if usage.PromptTokens != 10 || usage.CompletionTokens != 4 || usage.TotalTokens != 14 ||
		usage.PromptTokenDetails.CachedTokens != 2 || usage.CompletionTokensDetails.ReasoningTokens != 1 {
		t.Fatalf("merged usage = %+v", usage)
	}
}

func TestGenerateHTTPError(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		http.Error(w, `{"error":{"message":"bad request"}}`, http.StatusBadRequest)
	}))
	defer server.Close()

	chatModel, err := deepseek.NewChatModel(context.Background(), &deepseek.Config{
		BaseURL: server.URL,
		Model:   "deepseek-flash",
	})
	if err != nil {
		t.Fatalf("NewChatModel: %v", err)
	}
	_, err = chatModel.Generate(context.Background(), []*schema.Message{schema.UserMessage("hi")})
	if err == nil || !strings.Contains(err.Error(), "HTTP 400") || !strings.Contains(err.Error(), "bad request") {
		t.Fatalf("error = %v", err)
	}
}

func boolPtr(v bool) *bool { return &v }
