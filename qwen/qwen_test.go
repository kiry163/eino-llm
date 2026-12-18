package qwen_test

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

	"github.com/cloudwego/eino/schema"
	"github.com/kiry163/eino-llm/qwen"
)

func TestGenerateQwenRequestAndResponse(t *testing.T) {
	var body map[string]any
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if got := r.Header.Get("X-DashScope-OssResourceResolve"); got != "" {
			t.Errorf("unexpected oss resolve header for inline data: %q", got)
		}
		raw, err := io.ReadAll(r.Body)
		if err != nil {
			t.Errorf("read body: %v", err)
			return
		}
		if err := json.Unmarshal(raw, &body); err != nil {
			t.Errorf("decode body: %v", err)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		fmt.Fprint(w, `{
			"id":"qwen-resp-1",
			"choices":[{
				"index":0,
				"message":{
					"role":"assistant",
					"content":"qwen answer",
					"reasoning_content":"qwen think"
				},
				"finish_reason":"stop"
			}],
			"usage":{
				"prompt_tokens":8,
				"completion_tokens":3,
				"total_tokens":11,
				"prompt_cache_hit_tokens":2
			}
		}`)
	}))
	defer server.Close()

	thinking := true
	chatModel, err := qwen.NewChatModel(context.Background(), &qwen.Config{
		APIKey:         "qwen-key",
		BaseURL:        server.URL,
		Model:          "qwen-plus",
		EnableThinking: &thinking,
	})
	if err != nil {
		t.Fatalf("NewChatModel: %v", err)
	}
	encoded := base64.StdEncoding.EncodeToString([]byte("jpeg"))
	response, err := chatModel.Generate(context.Background(), []*schema.Message{{
		Role: schema.User,
		UserInputMultiContent: []schema.MessageInputPart{
			{Type: schema.ChatMessagePartTypeText, Text: "what is this"},
			{
				Type: schema.ChatMessagePartTypeImageURL,
				Image: &schema.MessageInputImage{MessagePartCommon: schema.MessagePartCommon{
					Base64Data: &encoded,
					MIMEType:   "image/jpeg",
				}},
			},
		},
	}})
	if err != nil {
		t.Fatalf("Generate: %v", err)
	}
	if body["model"] != "qwen-plus" {
		t.Fatalf("model = %v", body["model"])
	}
	if body["enable_thinking"] != true {
		t.Fatalf("enable_thinking = %v", body["enable_thinking"])
	}
	if _, ok := body["thinking"]; ok {
		t.Fatalf("unexpected thinking field: %#v", body["thinking"])
	}
	messages := body["messages"].([]any)
	content := messages[0].(map[string]any)["content"].([]any)
	imageURL := content[1].(map[string]any)["image_url"].(map[string]any)["url"]
	if imageURL != "data:image/jpeg;base64,"+encoded {
		t.Fatalf("image url = %v", imageURL)
	}
	if response.Content != "qwen answer" || response.ReasoningContent != "qwen think" {
		t.Fatalf("response = %+v", response)
	}
	if response.ResponseMeta == nil || response.ResponseMeta.Usage == nil {
		t.Fatalf("response meta = %+v", response.ResponseMeta)
	}
	usage := response.ResponseMeta.Usage
	if usage.PromptTokens != 8 || usage.CompletionTokens != 3 || usage.TotalTokens != 11 ||
		usage.PromptTokenDetails.CachedTokens != 2 {
		t.Fatalf("usage = %+v", usage)
	}
}

func TestQwenRejectsFileID(t *testing.T) {
	var requests atomic.Int32
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		requests.Add(1)
	}))
	defer server.Close()

	chatModel, err := qwen.NewChatModel(context.Background(), &qwen.Config{
		BaseURL: server.URL,
		Model:   "qwen-plus",
	})
	if err != nil {
		t.Fatalf("NewChatModel: %v", err)
	}
	fileID := "file-123"
	_, err = chatModel.Generate(context.Background(), []*schema.Message{{
		Role: schema.User,
		UserInputMultiContent: []schema.MessageInputPart{{
			Type: schema.ChatMessagePartTypeImageURL,
			Image: &schema.MessageInputImage{MessagePartCommon: schema.MessagePartCommon{
				FileID: &fileID,
			}},
		}},
	}})
	if err == nil || !strings.Contains(err.Error(), "file_id") {
		t.Fatalf("error = %v", err)
	}
	if requests.Load() != 0 {
		t.Fatalf("server received %d requests, want 0", requests.Load())
	}
}

func TestGenerateQwenAddsOssHeaderAndExtraHeaders(t *testing.T) {
	var (
		resolveHeader string
		extraHeader   string
		imageURL      string
	)
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		resolveHeader = r.Header.Get("X-DashScope-OssResourceResolve")
		extraHeader = r.Header.Get("X-Test")
		raw, err := io.ReadAll(r.Body)
		if err != nil {
			t.Errorf("read body: %v", err)
			return
		}
		var body map[string]any
		if err := json.Unmarshal(raw, &body); err != nil {
			t.Errorf("decode body: %v", err)
			return
		}
		messages := body["messages"].([]any)
		content := messages[0].(map[string]any)["content"].([]any)
		imageURL = content[0].(map[string]any)["image_url"].(map[string]any)["url"].(string)
		w.Header().Set("Content-Type", "application/json")
		fmt.Fprint(w, `{"id":"qwen-resp-oss","choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}]}`)
	}))
	defer server.Close()

	chatModel, err := qwen.NewChatModel(context.Background(), &qwen.Config{
		APIKey:       "qwen-key",
		BaseURL:      server.URL,
		Model:        "qwen3-vl-plus",
		ExtraHeaders: map[string]string{"X-Test": "1"},
	})
	if err != nil {
		t.Fatalf("NewChatModel: %v", err)
	}
	ossURL := "oss://dashscope-instant/xxx/2026-12-18/xxx/cat.png"
	response, err := chatModel.Generate(context.Background(), []*schema.Message{{
		Role: schema.User,
		UserInputMultiContent: []schema.MessageInputPart{{
			Type:  schema.ChatMessagePartTypeImageURL,
			Image: &schema.MessageInputImage{MessagePartCommon: schema.MessagePartCommon{URL: &ossURL}},
		}},
	}})
	if err != nil {
		t.Fatalf("Generate: %v", err)
	}
	if response.Content != "ok" {
		t.Fatalf("response = %+v", response)
	}
	if resolveHeader != "enable" {
		t.Fatalf("X-DashScope-OssResourceResolve = %q, want enable", resolveHeader)
	}
	if extraHeader != "1" {
		t.Fatalf("X-Test = %q, want 1", extraHeader)
	}
	if imageURL != ossURL {
		t.Fatalf("image_url = %q", imageURL)
	}
}
