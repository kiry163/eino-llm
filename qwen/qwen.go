// Package qwen 提供基于 Qwen（DashScope OpenAI 兼容模式）的 eino ChatModel 实现。
package qwen

import (
	"context"
	"fmt"
	"net/http"
	"time"

	"github.com/cloudwego/eino/components"
	"github.com/cloudwego/eino/components/model"
	"github.com/cloudwego/eino/schema"
	"github.com/kiry163/eino-llm/internal/chatcompletions"
)

// DefaultBaseURL 是 DashScope OpenAI 兼容模式的默认地址。
const DefaultBaseURL = "https://dashscope.aliyuncs.com/compatible-mode/v1"

// Config 是 Qwen ChatModel 的配置。
type Config struct {
	APIKey         string
	BaseURL        string
	Model          string
	Timeout        time.Duration
	HTTPClient     *http.Client
	Temperature    *float32
	TopP           *float32
	MaxTokens      *int
	Stop           []string
	EnableThinking *bool
	// ExtraHeaders 会附加到每次模型请求的 HTTP 请求头。
	ExtraHeaders map[string]string
	// ExtraFields 会合并到请求体顶层，可用于传递供应商扩展字段。
	ExtraFields map[string]any
}

// ChatModel 实现 eino 的 model.ToolCallingChatModel。
type ChatModel struct {
	inner *chatcompletions.Client
}

var (
	_ model.ToolCallingChatModel = (*ChatModel)(nil)
	_ components.Typer           = (*ChatModel)(nil)
	_ components.Checker         = (*ChatModel)(nil)
)

// NewChatModel 创建 Qwen ChatModel。
func NewChatModel(_ context.Context, cfg *Config) (*ChatModel, error) {
	if cfg == nil {
		return nil, fmt.Errorf("qwen: config is required")
	}
	baseURL := cfg.BaseURL
	if baseURL == "" {
		baseURL = DefaultBaseURL
	}
	inner, err := chatcompletions.New(chatcompletions.Config{
		Kind:           chatcompletions.KindQwen,
		TypeName:       "QwenChatModel",
		APIKey:         cfg.APIKey,
		BaseURL:        baseURL,
		Model:          cfg.Model,
		Timeout:        cfg.Timeout,
		HTTPClient:     cfg.HTTPClient,
		ExtraHeaders:   cfg.ExtraHeaders,
		Temperature:    cfg.Temperature,
		TopP:           cfg.TopP,
		MaxTokens:      cfg.MaxTokens,
		Stop:           cfg.Stop,
		EnableThinking: cfg.EnableThinking,
		ExtraFields:    cfg.ExtraFields,
	})
	if err != nil {
		return nil, err
	}
	return &ChatModel{inner: inner}, nil
}

// Generate 发起一次非流式对话请求。
func (m *ChatModel) Generate(ctx context.Context, in []*schema.Message, opts ...model.Option) (*schema.Message, error) {
	return m.inner.Generate(ctx, in, opts...)
}

// Stream 发起一次流式对话请求。
func (m *ChatModel) Stream(ctx context.Context, in []*schema.Message, opts ...model.Option) (*schema.StreamReader[*schema.Message], error) {
	return m.inner.Stream(ctx, in, opts...)
}

// WithTools 返回绑定了工具列表的模型副本。
func (m *ChatModel) WithTools(tools []*schema.ToolInfo) (model.ToolCallingChatModel, error) {
	derived, err := m.inner.WithTools(tools)
	if err != nil {
		return nil, err
	}
	client, ok := derived.(*chatcompletions.Client)
	if !ok {
		return nil, fmt.Errorf("qwen: unexpected derived client type %T", derived)
	}
	return &ChatModel{inner: client}, nil
}

// GetType 返回 eino 组件类型名。
func (m *ChatModel) GetType() string {
	return m.inner.GetType()
}

// IsCallbacksEnabled 表示本实现自行发出 eino callbacks。
func (m *ChatModel) IsCallbacksEnabled() bool {
	return m.inner.IsCallbacksEnabled()
}
