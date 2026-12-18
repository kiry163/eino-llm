// Package chatcompletions 实现 OpenAI 兼容 Chat Completions 协议的公共请求/响应层。
package chatcompletions

import (
	"errors"
	"fmt"
	"net/http"
	"net/url"
	"strings"
	"time"

	"github.com/cloudwego/eino/components/model"
	"github.com/cloudwego/eino/schema"
)

// Kind 标识具体的供应商协议差异。
type Kind int

const (
	// KindDeepSeek 是 DeepSeek OpenAI 兼容接口。
	KindDeepSeek Kind = iota + 1
	// KindQwen 是 Qwen（DashScope 兼容模式）接口。
	KindQwen
)

// Config 是共享的客户端配置；具体供应商包会提供更窄的公开 Config。
type Config struct {
	Kind           Kind
	TypeName       string
	APIKey         string
	BaseURL        string
	Model          string
	Timeout        time.Duration
	HTTPClient     *http.Client
	ExtraHeaders   map[string]string
	Temperature    *float32
	TopP           *float32
	MaxTokens      *int
	Stop           []string
	EnableThinking *bool
	ExtraFields    map[string]any
}

// Client 同时实现 eino 的 model.ToolCallingChatModel。
type Client struct {
	kind           Kind
	typeName       string
	apiKey         string
	endpoint       string
	model          string
	httpClient     *http.Client
	extraHeaders   map[string]string
	temperature    *float32
	topP           *float32
	maxTokens      *int
	stop           []string
	enableThinking *bool
	extraFields    map[string]any
	tools          []*schema.ToolInfo
	toolChoice     *schema.ToolChoice
}

// New 校验配置并创建客户端。
func New(cfg Config) (*Client, error) {
	modelName := strings.TrimSpace(cfg.Model)
	if modelName == "" {
		return nil, errors.New("chatcompletions: model is required")
	}
	if cfg.Kind != KindDeepSeek && cfg.Kind != KindQwen {
		return nil, fmt.Errorf("chatcompletions: unsupported provider kind %d", cfg.Kind)
	}
	endpoint, err := chatCompletionsEndpoint(cfg.BaseURL)
	if err != nil {
		return nil, err
	}
	httpClient := cfg.HTTPClient
	if httpClient == nil {
		httpClient = &http.Client{Timeout: cfg.Timeout}
	}
	typeName := cfg.TypeName
	if typeName == "" {
		typeName = "ChatModel"
	}
	var extraFields map[string]any
	if len(cfg.ExtraFields) > 0 {
		extraFields = make(map[string]any, len(cfg.ExtraFields))
		for key, value := range cfg.ExtraFields {
			extraFields[key] = value
		}
	}
	var extraHeaders map[string]string
	if len(cfg.ExtraHeaders) > 0 {
		extraHeaders = make(map[string]string, len(cfg.ExtraHeaders))
		for key, value := range cfg.ExtraHeaders {
			extraHeaders[key] = value
		}
	}
	return &Client{
		kind:           cfg.Kind,
		typeName:       typeName,
		apiKey:         cfg.APIKey,
		endpoint:       endpoint,
		model:          modelName,
		httpClient:     httpClient,
		extraHeaders:   extraHeaders,
		temperature:    cloneFloat32(cfg.Temperature),
		topP:           cloneFloat32(cfg.TopP),
		maxTokens:      cloneInt(cfg.MaxTokens),
		stop:           append([]string(nil), cfg.Stop...),
		enableThinking: cloneBool(cfg.EnableThinking),
		extraFields:    extraFields,
	}, nil
}

func chatCompletionsEndpoint(base string) (string, error) {
	trimmed := strings.TrimSpace(base)
	if trimmed == "" {
		return "", errors.New("chatcompletions: base_url is required")
	}
	parsed, err := url.Parse(trimmed)
	if err != nil || parsed.Scheme == "" || parsed.Host == "" {
		return "", fmt.Errorf("chatcompletions: invalid base_url %q", base)
	}
	trimmed = strings.TrimRight(trimmed, "/")
	if strings.HasSuffix(trimmed, "/chat/completions") {
		return trimmed, nil
	}
	return trimmed + "/chat/completions", nil
}

func cloneFloat32(value *float32) *float32 {
	if value == nil {
		return nil
	}
	copied := *value
	return &copied
}

func cloneInt(value *int) *int {
	if value == nil {
		return nil
	}
	copied := *value
	return &copied
}

func cloneBool(value *bool) *bool {
	if value == nil {
		return nil
	}
	copied := *value
	return &copied
}

// GetType 返回 eino 组件类型名。
func (c *Client) GetType() string {
	return c.typeName
}

// IsCallbacksEnabled 表示客户端自行发出 eino callbacks。
func (c *Client) IsCallbacksEnabled() bool {
	return true
}

// WithTools 返回绑定了工具列表的客户端副本，不修改接收者。
func (c *Client) WithTools(tools []*schema.ToolInfo) (model.ToolCallingChatModel, error) {
	if len(tools) == 0 {
		return nil, errors.New("chatcompletions: no tools to bind")
	}
	derived := *c
	derived.tools = append([]*schema.ToolInfo(nil), tools...)
	choice := schema.ToolChoiceAllowed
	derived.toolChoice = &choice
	return &derived, nil
}
