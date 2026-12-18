# eino-llm

面向 [eino](https://github.com/cloudwego/eino) 的轻量模型适配库，目前支持 DeepSeek 与 Qwen 的
OpenAI 兼容 Chat Completions 接口。

## 定位

- 实现 eino 的 `model.ToolCallingChatModel`（`Generate` / `Stream` / `WithTools`）。
- 只负责请求构造、响应解析、流式 SSE、工具调用、`reasoning_content`、用量统计和 eino typed callbacks。
- 不包含文件上传、文件缓存、业务重试与 agent loop。图片上传等能力由宿主应用自行完成；本库只负责把
  已经解析好的 eino 消息内容序列化成供应商请求。

## 能力

- 消息角色：`system` / `user` / `assistant` / `tool`
- 内容块：`text`、`image_url`（`URL` 或 `Base64Data`，序列化为 data URL）
- DeepSeek：支持 `image` 的 `FileID` 字段序列化为 `{"type":"file","file_id":"..."}`；
  `EnableThinking` 映射为顶层 `thinking: {"type":"enabled"|"disabled"}`
- Qwen：`EnableThinking` 映射为顶层 `enable_thinking`；消息里出现 `oss://` 图片 URL 时自动附带
  `X-DashScope-OssResourceResolve: enable` 请求头
- 两个供应商都支持 `ExtraHeaders` 附加自定义 HTTP 请求头
- 工具定义、`tool_choice`、`ReasoningContent` 回传、缓存 token 与 reasoning token 用量
- 实现 `IsCallbacksEnabled() = true`，在每次模型调用上发出 eino typed callbacks
- `assistant` 消息携带图片会在请求前报错

## 使用

```go
import (
	"github.com/kiry163/eino-llm/deepseek"
	"github.com/kiry163/eino-llm/qwen"
)

m, err := deepseek.NewChatModel(ctx, &deepseek.Config{
	APIKey:  os.Getenv("DEEPSEEK_API_KEY"),
	BaseURL: "https://api.deepseek.com",
	Model:   "deepseek-flash",
})

m2, err := qwen.NewChatModel(ctx, &qwen.Config{
	APIKey:  os.Getenv("DASHSCOPE_API_KEY"),
	BaseURL: "https://dashscope.aliyuncs.com/compatible-mode/v1",
	Model:   "qwen-plus",
})
```

两者都返回 `*ChatModel`，可直接作为 eino 的 `model.ToolCallingChatModel` 使用。

## 测试

```sh
go test ./...
```

测试使用 `httptest` 模拟供应商接口，不会发起真实网络请求。
