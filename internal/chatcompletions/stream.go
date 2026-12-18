package chatcompletions

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"strings"

	"github.com/cloudwego/eino/callbacks"
	"github.com/cloudwego/eino/components"
	"github.com/cloudwego/eino/components/model"
	"github.com/cloudwego/eino/schema"
)

var errStreamClosed = errors.New("chatcompletions: stream consumer closed")

// Stream 发起一次流式请求，按 eino 的流式消息块语义返回增量。
func (c *Client) Stream(ctx context.Context, in []*schema.Message, opts ...model.Option) (*schema.StreamReader[*schema.Message], error) {
	ctx = callbacks.EnsureRunInfo(ctx, c.GetType(), components.ComponentOfChatModel)
	prepared, err := c.prepare(in, true, opts...)
	if err != nil {
		return nil, err
	}
	ctx = callbacks.OnStart(ctx, prepared.callbackInput)

	response, err := c.doRequest(ctx, prepared.body, true, prepared.headers)
	if err != nil {
		callbacks.OnError(ctx, err)
		return nil, err
	}

	pipe, writer := schema.Pipe[*model.CallbackOutput](1)
	go c.readStream(ctx, response.Body, prepared, writer)

	_, callbackStream := callbacks.OnEndWithStreamOutput(ctx, schema.StreamReaderWithConvert(pipe,
		func(src *model.CallbackOutput) (callbacks.CallbackOutput, error) {
			return src, nil
		}))
	out := schema.StreamReaderWithConvert(callbackStream,
		func(src callbacks.CallbackOutput) (*schema.Message, error) {
			output, ok := src.(*model.CallbackOutput)
			if !ok || output == nil || output.Message == nil {
				return nil, schema.ErrNoValue
			}
			return output.Message, nil
		})
	return out, nil
}

func (c *Client) readStream(
	ctx context.Context,
	body io.ReadCloser,
	prepared *preparedRequest,
	writer *schema.StreamWriter[*model.CallbackOutput],
) {
	defer writer.Close()
	defer body.Close()

	reader := bufio.NewReader(body)
	var pending []string
	done := false

	process := func(payload string) error {
		trimmed := strings.TrimSpace(payload)
		if trimmed == "[DONE]" {
			done = true
			return nil
		}
		var chunk wireResponse
		if err := json.Unmarshal([]byte(trimmed), &chunk); err != nil {
			return fmt.Errorf("%s: decode stream chunk: %w", c.typeName, err)
		}
		for _, msg := range streamMessages(chunk) {
			closed := writer.Send(&model.CallbackOutput{
				Message:    msg,
				Config:     prepared.callbackInput.Config,
				TokenUsage: chunk.Usage.toModel(),
			}, nil)
			if closed {
				return errStreamClosed
			}
		}
		return nil
	}

	flush := func() error {
		if len(pending) == 0 {
			return nil
		}
		payload := strings.Join(pending, "\n")
		pending = nil
		return process(payload)
	}

	for !done {
		line, readErr := reader.ReadString('\n')
		if len(line) > 0 {
			line = strings.TrimRight(line, "\r\n")
			switch {
			case line == "":
				if err := flush(); err != nil {
					if !errors.Is(err, errStreamClosed) {
						_ = writer.Send(nil, err)
					}
					return
				}
			case strings.HasPrefix(line, "data:"):
				value := strings.TrimPrefix(line, "data:")
				if strings.HasPrefix(value, " ") {
					value = value[1:]
				}
				pending = append(pending, value)
				joined := strings.Join(pending, "\n")
				if strings.TrimSpace(joined) == "[DONE]" {
					pending = nil
					done = true
					break
				}
				if json.Valid([]byte(joined)) {
					payload := joined
					pending = nil
					if err := process(payload); err != nil {
						if !errors.Is(err, errStreamClosed) {
							_ = writer.Send(nil, err)
						}
						return
					}
				}
			}
		}
		if readErr != nil {
			if errors.Is(readErr, io.EOF) {
				if err := flush(); err != nil {
					if !errors.Is(err, errStreamClosed) {
						_ = writer.Send(nil, err)
					}
					return
				}
				if ctx.Err() != nil {
					_ = writer.Send(nil, ctx.Err())
				}
				return
			}
			_ = writer.Send(nil, fmt.Errorf("%s: read stream: %w", c.typeName, readErr))
			return
		}
	}
}

func streamMessages(chunk wireResponse) []*schema.Message {
	var out []*schema.Message
	if choice, ok := firstChoice(chunk.Choices); ok {
		msg := responseMessage(
			choice.Delta.Role,
			choice.Delta.Content,
			choice.Delta.ReasoningContent,
			choice.Delta.Reasoning,
			choice.Delta.ToolCalls,
			choice.FinishReason,
			chunk.Usage,
		)
		if msg.Content != "" || msg.ReasoningContent != "" || len(msg.ToolCalls) > 0 ||
			choice.FinishReason != "" || chunk.Usage != nil {
			out = append(out, msg)
		}
	} else if chunk.Usage != nil {
		out = append(out, &schema.Message{
			Role: schema.Assistant,
			ResponseMeta: &schema.ResponseMeta{
				Usage: chunk.Usage.toSchema(),
			},
		})
	}
	return out
}
