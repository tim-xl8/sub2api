package service

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/gin-gonic/gin"
)

const anthropicOverflowMessage = "Your input exceeds the context window of this model. Please adjust your input and try again."

type anthropicErrorBody struct {
	Type  string `json:"type"`
	Error struct {
		Type    string `json:"type"`
		Message string `json:"message"`
	} `json:"error"`
}

func newAnthropicErrorContext() (*gin.Context, *httptest.ResponseRecorder) {
	gin.SetMode(gin.TestMode)
	rec := httptest.NewRecorder()
	c, _ := gin.CreateTestContext(rec)
	c.Request = httptest.NewRequest(http.MethodPost, "/v1/messages", nil)
	return c, rec
}

func decodeAnthropicError(t *testing.T, raw []byte) anthropicErrorBody {
	t.Helper()
	var body anthropicErrorBody
	if err := json.Unmarshal(raw, &body); err != nil {
		t.Fatalf("body %q is not an Anthropic error: %v", raw, err)
	}
	return body
}

func TestAnthropicContextOverflowNormalize(t *testing.T) {
	status, errType, message := normalizeAnthropicContextOverflow(http.StatusBadGateway, "api_error", anthropicOverflowMessage)
	if status != http.StatusBadRequest || errType != "invalid_request_error" || message != "prompt is too long: "+anthropicPromptTooLongToken+" - "+anthropicOverflowMessage {
		t.Fatalf("overflow = %d %q %q", status, errType, message)
	}

	// Applying it again (writeAnthropicError, then the SSE builder) changes nothing.
	status2, errType2, message2 := normalizeAnthropicContextOverflow(status, errType, message)
	if status2 != status || errType2 != errType || message2 != message {
		t.Fatalf("not idempotent: %d %q %q", status2, errType2, message2)
	}

	for _, msg := range []string{
		"context_length_exceeded",
		"This model's maximum context length is 128000 tokens",
		"Input exceeds the CONTEXT WINDOW of this model",
	} {
		if status, _, message := normalizeAnthropicContextOverflow(http.StatusBadGateway, "api_error", msg); status != http.StatusBadRequest || !strings.HasPrefix(message, "prompt is too long: "+anthropicPromptTooLongToken) || !strings.HasSuffix(message, msg) {
			t.Fatalf("%q was not rewritten: %d %q", msg, status, message)
		}
	}

	for _, msg := range []string{
		"",
		"Upstream request failed",
		"rate limit exceeded",
		"invalid api key",
		"prompt is too long: 210000 tokens > 200000 maximum",
	} {
		if status, errType, message := normalizeAnthropicContextOverflow(http.StatusBadGateway, "api_error", msg); status != http.StatusBadGateway || errType != "api_error" || message != msg {
			t.Fatalf("%q was rewritten: %d %q %q", msg, status, errType, message)
		}
	}

	// A message that already starts with Anthropic's wording (any case, leading space) gets the status and type, not a second prefix.
	already := "  Prompt is too long: context_length_exceeded"
	if status, errType, message := normalizeAnthropicContextOverflow(http.StatusBadGateway, "api_error", already); status != http.StatusBadRequest || errType != "invalid_request_error" || message != already {
		t.Fatalf("already prefixed: %d %q %q", status, errType, message)
	}
}

func TestAnthropicContextOverflowJSONWriter(t *testing.T) {
	// Whatever status the caller picked, an overflow leaves as Anthropic's 400.
	for _, status := range []int{http.StatusBadGateway, http.StatusInternalServerError, http.StatusBadRequest} {
		c, rec := newAnthropicErrorContext()
		writeAnthropicError(c, status, "api_error", anthropicOverflowMessage)
		if rec.Code != http.StatusBadRequest {
			t.Fatalf("status %d became %d", status, rec.Code)
		}
		body := decodeAnthropicError(t, rec.Body.Bytes())
		if body.Type != "error" || body.Error.Type != "invalid_request_error" ||
			!strings.HasPrefix(body.Error.Message, "prompt is too long: "+anthropicPromptTooLongToken) || !strings.HasSuffix(body.Error.Message, anthropicOverflowMessage) {
			t.Fatalf("status %d body = %+v", status, body)
		}
	}

	// The writer that also carries upstream's error code (an upstream 400) rewrites it too, and keeps the code.
	coded, codedRec := newAnthropicErrorContext()
	writeAnthropicErrorWithCode(coded, http.StatusBadRequest, "invalid_request_error", anthropicOverflowMessage, "context_length_exceeded")
	if out := codedRec.Body.String(); codedRec.Code != http.StatusBadRequest || !strings.Contains(out, "prompt is too long: "+anthropicPromptTooLongToken) || !strings.Contains(out, `"code":"context_length_exceeded"`) {
		t.Fatalf("coded overflow = %d %q", codedRec.Code, out)
	}

	// Every other error is written as before.
	c, rec := newAnthropicErrorContext()
	writeAnthropicError(c, http.StatusBadGateway, "api_error", "Upstream request failed")
	body := decodeAnthropicError(t, rec.Body.Bytes())
	if rec.Code != http.StatusBadGateway || body.Error.Type != "api_error" || body.Error.Message != "Upstream request failed" {
		t.Fatalf("unrelated error changed: %d %+v", rec.Code, body)
	}
}

func TestAnthropicContextOverflowSSEWriter(t *testing.T) {
	// The stream is already committed as SSE, so the error leaves as an SSE error event.
	c, rec := newAnthropicErrorContext()
	c.Writer.Header().Set("Content-Type", "text/event-stream")
	c.Writer.WriteHeader(http.StatusOK)
	c.Writer.WriteHeaderNow()
	writeAnthropicError(c, http.StatusBadGateway, "api_error", anthropicOverflowMessage)
	out := rec.Body.String()
	if !strings.HasPrefix(out, "event: error\ndata: ") || !strings.Contains(out, `"invalid_request_error"`) || !strings.Contains(out, "prompt is too long: "+anthropicPromptTooLongToken) {
		t.Fatalf("SSE body = %q", out)
	}

	c, rec = newAnthropicErrorContext()
	c.Writer.Header().Set("Content-Type", "text/event-stream")
	c.Writer.WriteHeader(http.StatusOK)
	c.Writer.WriteHeaderNow()
	writeAnthropicError(c, http.StatusBadGateway, "api_error", "Upstream request failed")
	if out := rec.Body.String(); !strings.Contains(out, `"api_error"`) || strings.Contains(out, "prompt is too long") {
		t.Fatalf("unrelated SSE error changed: %q", out)
	}
}

func TestAnthropicContextOverflowSSEBuilder(t *testing.T) {
	out := buildAnthropicStreamErrorSSE("api_error", anthropicOverflowMessage)
	data := strings.TrimSuffix(strings.TrimPrefix(out, "event: error\ndata: "), "\n\n")
	body := decodeAnthropicError(t, []byte(data))
	if body.Error.Type != "invalid_request_error" || !strings.HasPrefix(body.Error.Message, "prompt is too long: "+anthropicPromptTooLongToken) {
		t.Fatalf("builder body = %+v", body)
	}
	out = buildAnthropicStreamErrorSSE("overloaded_error", "Overloaded")
	if !strings.Contains(out, `"overloaded_error"`) || strings.Contains(out, "prompt is too long") {
		t.Fatalf("unrelated builder output changed: %q", out)
	}
}
