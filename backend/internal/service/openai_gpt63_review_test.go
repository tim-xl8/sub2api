//go:build unit

package service

import (
	"context"
	"encoding/json"
	"errors"
	"testing"

	"github.com/Wei-Shaw/sub2api/internal/pkg/openai"
	"github.com/stretchr/testify/require"
)

// API-key routes never use the ChatGPT-only Responses Lite wire. For every model
// in apiKeyCodexModelsWithoutResponsesLite, an API-key account (official or relay)
// must advertise use_responses_lite=false, whether upstream metadata omits the
// field or declares true. The bundled descriptors declare true, so leaving the
// field absent would let the client pick Responses Lite.
func TestAPIKeyCodexToolCapabilitiesKeepResponsesLiteOff(t *testing.T) {
	models := []string{"gpt-6.3-astra", "gpt-6.3-astra-2026-12-11", "gpt-6.2-sol", "gpt-6.2-astra", "gpt-6.1-terra", "gpt-6-astra"}
	for _, model := range models {
		t.Run(model+"/official without metadata", func(t *testing.T) {
			account := &Account{Platform: PlatformOpenAI, Type: AccountTypeAPIKey, Credentials: map[string]any{"base_url": "https://api.openai.com/v1"}}
			caps := accountCodexToolCapabilities(account, model)
			require.Equal(t, "false", string(caps["use_responses_lite"]))
		})
		t.Run(model+"/metadata declaring true", func(t *testing.T) {
			for _, baseURL := range []string{"https://api.openai.com/v1", "https://relay.example/v1"} {
				account := &Account{Platform: PlatformOpenAI, Type: AccountTypeAPIKey, Credentials: map[string]any{"base_url": baseURL}}
				account.SetUpstreamModelMetadataSnapshot(UpstreamModelMetadataSnapshot{Models: map[string]UpstreamModelMetadata{
					model: {ID: model, CodexToolCapabilities: map[string]json.RawMessage{"use_responses_lite": json.RawMessage("true")}},
				}})
				caps := accountCodexToolCapabilities(account, model)
				require.Equal(t, "false", string(caps["use_responses_lite"]), baseURL)
			}
		})
		t.Run(model+"/relay without metadata", func(t *testing.T) {
			account := &Account{Platform: PlatformOpenAI, Type: AccountTypeAPIKey, Credentials: map[string]any{"base_url": "https://relay.example/v1"}}
			caps := accountCodexToolCapabilities(account, model)
			require.Equal(t, "false", string(caps["use_responses_lite"]))
		})
	}
}

// adjustAPIKeyCodexModelsManifest turns a declared use_responses_lite=true off for
// targeted models, including GPT-6.3 dated snapshots and public aliases mapped to them.
func TestAdjustAPIKeyCodexModelsManifestTargets(t *testing.T) {
	for _, tc := range []struct {
		slug    string
		mapping map[string]any
		want    bool
	}{
		{slug: "gpt-6.3-astra", want: false},
		{slug: "gpt-6.3-astra-2026-12-11", want: false},
		{slug: "public", mapping: map[string]any{"public": "gpt-6.3-astra"}, want: false},
		{slug: "gpt-6.2-sol", want: false},
		{slug: "gpt-6.2-astra", want: false},
		{slug: "gpt-6.1-terra", want: false},
		{slug: "gpt-6-astra", want: false},
		{slug: "gpt-5.4", want: true},
	} {
		t.Run(tc.slug, func(t *testing.T) {
			credentials := map[string]any{"base_url": "https://api.openai.com/v1"}
			if tc.mapping != nil {
				credentials["model_mapping"] = tc.mapping
			}
			account := &Account{Platform: PlatformOpenAI, Type: AccountTypeAPIKey, Credentials: credentials}
			body := []byte(`{"models":[{"slug":"` + tc.slug + `","use_responses_lite":true}]}`)
			adjusted, err := adjustAPIKeyCodexModelsManifest(body, account)
			require.NoError(t, err)
			models := decodeCodexManifestModels(t, adjusted)
			require.Len(t, models, 1)
			require.Equal(t, tc.want, models[0]["use_responses_lite"])
		})
	}
}

// GPT-6.3 Persistent mode is sent as reasoning effort "disabled". The policy
// runs on the client's request before account model mapping, so it can only
// recognise GPT-6.3 by its published ID, dated snapshots or effort suffixes.
func TestGPT63PersistentEffortPolicyEdges(t *testing.T) {
	persistent := func(model string) []byte {
		return []byte(`{"model":"` + model + `","reasoning":{"effort":"disabled"}}`)
	}

	t.Run("dated snapshot is capped like the published ID", func(t *testing.T) {
		out, changed, err := ApplyOpenAIReasoningEffortPolicy(persistent("gpt-6.3-astra-2026-12-11"), "high", nil, ReasoningEffortOverLimitDowngrade)
		require.NoError(t, err)
		require.True(t, changed)
		require.JSONEq(t, `{"model":"gpt-6.3-astra-2026-12-11","reasoning":{"effort":"high"}}`, string(out))

		_, _, err = ApplyOpenAIReasoningEffortPolicy(persistent("gpt-6.3-astra-2026-12-11"), "high", nil, ReasoningEffortOverLimitDeny)
		require.True(t, IsReasoningEffortPolicyDenied(err))
	})

	t.Run("public alias passes through: the mapped model is not known yet", func(t *testing.T) {
		out, changed, err := ApplyOpenAIReasoningEffortPolicy(persistent("public"), "high", nil, ReasoningEffortOverLimitDowngrade)
		require.NoError(t, err)
		require.False(t, changed)
		require.JSONEq(t, string(persistent("public")), string(out))
	})

	t.Run("mapping from disabled runs first and its target is then capped", func(t *testing.T) {
		mappings := []ReasoningEffortMapping{{From: "disabled", To: "xhigh"}}
		out, changed, err := ApplyOpenAIReasoningEffortPolicy(persistent("gpt-6.3-astra"), "high", mappings, ReasoningEffortOverLimitDowngrade)
		require.NoError(t, err)
		require.True(t, changed)
		require.JSONEq(t, `{"model":"gpt-6.3-astra","reasoning":{"effort":"high"}}`, string(out))
	})

	t.Run("mapping to disabled is treated as Persistent and capped", func(t *testing.T) {
		body := []byte(`{"model":"gpt-6.3-astra","reasoning":{"effort":"low"}}`)
		mappings := []ReasoningEffortMapping{{From: "low", To: "disabled"}}
		out, changed, err := ApplyOpenAIReasoningEffortPolicy(body, "medium", mappings, ReasoningEffortOverLimitDowngrade)
		require.NoError(t, err)
		require.True(t, changed)
		require.JSONEq(t, `{"model":"gpt-6.3-astra","reasoning":{"effort":"medium"}}`, string(out))

		out, changed, err = ApplyOpenAIReasoningEffortPolicy(body, "", mappings, ReasoningEffortOverLimitDowngrade)
		require.NoError(t, err)
		require.True(t, changed)
		require.JSONEq(t, `{"model":"gpt-6.3-astra","reasoning":{"effort":"disabled"}}`, string(out))
	})

	t.Run("WebSocket ingress applies the same cap", func(t *testing.T) {
		payload := []byte(`{"type":"response.create","model":"gpt-6.3-astra","reasoning":{"effort":"disabled"}}`)
		out, err := applyOpenAIWSReasoningEffortPolicy(payload, &OpenAIWSIngressHooks{MaxReasoningEffort: "high"})
		require.NoError(t, err)
		require.JSONEq(t, `{"type":"response.create","model":"gpt-6.3-astra","reasoning":{"effort":"high"}}`, string(out))

		_, err = applyOpenAIWSReasoningEffortPolicy(payload, &OpenAIWSIngressHooks{MaxReasoningEffort: "high", MaxReasoningEffortOverLimit: ReasoningEffortOverLimitDeny})
		require.True(t, IsReasoningEffortPolicyDenied(err))

		unchanged, err := applyOpenAIWSReasoningEffortPolicy(payload, &OpenAIWSIngressHooks{})
		require.NoError(t, err)
		require.JSONEq(t, string(payload), string(unchanged))
	})
}

// The Anthropic Messages -> Chat Completions fallback drops sampling for GPT-6.3
// after account mapping, like the Responses fallback, and keeps the effort.
func TestGPT63MessagesToChatDropsSamplingAfterMapping(t *testing.T) {
	for _, target := range []string{"gpt-6.3-astra", "gpt-6.3-astra-2026-12-11"} {
		t.Run(target, func(t *testing.T) {
			account := passthroughArgsFallbackAccount()
			account.Credentials["model_mapping"] = map[string]any{"public": target}
			body := []byte(`{"model":"public","max_tokens":100,"temperature":0.3,"top_p":0.8,"output_config":{"effort":"max"},"messages":[{"role":"user","content":"hi"}]}`)
			captured := &httpUpstreamRecorder{err: errors.New("capture outbound request")}
			svc := &OpenAIGatewayService{cfg: passthroughArgsTestConfig(), httpUpstream: captured}
			_, err := svc.forwardAnthropicViaRawChatCompletions(context.Background(), adaptiveProtocolTestContext("/v1/messages", body), account, body, "")
			require.Error(t, err)
			var outbound map[string]any
			require.NoError(t, json.Unmarshal(captured.lastBody, &outbound))
			model, _ := outbound["model"].(string)
			require.Equal(t, "gpt-6.3-astra", openai.GPT63ModelID(model), model)
			require.Equal(t, "max", outbound["reasoning_effort"])
			require.NotContains(t, outbound, "temperature")
			require.NotContains(t, outbound, "top_p")
		})
	}
}
