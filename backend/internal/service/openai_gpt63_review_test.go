//go:build unit

package service

import (
	"context"
	"encoding/json"
	"errors"
	"testing"
	"time"

	"github.com/Wei-Shaw/sub2api/internal/pkg/apicompat"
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

	t.Run("disabled is not a mappable source and is still capped", func(t *testing.T) {
		// normalizeReasoningEffortMappingSource drops "disabled", so this rule never
		// matches. If it did, the result would be "low" rather than the ceiling.
		mappings := []ReasoningEffortMapping{{From: "disabled", To: "low"}}
		out, changed, err := ApplyOpenAIReasoningEffortPolicy(persistent("gpt-6.3-astra"), "high", mappings, ReasoningEffortOverLimitDowngrade)
		require.NoError(t, err)
		require.True(t, changed)
		require.JSONEq(t, `{"model":"gpt-6.3-astra","reasoning":{"effort":"high"}}`, string(out))
	})

	t.Run("group configuration cannot map to or from disabled", func(t *testing.T) {
		for _, m := range []ReasoningEffortMapping{{From: "low", To: "disabled"}, {From: "disabled", To: "low"}} {
			_, err := NormalizeReasoningEffortMappings(PlatformOpenAI, []ReasoningEffortMapping{m})
			require.Error(t, err, "%+v", m)
		}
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

// Responses Lite is only forced off for API-key accounts on targeted models.
// OAuth accounts and non-targeted API-key models keep a declared true.
func TestResponsesLiteNotForcedOffOutsideTargets(t *testing.T) {
	withLite := func(account *Account, model string) *Account {
		account.SetUpstreamModelMetadataSnapshot(UpstreamModelMetadataSnapshot{Models: map[string]UpstreamModelMetadata{
			model: {ID: model, CodexToolCapabilities: map[string]json.RawMessage{"use_responses_lite": json.RawMessage("true")}},
		}})
		return account
	}
	for _, model := range []string{"gpt-6.3-astra", "gpt-6.2-sol", "gpt-6.2-astra", "gpt-6.1-terra", "gpt-6.1-sol"} {
		t.Run("oauth/"+model, func(t *testing.T) {
			caps := accountCodexToolCapabilities(withLite(&Account{Platform: PlatformOpenAI, Type: AccountTypeOAuth}, model), model)
			require.Equal(t, "true", string(caps["use_responses_lite"]))
		})
	}
	t.Run("api key/gpt-5.4 not targeted", func(t *testing.T) {
		account := withLite(&Account{Platform: PlatformOpenAI, Type: AccountTypeAPIKey, Credentials: map[string]any{"base_url": "https://api.openai.com/v1"}}, "gpt-5.4")
		caps := accountCodexToolCapabilities(account, "gpt-5.4")
		require.Equal(t, "true", string(caps["use_responses_lite"]))
	})
}

// The Persistent cap applies on every effort field the policy reads, only to
// GPT-6.3, and not to a public alias (known gap: the policy runs before mapping).
func TestGPT63PersistentEffortAcrossFields(t *testing.T) {
	fields := map[string]func(model string) string{
		"reasoning.effort":     func(m string) string { return `{"model":"` + m + `","reasoning":{"effort":"disabled"}}` },
		"reasoning_effort":     func(m string) string { return `{"model":"` + m + `","reasoning_effort":"disabled"}` },
		"output_config.effort": func(m string) string { return `{"model":"` + m + `","output_config":{"effort":"disabled"}}` },
	}
	capped := map[string]string{
		"reasoning.effort":     `{"model":"gpt-6.3-astra","reasoning":{"effort":"high"}}`,
		"reasoning_effort":     `{"model":"gpt-6.3-astra","reasoning_effort":"high"}`,
		"output_config.effort": `{"model":"gpt-6.3-astra","output_config":{"effort":"high"}}`,
	}
	for field, body := range fields {
		t.Run(field+"/gpt-6.3 capped", func(t *testing.T) {
			out, changed, err := ApplyOpenAIReasoningEffortPolicy([]byte(body("gpt-6.3-astra")), "high", nil, ReasoningEffortOverLimitDowngrade)
			require.NoError(t, err)
			require.True(t, changed)
			require.JSONEq(t, capped[field], string(out))
		})
		for _, model := range []string{"gpt-6.2-astra", "public"} {
			t.Run(field+"/"+model+" unchanged under ceiling", func(t *testing.T) {
				in := []byte(body(model))
				out, changed, err := ApplyOpenAIReasoningEffortPolicy(in, "high", nil, ReasoningEffortOverLimitDowngrade)
				require.NoError(t, err)
				require.False(t, changed)
				require.JSONEq(t, string(in), string(out))
			})
		}
	}
}

// Compat model normalization for GPT-6.3: dated snapshots keep the caller's
// spelling, effort and compact suffixes reduce to the base, and an existing
// output_config effort is left alone. GPT-6.2 compact handling is unchanged.
func TestGPT63CompatModelNormalizationEdges(t *testing.T) {
	require.Equal(t, "OpenAI/GPT-6.3-Astra-2026-12-11", NormalizeOpenAICompatRequestedModel("  OpenAI/GPT-6.3-Astra-2026-12-11 "))
	require.Equal(t, "gpt-6.3-astra", NormalizeOpenAICompatRequestedModel("gpt-6.3-astra-openai-compact"))
	require.Equal(t, "gpt-6.3-astra", NormalizeOpenAICompatRequestedModel("gpt-6.3-astra-high"))

	dated := &apicompat.AnthropicRequest{Model: "gpt-6.3-astra-2026-12-11", OutputConfig: &apicompat.AnthropicOutputConfig{Effort: "high"}}
	applyOpenAICompatModelNormalization(dated)
	require.Equal(t, "gpt-6.3-astra-2026-12-11", dated.Model)
	require.Equal(t, "high", dated.OutputConfig.Effort)

	suffixed := &apicompat.AnthropicRequest{Model: "gpt-6.3-astra-xhigh"}
	applyOpenAICompatModelNormalization(suffixed)
	require.Equal(t, "gpt-6.3-astra", suffixed.Model)
	require.NotNil(t, suffixed.OutputConfig)
	require.Equal(t, "xhigh", suffixed.OutputConfig.Effort)

	require.Equal(t, "gpt-6.2-sol", NormalizeOpenAICompatRequestedModel("gpt-6.2-sol-openai-compact"))
	// Same outcome as before this change (the old guard skipped "openai-compact"
	// explicitly): compact spellings and dated-looking 6.2 IDs are left as sent
	// and never gain an output_config effort.
	for _, model := range []string{"gpt-6.2-sol-openai-compact", "gpt-6.2-astra-openai-compact", "gpt-6.1-sol-openai-compact", "gpt-6.1-terra-openai-compact", "gpt-6.2-sol-2026-12-11"} {
		req := &apicompat.AnthropicRequest{Model: model}
		applyOpenAICompatModelNormalization(req)
		require.Equal(t, model, req.Model)
		require.Nil(t, req.OutputConfig, model)
	}
}

// getFallbackPricing pins GPT-6.3 Astra's literal published rates, independent of 6.2.
func TestGPT63FallbackPricingLiterals(t *testing.T) {
	svc := newTestBillingService()
	for _, model := range []string{"gpt-6.3-astra", "gpt-6.3-astra-2026-12-11"} {
		p := svc.getFallbackPricing(model)
		require.NotNil(t, p, model)
		require.InDelta(t, 8e-6, p.InputPricePerToken, 1e-15)
		require.InDelta(t, 16e-6, p.InputPricePerTokenPriority, 1e-15)
		require.InDelta(t, 40e-6, p.OutputPricePerToken, 1e-15)
		require.InDelta(t, 80e-6, p.OutputPricePerTokenPriority, 1e-15)
		require.InDelta(t, 10e-6, p.CacheCreationPricePerToken, 1e-15)
		require.InDelta(t, 0.4e-6, p.CacheReadPricePerToken, 1e-15)
		require.Equal(t, 272_000, p.LongContextInputThreshold)
		require.InDelta(t, 2.0, p.LongContextInputMultiplier, 1e-12)
		require.InDelta(t, 1.5, p.LongContextOutputMultiplier, 1e-12)
		require.Zero(t, p.UltrafastMultiplier)
	}
	require.NotSame(t, svc.fallbackPrices["gpt-6.2-astra"], svc.fallbackPrices["gpt-6.3-astra"])
}

// The Responses -> Chat Completions fallback drops sampling for GPT-6.3 after
// account mapping, for the published ID and a dated snapshot target.
func TestGPT63ResponsesToChatDropsSamplingForMappedTargets(t *testing.T) {
	for _, target := range []string{"gpt-6.3-astra", "gpt-6.3-astra-2026-12-11"} {
		t.Run(target, func(t *testing.T) {
			account := passthroughArgsFallbackAccount()
			account.Credentials["model_mapping"] = map[string]any{"public": target}
			body := []byte(`{"model":"public","input":"hi","temperature":0.3,"top_p":0.8,"reasoning":{"effort":"max"}}`)
			captured := &httpUpstreamRecorder{err: errors.New("capture outbound request")}
			svc := &OpenAIGatewayService{cfg: passthroughArgsTestConfig(), httpUpstream: captured}
			_, err := svc.forwardResponsesViaRawChatCompletions(context.Background(), adaptiveProtocolTestContext("/v1/responses", body), account, body, time.Now())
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
