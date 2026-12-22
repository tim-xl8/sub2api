package service

import (
	"context"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/Wei-Shaw/sub2api/internal/config"
	"github.com/Wei-Shaw/sub2api/internal/pkg/tlsfingerprint"
	"github.com/gin-gonic/gin"
	"github.com/stretchr/testify/require"
)

// AgentPool patch (deploy/ha/gateway/test-passive-usage.patch): a Claude account test records the reply's usage
// headers as real traffic does, so a test is a fresh reading of a paused setup token's weekly usage.

type accountTestPassiveUsageRepo struct {
	AccountRepository // nil: any other repository call panics, so the test proves only UpdateExtra is used
	extra             []map[string]any
	err               error
}

func (r *accountTestPassiveUsageRepo) UpdateExtra(_ context.Context, _ int64, updates map[string]any) error {
	r.extra = append(r.extra, updates)
	return r.err
}

type accountTestPassiveUsageUpstream struct {
	resp  *http.Response
	calls int
}

func (u *accountTestPassiveUsageUpstream) Do(*http.Request, string, int64, int) (*http.Response, error) {
	return u.resp, nil
}

func (u *accountTestPassiveUsageUpstream) DoWithTLS(*http.Request, string, int64, int, *tlsfingerprint.Profile) (*http.Response, error) {
	u.calls++
	return u.resp, nil
}

var accountTestPassiveUsageHeaders = map[string]string{
	"anthropic-ratelimit-unified-5h-utilization": "0.02",
	"anthropic-ratelimit-unified-7d-utilization": "0.04",
	"anthropic-ratelimit-unified-7d-reset":       "1798000000",
}

func accountTestPassiveUsageRun(t *testing.T, accountType string, status int, withSampler bool) (*accountTestPassiveUsageRepo, string) {
	return accountTestPassiveUsageRunWith(t, accountType, status, withSampler, nil, accountTestPassiveUsageHeaders, nil)
}

func accountTestPassiveUsageRunWith(t *testing.T, accountType string, status int, withSampler bool, calls *int, headers map[string]string, repoErr error) (*accountTestPassiveUsageRepo, string) {
	t.Helper()
	gin.SetMode(gin.TestMode)
	rec := httptest.NewRecorder()
	c, _ := gin.CreateTestContext(rec)
	c.Request = httptest.NewRequest(http.MethodPost, "/api/v1/admin/accounts/7/test", nil)
	body := "data: {\"type\":\"message_stop\"}\n\n"
	if status != http.StatusOK {
		body = `{"type":"error","error":{"type":"rate_limit_error","message":"weekly limit"}}`
	}
	resp := &http.Response{StatusCode: status, Header: make(http.Header), Body: io.NopCloser(strings.NewReader(body))}
	for k, v := range headers {
		resp.Header.Set(k, v)
	}
	repo := &accountTestPassiveUsageRepo{err: repoErr}
	up := &accountTestPassiveUsageUpstream{resp: resp}
	svc := &AccountTestService{httpUpstream: up, cfg: &config.Config{}}
	if withSampler {
		svc.SetPassiveUsageSampler(&RateLimitService{accountRepo: repo})
	}
	account := &Account{ID: 7, Platform: PlatformAnthropic, Type: accountType, Concurrency: 1,
		Credentials: map[string]any{"access_token": "sk-ant-oat-test", "api_key": "sk-ant-api-test"}}
	_ = svc.testClaudeAccountConnection(c, account, "")
	if calls != nil {
		*calls = up.calls
	}
	return repo, rec.Body.String()
}

func TestAccountTestPassiveUsageRecordedForSetupTokenAndOAuth(t *testing.T) {
	for _, typ := range []string{AccountTypeSetupToken, AccountTypeOAuth} {
		repo, out := accountTestPassiveUsageRun(t, typ, http.StatusOK, true)
		require.Contains(t, out, "test_complete", typ)
		require.Len(t, repo.extra, 1, typ)
		require.Equal(t, 0.04, repo.extra[0]["passive_usage_7d_utilization"], typ)
		require.Equal(t, int64(1798000000), repo.extra[0]["passive_usage_7d_reset"], typ)
		require.Equal(t, 0.02, repo.extra[0]["session_window_utilization"], typ)
		require.NotEmpty(t, repo.extra[0]["passive_usage_sampled_at"], typ)
	}
}

func TestAccountTestPassiveUsageRecordedOnA429(t *testing.T) {
	// An exhausted week answers 429 with the same headers: still a reading, and nothing else is written.
	repo, out := accountTestPassiveUsageRun(t, AccountTypeSetupToken, http.StatusTooManyRequests, true)
	require.Contains(t, out, "API returned 429")
	require.Len(t, repo.extra, 1)
	require.Equal(t, 0.04, repo.extra[0]["passive_usage_7d_utilization"])
}

func TestAccountTestPassiveUsageNotRecordedForAPIKeysOrWithoutASampler(t *testing.T) {
	calls := 0
	repo, out := accountTestPassiveUsageRunWith(t, AccountTypeAPIKey, http.StatusOK, true, &calls, accountTestPassiveUsageHeaders, nil)
	require.Equal(t, 1, calls, out) // the API key test reached Anthropic, with the same usage headers
	require.Empty(t, repo.extra, "an API key has no subscription usage")
	repo, out = accountTestPassiveUsageRun(t, AccountTypeSetupToken, http.StatusOK, false)
	require.Contains(t, out, "test_complete")
	require.Empty(t, repo.extra)
}

func TestAccountTestPassiveUsageNothingWrittenWithoutUsageHeaders(t *testing.T) {
	// A reply without the headers (a stripping proxy, say) must not overwrite a good reading.
	repo, out := accountTestPassiveUsageRunWith(t, AccountTypeSetupToken, http.StatusOK, true, nil, nil, nil)
	require.Contains(t, out, "test_complete")
	require.Empty(t, repo.extra)
}

func TestAccountTestPassiveUsageAFailedWriteDoesNotFailTheTest(t *testing.T) {
	repo, out := accountTestPassiveUsageRunWith(t, AccountTypeSetupToken, http.StatusOK, true, nil, accountTestPassiveUsageHeaders, errors.New("db down"))
	require.Len(t, repo.extra, 1, "the write was attempted")
	require.Contains(t, out, "test_complete")
	require.Contains(t, out, `"success":true`)
	_, out = accountTestPassiveUsageRunWith(t, AccountTypeSetupToken, http.StatusTooManyRequests, true, nil, accountTestPassiveUsageHeaders, errors.New("db down"))
	require.Contains(t, out, "API returned 429")
}

func TestAccountTestPassiveUsageWiredIntoTheProvider(t *testing.T) {
	rl := &RateLimitService{}
	svc := ProvideAccountTestService(nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, rl)
	require.Same(t, rl, svc.passiveUsage)
	require.Nil(t, ProvideAccountTestService(nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil).passiveUsage)
}
