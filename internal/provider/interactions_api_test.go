package provider

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"slices"
	"testing"
)

func TestInteractionsBaseAndAsked(t *testing.T) {
	cases := []struct{ in, wantBase, wantAsked string }{
		{"", "", ""},
		{"https://generativelanguage.googleapis.com", "https://generativelanguage.googleapis.com/v1beta", "https://generativelanguage.googleapis.com/v1beta"},
		{"https://generativelanguage.googleapis.com/v1beta/interactions", "https://generativelanguage.googleapis.com/v1beta", "https://generativelanguage.googleapis.com/v1beta"},
		{"https://generativelanguage.googleapis.com/v1/interactions?alt=sse", "https://generativelanguage.googleapis.com/v1", "https://generativelanguage.googleapis.com/v1"},
		{"https://relay.example.com/api/google/interactions", "https://relay.example.com/api/google", "https://relay.example.com/api/google"},
		{"https://relay.example.com/api/google/INTERACTIONS/", "https://relay.example.com/api/google", "https://relay.example.com/api/google"},
		{"HTTP://127.0.0.1:8080/v1beta/interactions", "http://127.0.0.1:8080/v1beta", "http://127.0.0.1:8080/v1beta"},
		{"relay.example.com/v1beta", "https://relay.example.com/v1beta", "https://relay.example.com/v1beta"},
	}
	for _, tc := range cases {
		if got := InteractionsBase(tc.in); got != tc.wantBase {
			t.Errorf("InteractionsBase(%q) = %q, want %q", tc.in, got, tc.wantBase)
		}
		if got := InteractionsAsked(tc.in); got != tc.wantAsked {
			t.Errorf("InteractionsAsked(%q) = %q, want %q", tc.in, got, tc.wantAsked)
		}
	}
}

func TestSpeakingEarlyStopGeminiAndInteractions(t *testing.T) {
	p := Provider{
		ID:           "both",
		Gemini:       "https://example.invalid/v1beta",
		Interactions: "https://example.invalid/v1beta",
	}
	// Host() stops iteration on the first protocol; must not panic when yield returns false on Gemini.
	if got := p.Host(); got != "example.invalid" {
		t.Fatalf("Host() = %q, want example.invalid", got)
	}
	if got := p.Speaks(); !slices.Equal(got, []Protocol{Gemini, Interactions}) {
		t.Fatalf("Speaks() = %v, want [gemini interactions]", got)
	}
	// Vertex must not expose Interactions even if field was set in JSON.
	vp := Provider{
		ID:           "v",
		Preset:       VertexPreset,
		Vertex:       &Vertex{Project: "p", Location: "us-central1"},
		Interactions: "https://example.invalid/v1beta",
	}
	vp = normalize(vp)
	if vp.Interactions != "" || vp.Base(Interactions) != "" || slices.Contains(vp.Speaks(), Interactions) {
		t.Fatalf("vertex should not expose interactions: %+v speaks=%v", vp, vp.Speaks())
	}
}

func TestGooglePresetAndAIStudioNativeInteractions(t *testing.T) {
	t.Setenv("XDG_CONFIG_HOME", t.TempDir())
	t.Setenv("XDG_CACHE_HOME", t.TempDir())

	// 1. Fresh FromPreset("google") includes Interactions and normalizes cleanly.
	gp, err := FromPreset("google")
	if err != nil {
		t.Fatal(err)
	}
	if gp.Interactions != AIStudioGemini {
		t.Fatalf("FromPreset(google).Interactions = %q, want %q", gp.Interactions, AIStudioGemini)
	}
	gp.Key = "AIza-test"
	if err := Save(gp); err != nil {
		t.Fatal(err)
	}
	got, err := Find("google")
	if err != nil || got.Gemini != AIStudioGemini || !got.GeminiFilled || got.Interactions != AIStudioGemini || !got.InteractionsFilled {
		t.Fatalf("fresh google saved: %+v err=%v", got, err)
	}
	if !got.AIStudioPair() || !got.AIStudioInteractionsPair() {
		t.Fatalf("expected both AIStudioPair and AIStudioInteractionsPair")
	}

	// 2. Old Google Chat-only (already GeminiFilled=true, Interactions="" & InteractionsFilled=false) still fills Interactions once.
	if err := Save(Provider{ID: "google-old", Name: "Google Old", Chat: AIStudioChat, Gemini: AIStudioGemini, GeminiFilled: true, Key: "AIza-test"}); err != nil {
		t.Fatal(err)
	}
	old, err := Find("google-old")
	if err != nil || old.Interactions != AIStudioGemini || !old.InteractionsFilled {
		t.Fatalf("old google with GeminiFilled=true should still fill Interactions: %+v err=%v", old, err)
	}

	// 3. Clearing Interactions keeps it cleared after InteractionsFilled=true.
	old.Interactions = ""
	if err := Save(*old); err != nil {
		t.Fatal(err)
	}
	cleared, err := Find("google-old")
	if err != nil || cleared.Interactions != "" || !cleared.InteractionsFilled {
		t.Fatalf("cleared Interactions should stay empty: %+v err=%v", cleared, err)
	}

	// 4. Custom Interactions URL is preserved untouched and AIStudioInteractionsPair is false.
	if err := Save(Provider{ID: "google-custom", Name: "Google Custom", Chat: AIStudioChat, Interactions: "https://proxy.example.invalid/custom", Key: "AIza-test"}); err != nil {
		t.Fatal(err)
	}
	cust, err := Find("google-custom")
	if err != nil || cust.Interactions != "https://proxy.example.invalid/custom" || cust.InteractionsFilled {
		t.Fatalf("custom Interactions overwritten: %+v err=%v", cust, err)
	}
	if cust.AIStudioInteractionsPair() {
		t.Fatalf("custom Interactions must not satisfy AIStudioInteractionsPair")
	}
	if !cust.AIStudioPair() {
		t.Fatalf("AIStudioPair should stay independent of Interactions")
	}

	// 5. Explicit modelAPI=interactions stays respected alongside Chat/Gemini.
	got.Models = []string{"gemini-4-neon"}
	if err := Save(*got); err != nil {
		t.Fatal(err)
	}
	if err := SetModelAPI("google/gemini-4-neon", "interactions"); err != nil {
		t.Fatalf("SetModelAPI interactions: %v", err)
	}
	got, _ = Find("google")
	if api, ok := got.ModelAPI("gemini-4-neon"); !ok || api != Interactions {
		t.Fatalf("ModelAPI = %q,%v want interactions,true", api, ok)
	}
}

func TestInteractionsProbeAuthAndKeyNarrowing(t *testing.T) {
	var gotPath, gotKey, gotAuth string
	var gotBody map[string]any
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		gotPath = r.URL.Path
		gotKey = r.Header.Get("x-goog-api-key")
		gotAuth = r.Header.Get("Authorization")
		b, _ := io.ReadAll(r.Body)
		_ = json.Unmarshal(b, &gotBody)
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"id":"int_1","object":"interaction","status":"completed","steps":[{"type":"model_output","content":[{"type":"text","text":"ok"}]}]}`))
	}))
	defer srv.Close()

	p := Provider{
		ID:           "inter-only",
		Name:         "Inter Only",
		Key:          "AIza-secret",
		Interactions: srv.URL + "/v1beta",
		Models:       []string{"gemini-4-neon"},
	}
	if why := p.ModelTest(); why != "" {
		t.Fatalf("ModelTest() = %q, want empty", why)
	}
	results := p.TestModels(context.Background(), []string{"gemini-4-neon"})
	if len(results) != 1 {
		t.Fatalf("TestModels len = %d, want 1", len(results))
	}
	res := results[0]
	if !res.OK {
		t.Fatalf("TestModel failed: %+v", res)
	}
	if gotPath != "/v1beta/interactions" {
		t.Fatalf("path = %q, want /v1beta/interactions", gotPath)
	}
	if gotKey != "AIza-secret" || gotAuth != "" {
		t.Fatalf("auth headers: x-goog-api-key=%q Authorization=%q", gotKey, gotAuth)
	}
	if gotBody["store"] != false {
		t.Fatalf("tinyBody store = %v, want false", gotBody["store"])
	}

	// WithKey bidirectional narrowing
	both := Provider{
		ID:           "multi",
		Chat:         "https://example.invalid/v1",
		Gemini:       "https://example.invalid/v1beta",
		Interactions: "https://example.invalid/v1beta",
	}
	onlyInter := both.WithKey(KeyAccount{Key: "k1", Protocol: Interactions})
	if onlyInter.Interactions == "" || onlyInter.Chat != "" || onlyInter.Gemini != "" {
		t.Fatalf("WithKey(Interactions) failed: %+v", onlyInter)
	}
	onlyChat := both.WithKey(KeyAccount{Key: "k2", Protocol: Chat})
	if onlyChat.Chat == "" || onlyChat.Interactions != "" || onlyChat.Gemini != "" {
		t.Fatalf("WithKey(Chat) did not clear Interactions: %+v", onlyChat)
	}

	// EndpointCalled & ParseEndpoint
	if got := EndpointCalled("/v1/responses → /v1beta/interactions"); got != Interactions {
		t.Fatalf("EndpointCalled = %q, want interactions", got)
	}
	if ep, err := ParseEndpoint("interactions"); err != nil || ep != Interactions {
		t.Fatalf("ParseEndpoint(interactions) = %q, %v", ep, err)
	}
}
