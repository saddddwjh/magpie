package gateway

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"

	"github.com/tidwall/gjson"
	"github.com/yetone/magpie/internal/claudeseal"
	"github.com/yetone/magpie/internal/provider"
)

func TestBuildInteractionsOfficialStepContract(t *testing.T) {
	temp := 0.3
	req := &Request{
		System:     "Be concise.",
		Stream:     true,
		Effort:     "xhigh",
		MaxTokens:  2048,
		Temp:       &temp,
		ToolChoice: "name:_x_lookup",
		Format: &Format{
			Type:   "json_schema",
			Schema: json.RawMessage(`{"type":"object","properties":{"ok":{"type":"boolean"}}}`),
		},
		Tools: []Tool{{
			Name:        "_x_lookup",
			Description: "Look up record",
			Schema:      json.RawMessage(`{"type":"object","properties":{"id":{"type":"string"}},"additionalProperties":false}`),
		}},
		Messages: []Message{
			{Role: "user", Parts: []Part{
				{Kind: Text, Text: "check this"},
				{Kind: Image, MediaType: "image/png", Data: "iVBORw=="},
				{Kind: File, MediaType: "audio/mp3", URL: "https://files.example/a.mp3"},
				{Kind: File, MediaType: "application/pdf", URL: "https://files.example/d.pdf"},
			}},
			{Role: "assistant", Parts: []Part{
				{Kind: Text, Text: "calling tool"},
				{Kind: ToolCall, ID: "call_1", Name: "_x_lookup", Args: json.RawMessage(`{"id":"42"}`)},
			}},
			{Role: "user", Parts: []Part{
				{Kind: ToolResult, CallID: "call_1", Text: "found", IsError: true, Images: []Part{{Kind: Image, MediaType: "image/jpeg", Data: "/9j/4A=="}}},
			}},
		},
	}

	body, err := buildInteractions(req, "gemini-4-neon")
	if err != nil {
		t.Fatalf("buildInteractions: %v", err)
	}
	root := gjson.ParseBytes(body)
	if root.Get("store").Bool() || !root.Get("store").Exists() {
		t.Fatalf("expected explicit store:false, got %s", root.Get("store").Raw)
	}
	if root.Get("model").String() != "gemini-4-neon" {
		t.Fatalf("model = %q", root.Get("model").String())
	}
	if root.Get("system_instruction").String() != "Be concise." {
		t.Fatalf("system_instruction = %q", root.Get("system_instruction").String())
	}
	if root.Get("generation_config.thinking_level").String() != "xhigh" {
		t.Fatalf("thinking_level = %q, want xhigh", root.Get("generation_config.thinking_level").String())
	}
	if root.Get("generation_config.thinking_summaries").String() != "auto" {
		t.Fatalf("thinking_summaries = %q, want auto", root.Get("generation_config.thinking_summaries").String())
	}
	if root.Get("generation_config.tool_choice.allowed_tools.tools.0").String() != "_x_lookup" {
		t.Fatalf("tool_choice = %s", root.Get("generation_config.tool_choice").Raw)
	}
	if root.Get("tools.0.name").String() != "_x_lookup" {
		t.Fatalf("tools.0.name = %q", root.Get("tools.0.name").String())
	}
	// Tool.Schema passed verbatim without plainSchema stripping additionalProperties.
	if !root.Get("tools.0.parameters.additionalProperties").Exists() {
		t.Fatalf("expected verbatim Tool.Schema, got %s", root.Get("tools.0.parameters").Raw)
	}
	if root.Get("response_format.type").String() != "text" || root.Get("response_format.mime_type").String() != "application/json" {
		t.Fatalf("response_format = %s", root.Get("response_format").Raw)
	}

	// Flat Step[] check: user_input, model_output, function_call, function_result.
	in := root.Get("input").Array()
	if len(in) != 4 {
		t.Fatalf("len(input) = %d, want 4: %s", len(in), root.Get("input").Raw)
	}
	if in[0].Get("type").String() != "user_input" || in[0].Get("content.1.type").String() != "image" ||
		in[0].Get("content.2.type").String() != "audio" || in[0].Get("content.2.uri").String() != "https://files.example/a.mp3" ||
		in[0].Get("content.3.type").String() != "document" {
		t.Fatalf("unexpected user_input step: %s", in[0].Raw)
	}
	if in[1].Get("type").String() != "model_output" || in[1].Get("content.0.text").String() != "calling tool" {
		t.Fatalf("unexpected model_output step: %s", in[1].Raw)
	}
	if in[2].Get("type").String() != "function_call" || in[2].Get("id").String() != "call_1" || in[2].Get("name").String() != "_x_lookup" {
		t.Fatalf("unexpected function_call step: %s", in[2].Raw)
	}
	if in[3].Get("type").String() != "function_result" || in[3].Get("call_id").String() != "call_1" ||
		in[3].Get("name").String() != "_x_lookup" || !in[3].Get("is_error").Bool() ||
		in[3].Get("result.1.type").String() != "image" {
		t.Fatalf("unexpected function_result step: %s", in[3].Raw)
	}

	// Gemini 3 caps xhigh to high.
	body3, err := buildInteractions(&Request{Effort: "xhigh", Messages: []Message{{Role: "user", Parts: []Part{{Kind: Text, Text: "hi"}}}}}, "gemini-3-pro")
	if err != nil {
		t.Fatal(err)
	}
	if got := gjson.GetBytes(body3, "generation_config.thinking_level").String(); got != "high" {
		t.Fatalf("gemini-3 xhigh = %q, want high", got)
	}

	// Explicit error on missing call id / missing result call_id / non-object tool args.
	if _, err := buildInteractions(&Request{Messages: []Message{{Role: "assistant", Parts: []Part{{Kind: ToolCall, Name: "fn"}}}}}, "gemini-4-neon"); err == nil {
		t.Fatal("expected error for missing tool call id")
	}
	if _, err := buildInteractions(&Request{Messages: []Message{{Role: "assistant", Parts: []Part{{Kind: ToolCall, ID: "c1", Name: "fn", Args: json.RawMessage(`["not-an-object"]`)}}}}}, "gemini-4-neon"); err == nil {
		t.Fatal("expected error for non-object tool args")
	}
	if _, err := buildInteractions(&Request{Messages: []Message{{Role: "user", Parts: []Part{{Kind: ToolResult, Text: "x"}}}}}, "gemini-4-neon"); err == nil {
		t.Fatal("expected error for missing tool result call_id")
	}
}

func TestInteractionsDecoderSSEAndWholeEvents(t *testing.T) {
	// 1. Streaming SSE with arguments_delta, empty-arg tool, _x_ name, thought signature, step.stop usage & completed usage.
	dec, out := newInteractionsDecoder("p1", "gemini-4-neon", nil)
	var evs []Event
	emit := func(ev Event) { evs = append(evs, ev) }

	frames := []string{
		`{"event_type":"interaction.created","interaction":{"id":"int_1","model":"gemini-4-neon","status":"in_progress"}}`,
		`{"event_type":"step.start","index":0,"step":{"type":"thought"}}`,
		`{"event_type":"step.delta","index":0,"delta":{"type":"thought_summary","content":{"type":"text","text":"plan"}}}`,
		`{"event_type":"step.delta","index":0,"delta":{"type":"thought_signature","signature":"sig_123"}}`,
		`{"event_type":"step.stop","index":0,"step_usage":{"total_input_tokens":1,"total_output_tokens":999},"usage":{"total_input_tokens":100,"total_cached_tokens":40,"total_output_tokens":10,"total_thought_tokens":20}}`,
		`{"event_type":"step.start","index":1,"step":{"type":"function_call","id":"fc_1","name":"_x_lookup","arguments":{}}}`,
		`{"event_type":"step.delta","index":1,"delta":{"type":"arguments_delta","arguments":"{\"id\":"}}`,
		`{"event_type":"step.delta","index":1,"delta":{"type":"arguments_delta","arguments":"\"42\"}"}}`,
		`{"event_type":"step.stop","index":1}`,
		`{"event_type":"step.start","index":2,"step":{"type":"function_call","id":"fc_2","name":"ping","arguments":{}}}`,
		`{"event_type":"step.stop","index":2}`,
		`{"event_type":"interaction.completed","interaction":{"id":"int_1","model":"gemini-4-neon","status":"requires_action","usage":{"total_input_tokens":100,"total_cached_tokens":40,"total_output_tokens":15,"total_thought_tokens":25,"total_tokens":140}}}`,
	}
	// Check replyEnds & saidOver on non-terminal vs terminal frames (not misclassified by geminiKin).
	if replyEnds(provider.Interactions, frames[0], upstreamStop([]byte(frames[0]))) {
		t.Fatal("interaction.created must not trigger replyEnds")
	}
	if replyEnds(provider.Interactions, frames[2], upstreamStop([]byte(frames[2]))) {
		t.Fatal("step.delta must not trigger replyEnds")
	}
	if !replyEnds(provider.Interactions, frames[len(frames)-1], upstreamStop([]byte(frames[len(frames)-1]))) {
		t.Fatal("interaction.completed must trigger replyEnds")
	}
	if !saidOver(provider.Interactions, frames[len(frames)-1]) {
		t.Fatal("interaction.completed must trigger saidOver")
	}
	if saidOver(provider.Interactions, "[DONE]") {
		t.Fatal("[DONE] must not substitute for interaction.completed")
	}

	for _, f := range frames {
		if err := dec(f, emit); err != nil {
			t.Fatalf("decode(%s): %v", f, err)
		}
	}
	if !out.ended || out.stop != "tool" || !out.hasUsage {
		t.Fatalf("unexpected outcome: %+v", out)
	}
	// Official usage formula: Input=100-40=60, CacheRead=40, Output=15+25=40, Reasoning=25.
	if out.usage.Input != 60 || out.usage.CacheRead != 40 || out.usage.Output != 40 || out.usage.Reasoning != 25 {
		t.Fatalf("unexpected usage: %+v", out.usage)
	}
	// Verify collector builds exact tool args without placeholder "{}" prepended.
	var col collector
	for _, ev := range evs {
		col.add(ev)
	}
	res := col.finish()
	if len(res.Parts) != 3 {
		t.Fatalf("parts = %+v, want 3 (thinking + 2 tool calls)", res.Parts)
	}
	if res.Parts[0].Kind != Thinking || res.Parts[0].Text != "plan" || res.Parts[0].SealedBy != sealInteractions {
		t.Fatalf("merged thinking part mismatch: %+v", res.Parts[0])
	}
	if res.Parts[1].Kind != ToolCall || res.Parts[1].Name != "_x_lookup" || string(res.Parts[1].Args) != `{"id":"42"}` {
		t.Fatalf("tool 1 mismatch: %+v", res.Parts[1])
	}
	if res.Parts[2].Kind != ToolCall || res.Parts[2].Name != "ping" || string(res.Parts[2].Args) != `{}` {
		t.Fatalf("tool 2 mismatch: %+v", res.Parts[2])
	}

	// 2. Non-streaming whole reply -> interactionsWholeEvents -> decoder must not duplicate text/summary/args.
	whole := []byte(`{
		"id":"int_w1","object":"interaction","model":"gemini-4-neon","status":"completed",
		"steps":[
			{"type":"thought","signature":"sig_w","summary":[{"type":"text","text":"thinking once"}]},
			{"type":"model_output","content":[{"type":"text","text":"hello once"}]},
			{"type":"function_call","id":"fc_w","name":"search","arguments":{"q":"go"}}
		],
		"usage":{"total_input_tokens":50,"total_output_tokens":12,"total_thought_tokens":8,"total_tokens":70}
	}`)
	wevs := interactionsWholeEvents(whole)
	if len(wevs) == 0 {
		t.Fatal("interactionsWholeEvents returned nil")
	}
	dec2, out2 := newInteractionsDecoder("p1", "gemini-4-neon", nil)
	var col2 collector
	for _, we := range wevs {
		b, err := json.Marshal(we.data)
		if err != nil {
			t.Fatal(err)
		}
		if err := dec2(string(b), col2.add); err != nil {
			t.Fatal(err)
		}
	}
	if !out2.ended || !out2.hasUsage {
		t.Fatalf("whole outcome: %+v", out2)
	}
	res2 := col2.finish()
	if len(res2.Parts) != 3 || res2.Parts[0].Text != "thinking once" || res2.Parts[1].Text != "hello once" || string(res2.Parts[2].Args) != `{"q":"go"}` {
		t.Fatalf("whole round-trip duplicated or corrupted parts: %+v", res2.Parts)
	}

	// 3. Error mapping: gateway_timeout -> 504, resource_exhausted -> 429, failed errors[], cancelled.
	if got := interactionsErrorStatus("gateway_timeout", ""); got != http.StatusGatewayTimeout {
		t.Fatalf("gateway_timeout = %d, want 504", got)
	}
	if got := interactionsErrorStatus("resource_exhausted", ""); got != http.StatusTooManyRequests {
		t.Fatalf("resource_exhausted = %d, want 429", got)
	}
	dec3, out3 := newInteractionsDecoder("p1", "gemini-4-neon", nil)
	_ = dec3(`{"event_type":"interaction.completed","interaction":{"id":"int_f","status":"failed","errors":[{"code":"invalid_argument","message":"bad input"}]}}`, func(Event) {})
	if out3.errEvent == nil || out3.errEvent.Status != 400 || !strings.Contains(out3.errEvent.Text, "bad input") {
		t.Fatalf("failed event = %+v", out3.errEvent)
	}
	dec4, out4 := newInteractionsDecoder("p1", "gemini-4-neon", nil)
	_ = dec4(`{"event_type":"interaction.completed","interaction":{"id":"int_c","status":"cancelled"}}`, func(Event) {})
	if out4.errEvent == nil || out4.stop != "" {
		t.Fatalf("cancelled must fail, got out=%+v", out4)
	}
}

func TestInteractionsPassthroughCleaningAndOriginIsolation(t *testing.T) {
	stepJSON := `{"type":"thought","signature":"sig_origin","summary":[{"type":"text","text":"hidden"}]}`
	noteInteractionsOrigin(stepJSON, "provA", "gemini-4-neon")

	// 1. Origin isolation does not mutate original Request (fallback safe).
	orig := &Request{
		Messages: []Message{{
			Role: "assistant",
			Parts: []Part{
				{Kind: Thinking, Text: "hidden", Sealed: json.RawMessage(stepJSON), SealedBy: sealInteractions},
				{Kind: Text, Text: "answer"},
			},
		}},
	}
	sameTarget := ownInteractionsSteps(orig, provider.Interactions, "provA", "gemini-4-neon")
	if !sameTarget.Messages[0].Parts[0].sealedBy(sealInteractions) {
		t.Fatal("same (provider,model) must retain sealInteractions")
	}
	otherModel := ownInteractionsSteps(orig, provider.Interactions, "provA", "gemini-4-carbon")
	if otherModel.Messages[0].Parts[0].SealedBy != "" {
		t.Fatal("different model must drop sealInteractions")
	}
	otherProto := ownInteractionsSteps(orig, provider.Chat, "provA", "gemini-4-neon")
	if otherProto.Messages[0].Parts[0].SealedBy != "" {
		t.Fatal("non-Interactions protocol must drop sealInteractions")
	}
	// Original request untouched for fallback!
	if !orig.Messages[0].Parts[0].sealedBy(sealInteractions) {
		t.Fatal("ownInteractionsSteps mutated original request")
	}

	// 2. Responses passthrough strips InterMark while keeping summary; codex fast-path catches InterMark.
	sealedStr := claudeseal.SealInter([]byte(stepJSON))
	respBody := []byte(fmt.Sprintf(`{"model":"gpt-6","input":[{"type":"reasoning","id":"rs_1","summary":[{"type":"summary_text","text":"hidden"}],"encrypted_content":%q}]}`, sealedStr))
	cleanedResp := withoutClaudeSeals(respBody)
	if strings.Contains(string(cleanedResp), claudeseal.InterMark) {
		t.Fatalf("withoutClaudeSeals leaked InterMark: %s", cleanedResp)
	}
	if gjson.GetBytes(cleanedResp, "input.0.summary.0.text").String() != "hidden" {
		t.Fatalf("withoutClaudeSeals dropped summary: %s", cleanedResp)
	}
	itemRaw := []byte(gjson.GetBytes(respBody, "input.0").Raw)
	if !codexInputItemChanges(itemRaw, false, false) {
		t.Fatal("codexInputItemChanges fast path must recognize InterMark")
	}

	// 3. Anthropic passthrough strips assistant redacted_thinking(InterMark), preserves user tool_result text with InterMark.
	anthBody := []byte(fmt.Sprintf(`{"model":"claude-opus-5-5","messages":[{"role":"assistant","content":[{"type":"redacted_thinking","data":%q},{"type":"text","text":"ok"}]},{"role":"user","content":[{"type":"tool_result","tool_use_id":"t1","content":"literal %s"}]}]}`, sealedStr, claudeseal.InterMark))
	cleanedAnth := withoutInterBlocksAnthropic(anthBody)
	if gjson.GetBytes(cleanedAnth, "messages.0.content.#").Int() != 1 || gjson.GetBytes(cleanedAnth, "messages.0.content.0.type").String() != "text" {
		t.Fatalf("Anthropic passthrough did not strip Inter redacted_thinking: %s", cleanedAnth)
	}
	if !strings.Contains(gjson.GetBytes(cleanedAnth, "messages.1.content.0.content").String(), claudeseal.InterMark) {
		t.Fatalf("Anthropic passthrough corrupted user tool_result text: %s", cleanedAnth)
	}

	// 4. Gemini passthrough deletes synthetic empty thought carrier with InterMark.
	gemBody := []byte(fmt.Sprintf(`{"contents":[{"role":"model","parts":[{"text":"","thought":true,"thoughtSignature":%q},{"text":"hi"}]}]}`, sealedStr))
	cleanedGem := geminiBodySignatures(gemBody, "provA", true)
	if gjson.GetBytes(cleanedGem, "contents.0.parts.#").Int() != 1 || gjson.GetBytes(cleanedGem, "contents.0.parts.0.text").String() != "hi" {
		t.Fatalf("Gemini passthrough did not delete synthetic Inter thought part: %s", cleanedGem)
	}

	// 5. Chat passthrough strips __is from reasoning_details and __rk from tool_calls/tool_call_id.
	turnBytes, _ := json.Marshal(carriedTurn{V: 1, By: sealInteractionsTurn, Steps: []json.RawMessage{json.RawMessage(stepJSON)}})
	det := interSigDetail(string(turnBytes), 0)
	detJSON, _ := json.Marshal([]any{det})
	taggedID := reasonedTurnID("call_abc", string(turnBytes))
	chatBody := []byte(fmt.Sprintf(`{"model":"gpt-6","messages":[{"role":"assistant","content":null,"reasoning_details":%s,"tool_calls":[{"id":%q,"type":"function","function":{"name":"f","arguments":"{}"}}]},{"role":"tool","tool_call_id":%q,"content":"ok %s"}]}`, detJSON, taggedID, taggedID, interSigMark))
	cleanedChat := chatCallSignatures(chatBody, false, "provB", true)
	if gjson.GetBytes(cleanedChat, "messages.0.reasoning_details").Exists() {
		t.Fatalf("Chat passthrough leaked __is reasoning_details: %s", cleanedChat)
	}
	if gjson.GetBytes(cleanedChat, "messages.0.tool_calls.0.id").String() != "call_abc" ||
		gjson.GetBytes(cleanedChat, "messages.1.tool_call_id").String() != "call_abc" {
		t.Fatalf("Chat passthrough did not strip __rk pair: %s", cleanedChat)
	}
	if !strings.Contains(gjson.GetBytes(cleanedChat, "messages.1.content").String(), interSigMark) {
		t.Fatalf("Chat passthrough corrupted tool content: %s", cleanedChat)
	}
}

func TestInteractionsChatOrderPreservationAndEditFallback(t *testing.T) {
	// Verify thought A -> model_output -> thought B -> function_call exact step order restoration,
	// plus fallback to normal Parts when client edits text.
	stepA := json.RawMessage(`{"type":"thought","signature":"sig_A","summary":[{"type":"text","text":"think A"}]}`)
	stepTxt := json.RawMessage(`{"type":"model_output","content":[{"type":"text","text":"middle text"}]}`)
	stepB := json.RawMessage(`{"type":"thought","signature":"sig_B"}`)
	stepCall := json.RawMessage(`{"type":"function_call","id":"call_9","name":"lookup","arguments":{"k":1}}`)
	turnRaw, _ := json.Marshal(carriedTurn{V: 1, By: sealInteractionsTurn, Steps: []json.RawMessage{stepA, stepTxt, stepB, stepCall}})
	noteInteractionsOrigin(string(turnRaw), "p1", "gemini-4-neon")

	det := interSigDetail(string(turnRaw), 0)
	detJSON, _ := json.Marshal([]any{det})
	taggedID := reasonedTurnID("call_9", string(turnRaw))

	// Round-trip through readChat + unreasonCalls (both __is and __rk present: no duplicate).
	chatReq := []byte(fmt.Sprintf(`{"model":"gemini-4-neon","messages":[
		{"role":"user","content":"go"},
		{"role":"assistant","content":"middle text","reasoning_details":%s,"tool_calls":[{"id":%q,"type":"function","function":{"name":"lookup","arguments":"{\"k\":1}"}}]},
		{"role":"tool","tool_call_id":%q,"content":"done"}
	]}`, detJSON, taggedID, taggedID))
	req, err := parseChat(chatReq)
	if err != nil {
		t.Fatal(err)
	}
	afterParse(provider.Chat, chatReq, req)
	// Verify ownInteractionsSteps keeps it for p1/gemini-4-neon and buildInteractions restores exact 4-step order.
	filtered := ownInteractionsSteps(req, provider.Interactions, "p1", "gemini-4-neon")
	built, err := buildInteractions(filtered, "gemini-4-neon")
	if err != nil {
		t.Fatal(err)
	}
	in := gjson.GetBytes(built, "input").Array()
	// Expected: user_input, thought A, model_output, thought B, function_call, function_result (6 steps, no duplicate model_output/function_call!)
	if len(in) != 6 {
		t.Fatalf("len(input) = %d, want 6: %s", len(in), gjson.GetBytes(built, "input").Raw)
	}
	wantTypes := []string{"user_input", "thought", "model_output", "thought", "function_call", "function_result"}
	for i, wt := range wantTypes {
		if got := in[i].Get("type").String(); got != wt {
			t.Fatalf("input[%d].type = %q, want %q (all=%s)", i, got, wt, gjson.GetBytes(built, "input").Raw)
		}
	}
	if in[1].Get("signature").String() != "sig_A" || in[3].Get("signature").String() != "sig_B" {
		t.Fatalf("signatures out of order: %s", gjson.GetBytes(built, "input").Raw)
	}

	// Now verify client-edited text triggers value-comparison mismatch and falls back to normal Parts!
	editedReq := []byte(fmt.Sprintf(`{"model":"gemini-4-neon","messages":[
		{"role":"user","content":"go"},
		{"role":"assistant","content":"EDITED text","reasoning_details":%s,"tool_calls":[{"id":%q,"type":"function","function":{"name":"lookup","arguments":"{\"k\":1}"}}]},
		{"role":"tool","tool_call_id":%q,"content":"done"}
	]}`, detJSON, taggedID, taggedID))
	reqEd, err := parseChat(editedReq)
	if err != nil {
		t.Fatal(err)
	}
	afterParse(provider.Chat, editedReq, reqEd)
	builtEd, err := buildInteractions(ownInteractionsSteps(reqEd, provider.Interactions, "p1", "gemini-4-neon"), "gemini-4-neon")
	if err != nil {
		t.Fatal(err)
	}
	inEd := gjson.GetBytes(builtEd, "input").Array()
	if len(inEd) != 4 || inEd[1].Get("content.0.text").String() != "EDITED text" {
		t.Fatalf("edited message should fall back to normal Parts, got %s", gjson.GetBytes(builtEd, "input").Raw)
	}

	// Legacy untagged []json.RawMessage in reasonedID still restores as sealResponses.
	legacyItem := json.RawMessage(`{"type":"reasoning","id":"rs_leg","encrypted_content":"gAAAA"}`)
	legID := reasonedID("call_leg", []json.RawMessage{legacyItem})
	legReq := &Request{Messages: []Message{{Role: "assistant", Parts: []Part{{Kind: ToolCall, ID: legID, Name: "f"}}}}}
	unreasonCalls(legReq)
	if len(legReq.Messages[0].Parts) != 2 || legReq.Messages[0].Parts[0].SealedBy != sealResponses || legReq.Messages[0].Parts[1].ID != "call_leg" {
		t.Fatalf("legacy reasonedID regression: %+v", legReq.Messages[0].Parts)
	}
}

func TestInteractionsResponsesEncoderResetInterSealed(t *testing.T) {
	rec := httptest.NewRecorder()
	enc := &responsesEncoder{w: newSSEWriter(rec), model: "gemini-4-neon", id: "resp_1", item: -1}
	enc.event(Event{Kind: KStart, ID: "int_1", Model: "gemini-4-neon"})
	// Thought 1: summary + sealed
	enc.event(Event{Kind: KThinkStart})
	enc.event(Event{Kind: KThink, Text: "first"})
	enc.event(Event{Kind: KSealed, Name: sealInteractions, Text: `{"type":"thought","signature":"sig1"}`})
	// Thought 2: summary WITHOUT sealed -> must NOT inherit Thought 1's interSealed!
	enc.event(Event{Kind: KThinkStart})
	enc.event(Event{Kind: KThink, Text: "second"})
	enc.event(Event{Kind: KText, Text: "done"})
	enc.event(Event{Kind: KStop, Stop: "stop"})
	enc.finish()

	if len(enc.output) != 3 {
		t.Fatalf("output items = %d, want 3", len(enc.output))
	}
	item0, _ := enc.output[0].(map[string]any)
	item1, _ := enc.output[1].(map[string]any)
	if enc0, _ := item0["encrypted_content"].(string); !claudeseal.IsInter(enc0) {
		t.Fatalf("item0 missing InterMark encrypted_content: %+v", item0)
	}
	if _, leaked := item1["encrypted_content"]; leaked {
		t.Fatalf("item1 leaked previous interSealed: %+v", item1)
	}
}

func TestInteractionsMultiHopContinuationAllThreeEntryPoints(t *testing.T) {
	t.Setenv("XDG_CONFIG_HOME", t.TempDir())
	t.Setenv("XDG_CACHE_HOME", t.TempDir())

	var mu sync.Mutex
	var seen []map[string]any
	var seenHeaders []http.Header
	hopMode := "ok" // "ok", "fail_hop2", "stall"

	up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		b, _ := io.ReadAll(r.Body)
		var req map[string]any
		_ = json.Unmarshal(b, &req)
		mu.Lock()
		seen = append(seen, req)
		seenHeaders = append(seenHeaders, r.Header.Clone())
		mode := hopMode
		mu.Unlock()

		tok, _ := req["continuation_token"].(string)
		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(200)
		fl, _ := w.(http.Flusher)
		writeEv := func(ev, payload string) {
			_, _ = fmt.Fprintf(w, "event: %s\ndata: %s\n\n", ev, payload)
			if fl != nil {
				fl.Flush()
			}
		}
		switch tok {
		case "":
			// Hop 1: thought-only + requires_continuation (must NOT trigger empty retry!)
			writeEv("interaction.created", `{"event_type":"interaction.created","interaction":{"id":"int_h1","model":"gemini-4-neon","status":"in_progress"}}`)
			writeEv("step.start", `{"event_type":"step.start","index":0,"step":{"type":"thought"}}`)
			writeEv("step.delta", `{"event_type":"step.delta","index":0,"delta":{"type":"thought_summary","content":{"type":"text","text":"hop1 thinking"}}}`)
			writeEv("step.delta", `{"event_type":"step.delta","index":0,"delta":{"type":"thought_signature","signature":"sig_h1"}}`)
			writeEv("step.stop", `{"event_type":"step.stop","index":0}`)
			writeEv("interaction.completed", `{"event_type":"interaction.completed","interaction":{"id":"int_h1","model":"gemini-4-neon","status":"requires_continuation","continuation_token":"tok_1","usage":{"total_input_tokens":100,"total_cached_tokens":20,"total_output_tokens":5,"total_thought_tokens":30}}}`)
		case "tok_1":
			if mode == "stall" {
				writeEv("interaction.created", `{"event_type":"interaction.created","interaction":{"id":"int_h2","model":"gemini-4-neon","status":"in_progress"}}`)
				writeEv("interaction.completed", `{"event_type":"interaction.completed","interaction":{"id":"int_h2","model":"gemini-4-neon","status":"requires_continuation","continuation_token":"tok_1"}}`)
				return
			}
			if mode == "fail_hop2" {
				writeEv("interaction.created", `{"event_type":"interaction.created","interaction":{"id":"int_h2","model":"gemini-4-neon","status":"in_progress"}}`)
				writeEv("step.start", `{"event_type":"step.start","index":0,"step":{"type":"model_output"}}`)
				writeEv("step.delta", `{"event_type":"step.delta","index":0,"delta":{"type":"text","text":"partial"}}`)
				writeEv("step.stop", `{"event_type":"step.stop","index":0,"usage":{"total_input_tokens":130,"total_output_tokens":7,"total_thought_tokens":3}}`)
				writeEv("error", `{"event_type":"error","error":{"code":"gateway_timeout","message":"hop2 timed out"}}`)
				return
			}
			// Hop 2: streams text + calls tool -> completed
			writeEv("interaction.created", `{"event_type":"interaction.created","interaction":{"id":"int_h2","model":"gemini-4-neon","status":"in_progress"}}`)
			writeEv("step.start", `{"event_type":"step.start","index":0,"step":{"type":"model_output"}}`)
			writeEv("step.delta", `{"event_type":"step.delta","index":0,"delta":{"type":"text","text":"hello world"}}`)
			writeEv("step.stop", `{"event_type":"step.stop","index":0}`)
			writeEv("step.start", `{"event_type":"step.start","index":1,"step":{"type":"function_call","id":"call_hop2","name":"echo","arguments":{}}}`)
			writeEv("step.delta", `{"event_type":"step.delta","index":1,"delta":{"type":"arguments_delta","arguments":"{\"v\":1}"}}`)
			writeEv("step.stop", `{"event_type":"step.stop","index":1}`)
			writeEv("interaction.completed", `{"event_type":"interaction.completed","interaction":{"id":"int_h2","model":"gemini-4-neon","status":"requires_action","usage":{"total_input_tokens":140,"total_cached_tokens":40,"total_output_tokens":10,"total_thought_tokens":5}}}`)
		}
	}))
	defer up.Close()

	s := &Server{client: up.Client()}
	p := provider.Provider{
		ID:           "google-inter",
		Name:         "Google Inter",
		Key:          "AIza-test",
		Interactions: up.URL + "/v1beta",
		Models:       []string{"gemini-4-neon"},
		ExtraBody:    provider.ExtraBody{"custom_tag": json.RawMessage(`"kept"`)},
	}

	// 1. Streaming Chat client (tests multi-hop, ExtraBody preservation, single x-goog-api-key,
	//    tool buffering with single whole-turn carriedTurn across hop 1 + hop 2, and Usage.after/Deferred).
	chatReqBody := []byte(`{"model":"gemini-4-neon","stream":true,"messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function","function":{"name":"echo","parameters":{"type":"object"}}}]}`)
	rec := httptest.NewRecorder()
	httpReq := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", bytes.NewReader(chatReqBody))
	httpReq.Header.Set("Content-Type", "application/json")
	var u Usage
	status, failMsg := s.translate(rec, httpReq, p, provider.Chat, provider.Interactions, "gemini-4-neon", chatReqBody, &u)
	if status != 200 || failMsg != "" {
		t.Fatalf("streamTranslated Chat failed: status=%d msg=%q body=%s", status, failMsg, rec.Body.String())
	}
	mu.Lock()
	if len(seen) != 2 {
		t.Fatalf("expected 2 upstream hops, got %d", len(seen))
	}
	if seen[1]["continuation_token"] != "tok_1" || seen[1]["custom_tag"] != "kept" || seen[1]["store"] != false {
		t.Fatalf("hop 2 body did not preserve hop 1 snapshot + token: %+v", seen[1])
	}
	if seenHeaders[0].Get("x-goog-api-key") != "AIza-test" || seenHeaders[1].Get("x-goog-api-key") != "AIza-test" {
		t.Fatalf("missing x-goog-api-key across hops")
	}
	if seenHeaders[0].Get("Authorization") != "" || seenHeaders[1].Get("Authorization") != "" {
		t.Fatalf("unexpected Authorization header on standard Interactions")
	}
	mu.Unlock()
	// Usage check: hop 2 Input=140-40=100, CacheRead=40; Output=(5+30)+(10+5)=50; Reasoning=30+5=35; Deferred=hop1(Input=80, CacheRead=20).
	if u.Input != 100 || u.CacheRead != 40 || u.Output != 50 || u.Reasoning != 35 || u.Deferred == nil || u.Deferred.Input != 80 || u.Deferred.CacheRead != 20 {
		t.Fatalf("unexpected multi-hop usage: %+v deferred=%+v", u, u.Deferred)
	}
	// Chat streamed output must contain __rk on first tool call and __is in reasoning_details covering BOTH hop 1 thought and hop 2 text/tool!
	outStream := rec.Body.String()
	if !strings.Contains(outStream, reasonTail) || !strings.Contains(outStream, interSigMark) {
		t.Fatalf("Chat multi-hop stream missing __rk or __is carriers: %s", outStream)
	}

	// 2. Non-streaming Responses client (Codex): tests translate() multi-hop path.
	mu.Lock()
	seen = nil
	seenHeaders = nil
	mu.Unlock()
	respReqBody := []byte(`{"model":"gemini-4-neon","stream":false,"input":[{"type":"message","role":"user","content":[{"type":"input_text","text":"hi"}]}],"tools":[{"type":"function","name":"echo","parameters":{"type":"object"}}]}`)
	rec2 := httptest.NewRecorder()
	httpReq2 := httptest.NewRequest(http.MethodPost, "/v1/responses", bytes.NewReader(respReqBody))
	var u2 Usage
	status2, failMsg2 := s.translate(rec2, httpReq2, p, provider.Responses, provider.Interactions, "gemini-4-neon", respReqBody, &u2)
	if status2 != 200 || failMsg2 != "" {
		t.Fatalf("non-stream Responses failed: status=%d msg=%q body=%s", status2, failMsg2, rec2.Body.String())
	}
	if !strings.Contains(rec2.Body.String(), claudeseal.InterMark) || !strings.Contains(rec2.Body.String(), "hello world") || !strings.Contains(rec2.Body.String(), "call_hop2") {
		t.Fatalf("non-stream Responses body missing expected multi-hop items: %s", rec2.Body.String())
	}
	if u2.Output != 50 || u2.Deferred == nil || u2.Deferred.Input != 80 {
		t.Fatalf("non-stream multi-hop usage mismatch: %+v deferred=%+v", u2, u2.Deferred)
	}

	// 3. askTranslated (third entry point, internal search/advisor round: chatCarrier=false!).
	mu.Lock()
	seen = nil
	seenHeaders = nil
	mu.Unlock()
	ask := s.askTranslated(p, provider.Interactions, "gemini-4-neon", http.Header{}, http.Header{})
	ch, st, errStr := ask(context.Background(), &Request{
		Messages: []Message{{Role: "user", Parts: []Part{{Kind: Text, Text: "hi"}}}},
		Tools:    []Tool{{Name: "echo", Schema: json.RawMessage(`{"type":"object"}`)}},
	})
	if st != 0 || errStr != "" || ch == nil {
		t.Fatalf("askTranslated failed: st=%d err=%q", st, errStr)
	}
	var askEvents []Event
	for ev := range ch {
		askEvents = append(askEvents, ev)
	}
	startCount, stopCount, usageCount := 0, 0, 0
	for _, ev := range askEvents {
		switch ev.Kind {
		case KStart:
			startCount++
		case KStop:
			stopCount++
		case KUsage:
			usageCount++
		case KToolStart:
			if strings.Contains(ev.ID, reasonTail) {
				t.Fatalf("askTranslated must NOT attach Chat carrier to internal tool id: %q", ev.ID)
			}
		}
	}
	if startCount != 1 || stopCount != 1 || usageCount != 1 {
		t.Fatalf("askTranslated event counts: start=%d stop=%d usage=%d (want 1,1,1)", startCount, stopCount, usageCount)
	}

	// 4. Hop 2 failure preserves hop 1 + hop 2 step.stop partial usage and NEVER retries hop 1!
	mu.Lock()
	hopMode = "fail_hop2"
	seen = nil
	seenHeaders = nil
	mu.Unlock()
	rec3 := httptest.NewRecorder()
	httpReq3 := httptest.NewRequest(http.MethodPost, "/v1/responses", bytes.NewReader(respReqBody))
	var u3 Usage
	status3, failMsg3 := s.translate(rec3, httpReq3, p, provider.Responses, provider.Interactions, "gemini-4-neon", respReqBody, &u3)
	if status3 != http.StatusGatewayTimeout || !strings.Contains(failMsg3, "hop2 timed out") {
		t.Fatalf("hop2 failure expected 504 + message, got status=%d msg=%q", status3, failMsg3)
	}
	mu.Lock()
	if len(seen) != 2 {
		t.Fatalf("hop2 failure must not replay hop 1, got %d requests", len(seen))
	}
	mu.Unlock()
	// Partial hop2 usage (Input=130, Output=7+3=10, Reasoning=3) + hop1 Deferred (Input=80, CacheRead=20, Output=35, Reasoning=30) -> Output=45, Reasoning=33.
	if u3.Output != 45 || u3.Reasoning != 33 || u3.Deferred == nil || u3.Deferred.Input != 80 {
		t.Fatalf("hop2 failure did not preserve partial usage: %+v deferred=%+v", u3, u3.Deferred)
	}

	// 5. Stalled identical continuation_token fails immediately without looping.
	mu.Lock()
	hopMode = "stall"
	seen = nil
	seenHeaders = nil
	mu.Unlock()
	rec4 := httptest.NewRecorder()
	httpReq4 := httptest.NewRequest(http.MethodPost, "/v1/responses", bytes.NewReader(respReqBody))
	var u4 Usage
	status4, failMsg4 := s.translate(rec4, httpReq4, p, provider.Responses, provider.Interactions, "gemini-4-neon", respReqBody, &u4)
	if status4 != 502 || !strings.Contains(failMsg4, "continuation_token") {
		t.Fatalf("stalled token expected 502 error, got status=%d msg=%q", status4, failMsg4)
	}
	mu.Lock()
	if len(seen) != 2 {
		t.Fatalf("stalled token should stop after 2 hops, got %d", len(seen))
	}
	mu.Unlock()
}

func TestInteractionsAnthropicAndGeminiRoundTrip(t *testing.T) {
	rawThought := []byte(`{"type":"thought","signature":"sig-rt-1","summary":[{"type":"text","text":"thinking summary"}]}`)
	noteInteractionsOrigin(string(rawThought), "google", "gemini-4-neon")

	// 1. Anthropic non-stream + stream round-trip: renderAnthropic -> readAnthropic -> ownInteractionsSteps -> buildInteractions.
	reply := Result{
		ID:    "msg_rt_1",
		Model: "gemini-4-neon",
		Parts: []Part{
			{Kind: Thinking, Text: "thinking summary", SealedBy: sealInteractions, Sealed: rawThought},
			{Kind: Text, Text: "final answer"},
		},
		Stop:  "stop",
		Usage: Usage{Input: 10, Output: 5},
	}
	antRendered := renderAnthropic(reply, "gemini-4-neon")
	var antMsg struct {
		Content []json.RawMessage `json:"content"`
	}
	if err := json.Unmarshal(antRendered, &antMsg); err != nil {
		t.Fatalf("unmarshal anthropic reply: %v", err)
	}
	antTurn2, _ := json.Marshal(map[string]any{
		"model":      "gemini-4-neon",
		"max_tokens": 128,
		"messages": []map[string]any{
			{"role": "user", "content": "hi"},
			{"role": "assistant", "content": antMsg.Content},
			{"role": "user", "content": "next"},
		},
	})
	antReq, err := readAnthropic(antTurn2, false, false)
	if err != nil {
		t.Fatalf("readAnthropic turn 2: %v", err)
	}
	sameAnt := ownInteractionsSteps(antReq, provider.Interactions, "google", "gemini-4-neon")
	builtAnt, err := buildInteractions(sameAnt, "gemini-4-neon")
	if err != nil {
		t.Fatalf("buildInteractions from Anthropic: %v", err)
	}
	if !bytes.Contains(builtAnt, []byte(`"signature":"sig-rt-1"`)) {
		t.Fatalf("same-origin Anthropic turn 2 lost Interactions thought: %s", builtAnt)
	}
	// Cross-model drops sealed thought step.
	crossAnt := ownInteractionsSteps(antReq, provider.Interactions, "google", "gemini-3-flash")
	builtCrossAnt, err := buildInteractions(crossAnt, "gemini-3-flash")
	if err != nil {
		t.Fatalf("buildInteractions cross-model Anthropic: %v", err)
	}
	if bytes.Contains(builtCrossAnt, []byte(`"signature":"sig-rt-1"`)) {
		t.Fatalf("cross-model Anthropic turn 2 leaked foreign Interactions thought: %s", builtCrossAnt)
	}

	// 2. Gemini non-stream round-trip: renderGemini -> parseGemini -> ownInteractionsSteps -> buildInteractions.
	gemRendered := renderGemini(reply, "gemini-4-neon")
	var gemResp struct {
		Candidates []struct {
			Content map[string]any `json:"content"`
		} `json:"candidates"`
	}
	if err := json.Unmarshal(gemRendered, &gemResp); err != nil || len(gemResp.Candidates) != 1 {
		t.Fatalf("unmarshal gemini reply: err=%v body=%s", err, gemRendered)
	}
	gemTurn2, _ := json.Marshal(map[string]any{
		"contents": []any{
			map[string]any{"role": "user", "parts": []map[string]any{{"text": "hi"}}},
			gemResp.Candidates[0].Content,
			map[string]any{"role": "user", "parts": []map[string]any{{"text": "next"}}},
		},
	})
	gemReq, err := parseGemini(gemTurn2)
	if err != nil {
		t.Fatalf("parseGemini turn 2: %v", err)
	}
	sameGem := ownInteractionsSteps(gemReq, provider.Interactions, "google", "gemini-4-neon")
	builtGem, err := buildInteractions(sameGem, "gemini-4-neon")
	if err != nil {
		t.Fatalf("buildInteractions from Gemini: %v", err)
	}
	if !bytes.Contains(builtGem, []byte(`"signature":"sig-rt-1"`)) {
		t.Fatalf("same-origin Gemini turn 2 lost Interactions thought: %s", builtGem)
	}
	crossGem := ownInteractionsSteps(gemReq, provider.Interactions, "other", "gemini-4-neon")
	builtCrossGem, err := buildInteractions(crossGem, "gemini-4-neon")
	if err != nil {
		t.Fatalf("buildInteractions cross-provider Gemini: %v", err)
	}
	if bytes.Contains(builtCrossGem, []byte(`"signature":"sig-rt-1"`)) {
		t.Fatalf("cross-provider Gemini turn 2 leaked foreign Interactions thought: %s", builtCrossGem)
	}
}

func TestInteractionsThinkingLevelRefusalRetry(t *testing.T) {
	var levels []string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		var req struct {
			GenerationConfig struct {
				ThinkingLevel string `json:"thinking_level"`
			} `json:"generation_config"`
		}
		_ = json.Unmarshal(body, &req)
		levels = append(levels, req.GenerationConfig.ThinkingLevel)
		if req.GenerationConfig.ThinkingLevel == "minimal" {
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(http.StatusBadRequest)
			_, _ = w.Write([]byte(`{"error":{"code":400,"status":"INVALID_ARGUMENT","message":"Thinking level is unsupported: THINKING_LEVEL_MINIMAL"}}`))
			return
		}
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = fmt.Fprint(w, "data: {\"event_type\":\"interaction.created\",\"interaction\":{\"id\":\"int_lvl\",\"status\":\"in_progress\"}}\n\n")
		_, _ = fmt.Fprint(w, "data: {\"event_type\":\"step.start\",\"index\":0,\"step\":{\"type\":\"model_output\"}}\n\n")
		_, _ = fmt.Fprint(w, "data: {\"event_type\":\"step.delta\",\"index\":0,\"delta\":{\"type\":\"text\",\"text\":\"ok\"}}\n\n")
		_, _ = fmt.Fprint(w, "data: {\"event_type\":\"step.stop\",\"index\":0,\"usage\":{\"total_input_tokens\":10,\"total_output_tokens\":2}}\n\n")
		_, _ = fmt.Fprint(w, "data: {\"event_type\":\"interaction.completed\",\"interaction\":{\"id\":\"int_lvl\",\"status\":\"completed\"}}\n\n")
	}))
	defer srv.Close()

	s := New()
	s.client = srv.Client()
	p := provider.Provider{ID: "google-lvl", Name: "Google", Interactions: srv.URL + "/v1beta", Key: "AIza-lvl"}
	body := []byte(`{"model":"gemini-3-pro","reasoning":{"effort":"none"},"input":[{"role":"user","content":"hi"}],"stream":false}`)
	rec := httptest.NewRecorder()
	req := httptest.NewRequest(http.MethodPost, "/v1/responses", bytes.NewReader(body))
	var u Usage
	status, msg := s.translate(rec, req, p, provider.Responses, provider.Interactions, "gemini-3-pro", body, &u)
	if status != http.StatusOK || msg != "" {
		t.Fatalf("expected thinking level retry to succeed, got status=%d msg=%q levels=%v", status, msg, levels)
	}
	if len(levels) != 2 || levels[0] != "minimal" || levels[1] != "low" {
		t.Fatalf("expected retry minimal -> low, got %v", levels)
	}
}

func TestInteractionsHelpersAndKeyFit(t *testing.T) {
	// 1. replyEnds must NOT treat interaction.created (no candidates) as completed.
	created := `{"event_type":"interaction.created","interaction":{"id":"i1","status":"in_progress"}}`
	if replyEnds(provider.Interactions, created, "") {
		t.Fatal("interaction.created must not be considered reply end")
	}
	completed := `{"event_type":"interaction.completed","interaction":{"id":"i1","status":"completed"}}`
	if !replyEnds(provider.Interactions, completed, "") {
		t.Fatal("interaction.completed must be considered reply end")
	}

	// 2. maxoutput cap/set/namesOutput.
	raw := []byte(`{"model":"gemini-4-neon","generation_config":{"max_output_tokens":90000}}`)
	capped := withMaxOutput(provider.Interactions, raw, 32000)
	if !bytes.Contains(capped, []byte(`"max_output_tokens":32000`)) {
		t.Fatalf("withMaxOutput failed for Interactions: %s", capped)
	}
	if !namesOutput(provider.Interactions, raw) {
		t.Fatal("namesOutput should detect generation_config.max_output_tokens")
	}
	noLim := []byte(`{"model":"gemini-4-neon"}`)
	if namesOutput(provider.Interactions, noLim) {
		t.Fatal("namesOutput should be false when omitted")
	}
	filled, ok := withReplyCap(provider.Interactions, noLim, 16384)
	if !ok || !bytes.Contains(filled, []byte(`"max_output_tokens":16384`)) {
		t.Fatalf("withReplyCap failed for Interactions: ok=%v body=%s", ok, filled)
	}

	// 3. wire_effort geminiBound & geminiWireLevel.
	if !geminiBound(provider.Interactions, "gemini-4-neon") {
		t.Fatal("geminiBound should be true for Interactions")
	}
	lvlBody := []byte(`{"generation_config":{"thinking_level":"xhigh"}}`)
	if lvl, ok := geminiWireLevel(provider.Interactions, lvlBody); !ok || lvl != "xhigh" {
		t.Fatalf("geminiWireLevel = (%q, %v), want (xhigh, true)", lvl, ok)
	}

	// 4. body_cap historyOf & latestUser & walkImages.
	if historyOf(provider.Interactions) != "input" {
		t.Fatalf("historyOf(Interactions) = %q", historyOf(provider.Interactions))
	}
	imgReq := []byte(`{"input":[{"type":"user_input","content":[{"type":"image","mime_type":"image/png","data":"AQID"},{"type":"text","text":"look"}]}]}`)
	if !hasImage(provider.Interactions, imgReq) {
		t.Fatal("hasImage should detect Interactions image content")
	}

	// 5. keyFit: Interactions key excluded from Chat priority (2), accepted for Gemini (0).
	interKey := provider.Provider{KeyProtocol: provider.Interactions, Interactions: provider.AIStudioGemini}
	if got := keyFit(interKey, "gpt-5", provider.Chat); got != 2 {
		t.Fatalf("keyFit(Interactions key, gpt-5) = %d, want 2", got)
	}
	if got := keyFit(interKey, "gemini-3-pro", provider.Gemini); got != 0 {
		t.Fatalf("keyFit(Interactions key, gemini-3-pro) = %d, want 0", got)
	}
}

func TestInteractionsCapturedModelHeadersAndWireName(t *testing.T) {
	t.Setenv("XDG_CONFIG_HOME", t.TempDir())
	t.Setenv("XDG_CACHE_HOME", t.TempDir())
	var mu sync.Mutex
	var seen []http.Header
	up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		mu.Lock()
		seen = append(seen, r.Header.Clone())
		mu.Unlock()
		w.Header().Set("Content-Type", "text/event-stream")
		if gjson.GetBytes(body, "continuation_token").String() == "" {
			_, _ = fmt.Fprint(w, "data: {\"event_type\":\"interaction.completed\",\"interaction\":{\"id\":\"h1\",\"status\":\"requires_continuation\",\"continuation_token\":\"tok_hdr\"}}\n\n")
			return
		}
		_, _ = fmt.Fprint(w, "data: {\"event_type\":\"step.start\",\"index\":0,\"step\":{\"type\":\"model_output\",\"content\":[{\"type\":\"text\",\"text\":\"ok\"}]}}\n\n")
		_, _ = fmt.Fprint(w, "data: {\"event_type\":\"step.stop\",\"index\":0}\n\n")
		_, _ = fmt.Fprint(w, "data: {\"event_type\":\"interaction.completed\",\"interaction\":{\"id\":\"h2\",\"status\":\"completed\"}}\n\n")
	}))
	defer up.Close()

	p := provider.Provider{
		ID:           "hdr-inter",
		Name:         "Hdr Inter",
		Key:          "AIza-hdr",
		Interactions: up.URL + "/v1beta",
		Models:       []string{"google/gemini-4-neon"},
		Headers: map[string]string{
			"X-Route":     "provider-route",
			"X-Wire-Name": "${modelName}",
		},
	}
	if err := provider.Save(p); err != nil {
		t.Fatal(err)
	}
	if _, _, err := provider.SetModelID("hdr-inter/google/gemini-4-neon", "alias-neon"); err != nil {
		t.Fatal(err)
	}
	if found, err := provider.Find("hdr-inter"); err != nil {
		t.Fatal(err)
	} else {
		p = *found
	}
	if err := provider.SetModelHeaders("hdr-inter/alias-neon", map[string]string{
		"X-Route":      "model-route",
		"X-Model-Only": "must-remain",
	}); err != nil {
		t.Fatal(err)
	}

	s := New()
	s.client = up.Client()
	body := []byte(`{"model":"alias-neon","stream":false,"input":"hello"}`)
	req := httptest.NewRequest(http.MethodPost, "/v1/responses", bytes.NewReader(body))
	var u Usage
	status, msg := s.translate(httptest.NewRecorder(), req, p, provider.Responses, provider.Interactions, "alias-neon", body, &u)
	if status != http.StatusOK || msg != "" {
		t.Fatalf("translate: status=%d msg=%q", status, msg)
	}
	mu.Lock()
	defer mu.Unlock()
	if len(seen) != 2 {
		t.Fatalf("expected 2 hops, got %d", len(seen))
	}
	for i, h := range seen {
		if h.Get("X-Route") != "model-route" || h.Get("X-Model-Only") != "must-remain" || h.Get("X-Wire-Name") != "gemini-4-neon" {
			t.Fatalf("hop %d headers mismatch: X-Route=%q X-Model-Only=%q X-Wire-Name=%q", i+1, h.Get("X-Route"), h.Get("X-Model-Only"), h.Get("X-Wire-Name"))
		}
	}
}

func TestInteractionsLoopGuardAbortsWithoutReplay(t *testing.T) {
	t.Setenv("XDG_CONFIG_HOME", t.TempDir())
	t.Setenv("XDG_CACHE_HOME", t.TempDir())
	var mu sync.Mutex
	var tokens []string
	up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		tok := gjson.GetBytes(body, "continuation_token").String()
		mu.Lock()
		tokens = append(tokens, tok)
		mu.Unlock()
		w.Header().Set("Content-Type", "text/event-stream")
		if tok == "" {
			_, _ = fmt.Fprint(w, "data: {\"event_type\":\"interaction.created\",\"interaction\":{\"id\":\"loop-1\"}}\n\n")
			_, _ = fmt.Fprint(w, "data: {\"event_type\":\"step.start\",\"index\":0,\"step\":{\"type\":\"thought\"}}\n\n")
			_, _ = fmt.Fprintf(w, "data: {\"event_type\":\"step.delta\",\"index\":0,\"delta\":{\"type\":\"thought_summary\",\"content\":{\"type\":\"text\",\"text\":%q}}}\n\n", strings.Repeat("mcp ", 6000))
			_, _ = fmt.Fprint(w, "data: {\"event_type\":\"step.stop\",\"index\":0,\"usage\":{\"total_input_tokens\":50,\"total_output_tokens\":2,\"total_thought_tokens\":40}}\n\n")
			_, _ = fmt.Fprint(w, "data: {\"event_type\":\"interaction.completed\",\"interaction\":{\"id\":\"loop-1\",\"status\":\"requires_continuation\",\"continuation_token\":\"next\"}}\n\n")
			return
		}
		_, _ = fmt.Fprint(w, "data: {\"event_type\":\"step.start\",\"index\":0,\"step\":{\"type\":\"function_call\",\"id\":\"c1\",\"name\":\"lookup\",\"arguments\":{}}}\n\n")
		_, _ = fmt.Fprint(w, "data: {\"event_type\":\"step.stop\",\"index\":0}\n\n")
		_, _ = fmt.Fprint(w, "data: {\"event_type\":\"interaction.completed\",\"interaction\":{\"id\":\"loop-2\",\"status\":\"requires_action\"}}\n\n")
	}))
	defer up.Close()

	p := provider.Provider{ID: "loop-inter", Name: "Loop Inter", Key: "AIza-loop", Interactions: up.URL + "/v1beta", Models: []string{"gemini-4-neon"}}
	s := New()
	s.client = up.Client()
	body := []byte(`{"model":"gemini-4-neon","stream":true,"messages":[{"role":"user","content":"hello"}],"tools":[{"type":"function","function":{"name":"lookup","parameters":{"type":"object"}}}]}`)
	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", bytes.NewReader(body))
	hw := newHoldWriter(httptest.NewRecorder(), false)
	hw.loop = &loopGuard{}
	var u Usage
	status, msg := s.translate(hw, req, p, provider.Chat, provider.Interactions, "gemini-4-neon", body, &u)
	mu.Lock()
	defer mu.Unlock()
	if len(tokens) != 1 || tokens[0] != "" {
		t.Fatalf("loop guard must abort on hop 1 without continuing or replaying: tokens=%q status=%d msg=%q", tokens, status, msg)
	}
	if msg == "" {
		t.Fatalf("expected non-empty loop failure message, got status=%d", status)
	}
}

func TestInteractionsInterleavedToolsAndReversedStopOrder(t *testing.T) {
	var turnSteps []json.RawMessage
	dec, out := newInteractionsDecoder("google", "gemini-4-neon", &turnSteps)
	var c collector
	frames := []string{
		`{"event_type":"interaction.created","interaction":{"id":"inter-par","model":"gemini-4-neon"}}`,
		`{"event_type":"step.start","index":0,"step":{"type":"thought"}}`,
		`{"event_type":"step.delta","index":0,"delta":{"type":"thought_signature","signature":"sig-par"}}`,
		`{"event_type":"step.start","index":1,"step":{"type":"function_call","id":"first","name":"lookup","arguments":{}}}`,
		`{"event_type":"step.start","index":2,"step":{"type":"function_call","id":"second","name":"lookup","arguments":{}}}`,
		`{"event_type":"step.delta","index":1,"delta":{"type":"arguments_delta","arguments":"{\"q\":"}}`,
		`{"event_type":"step.delta","index":2,"delta":{"type":"arguments_delta","arguments":"{\"q\":\"two\"}"}}`,
		`{"event_type":"step.delta","index":1,"delta":{"type":"arguments_delta","arguments":"\"one\"}"}}`,
		`{"event_type":"step.stop","index":2}`,
		`{"event_type":"step.stop","index":1}`,
		`{"event_type":"step.stop","index":0}`,
		`{"event_type":"interaction.completed","interaction":{"id":"inter-par","status":"requires_action"}}`,
	}
	for _, f := range frames {
		if err := dec(f, c.add); err != nil {
			t.Fatal(err)
		}
	}
	res := c.finish()
	if res.ID != "inter-par" {
		t.Fatalf("KStart did not preserve Interaction ID: got %q, want inter-par", res.ID)
	}
	if out.stop != "tool" || stopToAnthropic(out.stop) != "tool_use" || stopToChat(out.stop) != "tool_calls" {
		t.Fatalf("stop = %q, want tool", out.stop)
	}
	var calls []Part
	for _, pt := range res.Parts {
		if pt.Kind == ToolCall {
			calls = append(calls, pt)
		}
	}
	if len(calls) != 2 || calls[0].ID != "first" || string(calls[0].Args) != `{"q":"one"}` || calls[1].ID != "second" || string(calls[1].Args) != `{"q":"two"}` {
		t.Fatalf("interleaved tool calls mismatch: %+v", calls)
	}
	if len(turnSteps) != 3 {
		t.Fatalf("expected 3 turnSteps in original start order, got %d: %s", len(turnSteps), turnSteps)
	}
	if gjson.GetBytes(turnSteps[0], "type").String() != "thought" ||
		gjson.GetBytes(turnSteps[1], "id").String() != "first" ||
		gjson.GetBytes(turnSteps[2], "id").String() != "second" {
		t.Fatalf("turnSteps out of start order: %s", turnSteps)
	}
}

func TestInteractionsBudgetExceededAndWholeWithoutSteps(t *testing.T) {
	// 1. budget_exceeded maps to length even with or without a tool call.
	dec1, out1 := newInteractionsDecoder("google", "gemini-4-neon", nil)
	_ = dec1(`{"event_type":"interaction.completed","interaction":{"id":"b1","status":"budget_exceeded"}}`, func(Event) {})
	if out1.stop != "length" {
		t.Fatalf("budget_exceeded stop = %q, want length", out1.stop)
	}
	dec2, out2 := newInteractionsDecoder("google", "gemini-4-neon", nil)
	_ = dec2(`{"event_type":"step.start","index":0,"step":{"type":"function_call","id":"c1","name":"f","arguments":{}}}`, func(Event) {})
	_ = dec2(`{"event_type":"step.stop","index":0}`, func(Event) {})
	_ = dec2(`{"event_type":"interaction.completed","interaction":{"id":"b2","status":"budget_exceeded"}}`, func(Event) {})
	if out2.stop != "length" {
		t.Fatalf("budget_exceeded with tool stop = %q, want length", out2.stop)
	}

	// 2. Official SDK non-streaming Interaction without "object" and without "steps".
	for _, raw := range []string{
		`{"id":"pending","status":"requires_continuation","continuation_token":"next"}`,
		`{"id":"canc","status":"cancelled"}`,
		`{"id":"fail","status":"failed"}`,
		`{"id":"budg","status":"budget_exceeded"}`,
	} {
		evs := interactionsWholeEvents([]byte(raw))
		if len(evs) < 2 || evs[0].name != "interaction.created" || evs[len(evs)-1].name != "interaction.completed" {
			t.Fatalf("interactionsWholeEvents(%s) = %+v, want created+completed", raw, evs)
		}
	}

	// 3. Foreign protocol objects must still be rejected.
	for _, foreign := range []string{
		`{"id":"resp_1","object":"response","status":"completed","output":[]}`,
		`{"id":"resp_2","status":"completed","output":[]}`,
		`{"choices":[{"message":{"role":"assistant","content":"hi"}}]}`,
		`{"candidates":[{"content":{"parts":[{"text":"hi"}]}}]}`,
		`{"type":"message","id":"msg_1","content":[]}`,
		`{"error":{"code":400,"message":"bad"}}`,
	} {
		if evs := interactionsWholeEvents([]byte(foreign)); len(evs) != 0 {
			t.Fatalf("interactionsWholeEvents should reject foreign %s, got %d events", foreign, len(evs))
		}
	}
}

func TestInteractionsRemoteMagpiePassthroughPreservesCarriers(t *testing.T) {
	t.Setenv("XDG_CONFIG_HOME", t.TempDir())
	t.Setenv("XDG_CACHE_HOME", t.TempDir())

	var mu sync.Mutex
	var gotBodies map[string]string = map[string]string{}
	remote := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		raw, _ := io.ReadAll(r.Body)
		mu.Lock()
		gotBodies[r.URL.Path] = string(raw)
		mu.Unlock()
		w.Header().Set("Content-Type", "application/json")
		switch r.URL.Path {
		case "/v1/responses":
			_, _ = fmt.Fprint(w, `{"id":"resp_rm","object":"response","status":"completed","output":[{"type":"message","role":"assistant","content":[{"type":"output_text","text":"ok"}]}]}`)
		case "/v1/messages":
			w.Header().Set("Content-Type", "text/event-stream")
			_, _ = fmt.Fprint(w, "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"m1\",\"type\":\"message\",\"role\":\"assistant\",\"content\":[],\"model\":\"ark/gemini-4-neon\",\"usage\":{\"input_tokens\":1,\"output_tokens\":1}}}\n\n")
			_, _ = fmt.Fprint(w, "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n")
			_, _ = fmt.Fprint(w, "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"ok\"}}\n\n")
			_, _ = fmt.Fprint(w, "event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":0}\n\n")
			_, _ = fmt.Fprint(w, "event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":1}}\n\n")
			_, _ = fmt.Fprint(w, "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n")
		case "/v1/chat/completions":
			_, _ = fmt.Fprint(w, `{"id":"chat_rm","object":"chat.completion","choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}]}`)
		default:
			if strings.HasPrefix(r.URL.Path, "/v1beta/models/") {
				mu.Lock()
				gotBodies["gemini"] = string(raw)
				mu.Unlock()
				_, _ = fmt.Fprint(w, `{"candidates":[{"content":{"role":"model","parts":[{"text":"ok"}]},"finishReason":"STOP"}]}`)
				return
			}
			http.NotFound(w, r)
		}
	}))
	defer remote.Close()

	p := provider.Provider{
		ID:        "shared",
		Name:      "Remote magpie",
		Preset:    provider.RemoteMagpiePreset,
		Key:       "magpie",
		Chat:      remote.URL + "/v1",
		Responses: remote.URL + "/v1",
		Anthropic: remote.URL,
		Gemini:    remote.URL + "/v1beta",
		Models:    []string{"ark/gemini-4-neon"},
	}
	s := New()
	s.client = remote.Client()

	sealed := claudeseal.SealInter([]byte(`{"type":"thought","signature":"sig-rm"}`))

	// 1. Responses passthrough to Remote Magpie keeps magpie-inter1: encrypted_content.
	respBody := []byte(fmt.Sprintf(`{"model":"ark/gemini-4-neon","stream":false,"input":[{"type":"reasoning","id":"rs_1","summary":[],"encrypted_content":%q},{"type":"function_call","call_id":"call_1","name":"f","arguments":"{}"},{"type":"function_call_output","call_id":"call_1","output":"ok"}]}`, sealed))
	var u Usage
	status, msg, done := s.passthrough(httptest.NewRecorder(), httptest.NewRequest(http.MethodPost, "/v1/responses", bytes.NewReader(respBody)), p, provider.Responses, "ark/gemini-4-neon", respBody, &u)
	if !done || status != 200 || msg != "" {
		t.Fatalf("responses remote passthrough failed: done=%v status=%d msg=%q", done, status, msg)
	}
	mu.Lock()
	passResp := gotBodies["/v1/responses"]
	delete(gotBodies, "/v1/responses")
	mu.Unlock()
	if !strings.Contains(passResp, sealed) {
		t.Fatalf("remote magpie Responses passthrough stripped InterMark: %s", passResp)
	}
	// 1b. forwardOnce to Remote Magpie Responses also keeps magpie-inter1: encrypted_content.
	res, err := s.forwardOnce(context.Background(), p, provider.Responses, "/responses", respBody, http.Header{})
	if err != nil {
		t.Fatalf("forwardOnce to remote magpie failed: %v", err)
	}
	res.Body.Close()

	// 2. Anthropic passthrough to Remote Magpie keeps magpie-inter1: redacted_thinking.
	anthBody := []byte(fmt.Sprintf(`{"model":"ark/gemini-4-neon","max_tokens":32,"messages":[{"role":"user","content":"hi"},{"role":"assistant","content":[{"type":"redacted_thinking","data":%q},{"type":"tool_use","id":"t1","name":"f","input":{}}]},{"role":"user","content":[{"type":"tool_result","tool_use_id":"t1","content":"ok"}]}]}`, sealed))
	status, msg, done = s.passthrough(httptest.NewRecorder(), httptest.NewRequest(http.MethodPost, "/v1/messages", bytes.NewReader(anthBody)), p, provider.Anthropic, "ark/gemini-4-neon", anthBody, &u)
	if !done || status != 200 || msg != "" {
		t.Fatalf("anthropic remote passthrough failed: done=%v status=%d msg=%q", done, status, msg)
	}

	// 3. Chat passthrough to Remote Magpie keeps __is call suffix and google-interactions-v1 reasoning_details.
	chatBody := []byte(`{"model":"ark/gemini-4-neon","stream":false,"messages":[{"role":"assistant","content":null,"reasoning_details":[{"type":"reasoning.encrypted","format":"google-interactions-v1","data":"__is16__remoteToken0001","index":0}],"tool_calls":[{"id":"call_1__is16__remoteToken0001","type":"function","function":{"name":"f","arguments":"{}"}}]},{"role":"tool","tool_call_id":"call_1__is16__remoteToken0001","content":"ok"}]}`)
	status, msg, done = s.passthrough(httptest.NewRecorder(), httptest.NewRequest(http.MethodPost, "/v1/chat/completions", bytes.NewReader(chatBody)), p, provider.Chat, "ark/gemini-4-neon", chatBody, &u)
	if !done || status != 200 || msg != "" {
		t.Fatalf("chat remote passthrough failed: done=%v status=%d msg=%q", done, status, msg)
	}

	// 4. Gemini passthrough to Remote Magpie keeps magpie-inter1: synthetic thought parts,
	// while still scrubbing a foreign native signature noted from a different local provider.
	noteSigner("foreign-local-gemini-sig", "local-google")
	gemBody := []byte(fmt.Sprintf(`{"contents":[{"role":"model","parts":[{"thought":true,"thoughtSignature":%q},{"functionCall":{"name":"f","args":{}},"thoughtSignature":"foreign-local-gemini-sig"}]}]}`, sealed))
	status, msg, done = s.passthrough(httptest.NewRecorder(), httptest.NewRequest(http.MethodPost, "/v1beta/models/ark/gemini-4-neon:generateContent", bytes.NewReader(gemBody)), p, provider.Gemini, "ark/gemini-4-neon", gemBody, &u)
	if !done || status != 200 || msg != "" {
		t.Fatalf("gemini remote passthrough failed: done=%v status=%d msg=%q", done, status, msg)
	}

	mu.Lock()
	defer mu.Unlock()
	if !strings.Contains(gotBodies["/v1/responses"], sealed) {
		t.Fatalf("remote magpie Responses forwardOnce stripped InterMark: %s", gotBodies["/v1/responses"])
	}
	if !strings.Contains(gotBodies["/v1/messages"], sealed) {
		t.Fatalf("remote magpie Anthropic stripped InterMark: %s", gotBodies["/v1/messages"])
	}
	if !strings.Contains(gotBodies["/v1/chat/completions"], "call_1__is16__remoteToken0001") || !strings.Contains(gotBodies["/v1/chat/completions"], "google-interactions-v1") {
		t.Fatalf("remote magpie Chat stripped Interactions carrier: %s", gotBodies["/v1/chat/completions"])
	}
	gotGem := gotBodies["gemini"]
	if !strings.Contains(gotGem, sealed) {
		t.Fatalf("remote magpie Gemini stripped InterMark: %s", gotGem)
	}
	if strings.Contains(gotGem, "foreign-local-gemini-sig") || !strings.Contains(gotGem, skipSignature) {
		t.Fatalf("remote magpie Gemini failed to rewrite foreign local native signature: %s", gotGem)
	}
}
