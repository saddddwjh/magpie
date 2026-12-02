package gateway

import (
	"bytes"
	"cmp"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"reflect"
	"slices"
	"strconv"
	"strings"

	"github.com/tidwall/gjson"
	"github.com/yetone/magpie/internal/claudeseal"
	"github.com/yetone/magpie/internal/provider"
)

const (
	sealInteractions     = "interactions"
	sealInteractionsTurn = "interactions_turn"
	interSigFormat       = "google-interactions-v1"
	interSigMark         = "__is"
)

var interSigTail = interSigMark + strconv.Itoa(reasonKeyLen) + "__"

func interactionsOrigin(providerID, model string) string {
	return "interactions:" + providerID + ":" + model
}

func noteInteractionsOrigin(payload, providerID, model string) {
	if payload != "" && providerID != "" && model != "" {
		noteSigner(payload, interactionsOrigin(providerID, model))
	}
}

// ownInteractionsSteps filters sealInteractions and sealInteractionsTurn parts
// for one concrete target (to, providerID, model) without mutating req.
func ownInteractionsSteps(req *Request, to provider.Protocol, providerID, model string) *Request {
	if req == nil {
		return nil
	}
	want := ""
	if to == provider.Interactions && providerID != "" && model != "" {
		want = interactionsOrigin(providerID, model)
	}
	var msgs []Message
	for i, m := range req.Messages {
		var parts []Part
		for j, p := range m.Parts {
			if p.Kind != Thinking || (p.SealedBy != sealInteractions && p.SealedBy != sealInteractionsTurn) {
				if parts != nil {
					parts = append(parts, p)
				}
				continue
			}
			keep := to == provider.Interactions && want != "" && len(p.Sealed) > 0 && signerOf(string(p.Sealed)) == want
			if keep {
				if parts != nil {
					parts = append(parts, p)
				}
				continue
			}
			if parts == nil {
				parts = append(make([]Part, 0, len(m.Parts)), m.Parts[:j]...)
			}
			if p.Text != "" && p.SealedBy == sealInteractions {
				cleaned := p
				cleaned.Sealed, cleaned.SealedBy = nil, ""
				parts = append(parts, cleaned)
			}
		}
		if parts != nil {
			if msgs == nil {
				msgs = slices.Clone(req.Messages)
			}
			msgs[i].Parts = parts
		}
	}
	if msgs == nil {
		return req
	}
	c := *req
	c.Messages = msgs
	return &c
}

// carriedTurn wraps the ordered native Steps of one Interactions assistant
// turn for Chat clients, carried in reasoning_details (__is) and/or the first
// tool_call.id (__rk).
type carriedTurn struct {
	V     int               `json:"v"`
	By    string            `json:"by"`
	Steps []json.RawMessage `json:"steps"`
}

func interSigCarrier(data string) bool {
	return strings.HasPrefix(data, interSigMark)
}

func interSigDetail(rawTurnJSON string, index int) map[string]any {
	if rawTurnJSON == "" {
		return nil
	}
	key := keepSignature(rawTurnJSON)
	if key == "" {
		return nil
	}
	return map[string]any{
		"type":   "reasoning.encrypted",
		"data":   interSigTail + key,
		"format": interSigFormat,
		"index":  index,
	}
}

func decodeCarriedTurn(raw []byte) (carriedTurn, bool) {
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 || trimmed[0] != '{' {
		return carriedTurn{}, false
	}
	var ct carriedTurn
	if json.Unmarshal(trimmed, &ct) != nil || ct.V != 1 || ct.By != sealInteractionsTurn || len(ct.Steps) == 0 {
		return carriedTurn{}, false
	}
	return ct, true
}

func interactionsTurnCarrier(details json.RawMessage) json.RawMessage {
	if len(details) == 0 || !bytes.Contains(details, []byte(interSigMark)) {
		return nil
	}
	var list []struct {
		Type   string `json:"type"`
		Format string `json:"format"`
		Data   string `json:"data"`
	}
	if json.Unmarshal(details, &list) != nil {
		return nil
	}
	var found json.RawMessage
	for _, d := range list {
		if d.Type != "reasoning.encrypted" || d.Format != interSigFormat || !interSigCarrier(d.Data) {
			continue
		}
		key, ok := strings.CutPrefix(d.Data, interSigTail)
		if !ok || len(key) != reasonKeyLen {
			continue
		}
		kept := keptSignature(key)
		if kept == "" {
			continue
		}
		if _, ok := decodeCarriedTurn([]byte(kept)); ok {
			found = json.RawMessage(kept)
		}
	}
	return found
}

func reasonedTurnID(id, rawTurnJSON string) string {
	if rawTurnJSON == "" {
		return id
	}
	key := keepSignature(rawTurnJSON)
	if key == "" {
		return id
	}
	if id == "" {
		id = "call_" + newID()
	}
	return id + reasonTail + key
}

func normalizeJSONValue(raw json.RawMessage) (any, bool) {
	t := bytes.TrimSpace(raw)
	if len(t) == 0 {
		return map[string]any{}, true
	}
	dec := json.NewDecoder(bytes.NewReader(t))
	dec.UseNumber()
	var v any
	if dec.Decode(&v) != nil {
		return nil, false
	}
	return v, true
}

// carriedTurnMatchesMessage verifies by plain value comparison that a Chat
// message's visible text and tool calls still match the captured carriedTurn
// steps (no edit or truncation by the client).
func carriedTurnMatchesMessage(ct carriedTurn, parts []Part) bool {
	type callView struct {
		id   string
		name string
		args any
	}
	var wantText strings.Builder
	var wantCalls []callView
	for _, rawStep := range ct.Steps {
		var st struct {
			Type      string          `json:"type"`
			ID        string          `json:"id"`
			Name      string          `json:"name"`
			Arguments json.RawMessage `json:"arguments"`
			Content   []struct {
				Type string `json:"type"`
				Text string `json:"text"`
			} `json:"content"`
		}
		if json.Unmarshal(rawStep, &st) != nil {
			return false
		}
		switch st.Type {
		case "model_output":
			for _, c := range st.Content {
				if c.Type == "text" {
					wantText.WriteString(c.Text)
				}
			}
		case "function_call":
			av, ok := normalizeJSONValue(st.Arguments)
			if !ok {
				return false
			}
			wantCalls = append(wantCalls, callView{id: st.ID, name: st.Name, args: av})
		}
	}
	var gotText strings.Builder
	var gotCalls []callView
	for _, p := range parts {
		switch p.Kind {
		case Text:
			gotText.WriteString(p.Text)
		case ToolCall:
			av, ok := normalizeJSONValue(p.Args)
			if !ok {
				return false
			}
			gotCalls = append(gotCalls, callView{id: p.ID, name: p.Name, args: av})
		case Image, File:
			return false
		}
	}
	if wantText.String() != gotText.String() || len(wantCalls) != len(gotCalls) {
		return false
	}
	for i := range wantCalls {
		if wantCalls[i].id != gotCalls[i].id || wantCalls[i].name != gotCalls[i].name || !reflect.DeepEqual(wantCalls[i].args, gotCalls[i].args) {
			return false
		}
	}
	return true
}

// withoutInterBlocksAnthropic strips magpie's Interactions opaque
// redacted_thinking blocks from assistant messages on Anthropic passthrough.
func withoutInterBlocksAnthropic(body []byte) []byte {
	if !bodyHas(body, claudeseal.InterMark) {
		return body
	}
	var q map[string]json.RawMessage
	var msgs []map[string]json.RawMessage
	if decodeJSON(body, &q) != nil || decodeJSON(q["messages"], &msgs) != nil {
		return body
	}
	changed := false
	for i := range msgs {
		var role string
		if decodeJSON(msgs[i]["role"], &role) != nil || role != "assistant" {
			continue
		}
		var blocks []json.RawMessage
		if decodeJSON(msgs[i]["content"], &blocks) != nil {
			continue
		}
		out := make([]json.RawMessage, 0, len(blocks))
		edited := false
		for _, rawBlock := range blocks {
			r := gjson.ParseBytes(rawBlock)
			if r.Get("type").String() == "redacted_thinking" && claudeseal.IsInter(r.Get("data").String()) {
				edited = true
				continue
			}
			out = append(out, rawBlock)
		}
		if edited {
			msgs[i]["content"], _ = json.Marshal(out)
			changed = true
		}
	}
	if !changed {
		return body
	}
	q["messages"], _ = json.Marshal(msgs)
	out, err := json.Marshal(q)
	if err != nil {
		return body
	}
	return out
}

// interactionsThinkingLevel maps an IR effort + logical model name onto the
// Google Interactions API thinking_level enum.
func interactionsThinkingLevel(model, effort string) string {
	e := strings.ToLower(strings.TrimSpace(effort))
	switch e {
	case "minimal", "low", "medium", "high":
		return e
	case "xhigh", "max", "ultra":
		gen := geminiGeneration(strings.ToLower(model))
		if gen > 0 && gen < 4 {
			return "high"
		}
		return "xhigh"
	}
	return ""
}

func interactionsMediaBlock(p Part, videoOff bool) map[string]any {
	kind := "document"
	switch {
	case p.Kind == Image:
		kind = "image"
	case isAudio(p):
		kind = "audio"
	case isVideo(p):
		if videoOff {
			return map[string]any{"type": "text", "text": attachmentText(p)}
		}
		kind = "video"
	}
	m := map[string]any{"type": kind}
	if p.MediaType != "" {
		m["mime_type"] = p.MediaType
	}
	if p.Data != "" {
		m["data"] = p.Data
	}
	if p.URL != "" {
		m["uri"] = p.URL
	}
	return m
}

// buildInteractions builds a Google official Gemini Interactions API request
// (POST /interactions) from the gateway IR.
func buildInteractions(r *Request, model string) ([]byte, error) {
	msgs := dropSecondAnswers(r.Messages)
	callNames := map[string]string{}
	for _, m := range msgs {
		for _, p := range m.Parts {
			if p.Kind == ToolCall && p.ID != "" && p.Name != "" {
				callNames[p.ID] = p.Name
			}
		}
	}

	steps := make([]any, 0, len(msgs))
	for _, m := range msgs {
		if m.Role == "assistant" {
			var turnPart *Part
			for i := range m.Parts {
				if m.Parts[i].Kind == Thinking && m.Parts[i].sealedBy(sealInteractionsTurn) {
					turnPart = &m.Parts[i]
					break
				}
			}
			if turnPart != nil {
				if ct, ok := decodeCarriedTurn(turnPart.Sealed); ok && carriedTurnMatchesMessage(ct, m.Parts) {
					for _, s := range ct.Steps {
						steps = append(steps, s)
					}
					continue
				}
			}
		}

		var contentBuf []map[string]any
		flushContent := func() {
			if len(contentBuf) == 0 {
				return
			}
			stepType := "user_input"
			if m.Role == "assistant" {
				stepType = "model_output"
			}
			steps = append(steps, map[string]any{
				"type":    stepType,
				"content": contentBuf,
			})
			contentBuf = nil
		}

		for _, p := range m.Parts {
			switch p.Kind {
			case Text:
				if p.Text != "" {
					contentBuf = append(contentBuf, map[string]any{"type": "text", "text": p.Text})
				}
			case Image, File:
				if p.Data != "" || p.URL != "" {
					contentBuf = append(contentBuf, interactionsMediaBlock(p, r.videoOff))
				}
			case Thinking:
				if p.sealedBy(sealInteractions) && len(p.Sealed) > 0 {
					flushContent()
					steps = append(steps, p.Sealed)
				}
			case ToolCall:
				flushContent()
				if strings.TrimSpace(p.ID) == "" {
					return nil, fmt.Errorf("interactions: tool call %q is missing required id", p.Name)
				}
				trimmedArgs := bytes.TrimSpace(p.Args)
				var args json.RawMessage
				if len(trimmedArgs) == 0 {
					args = json.RawMessage(`{}`)
				} else {
					if trimmedArgs[0] != '{' || !json.Valid(trimmedArgs) {
						return nil, fmt.Errorf("interactions: tool call %q arguments must be a JSON object", p.Name)
					}
					args = trimmedArgs
				}
				steps = append(steps, map[string]any{
					"type":      "function_call",
					"id":        p.ID,
					"name":      p.Name,
					"arguments": args,
				})
			case ToolResult:
				flushContent()
				if p.Standalone != nil {
					continue
				}
				if strings.TrimSpace(p.CallID) == "" {
					return nil, fmt.Errorf("interactions: tool result is missing required call_id")
				}
				name := cmp.Or(p.Name, callNames[p.CallID])
				var res any = p.Text
				if len(p.Images) > 0 || len(p.Audio) > 0 {
					items := make([]map[string]any, 0, 1+len(p.Images)+len(p.Audio))
					if p.Text != "" {
						items = append(items, map[string]any{"type": "text", "text": p.Text})
					}
					for _, im := range p.Images {
						if im.Data != "" || im.URL != "" {
							items = append(items, interactionsMediaBlock(im, r.videoOff))
						}
					}
					for _, au := range p.Audio {
						if au.Data != "" || au.URL != "" {
							items = append(items, interactionsMediaBlock(au, r.videoOff))
						}
					}
					res = items
				}
				step := map[string]any{
					"type":    "function_result",
					"call_id": p.CallID,
					"result":  res,
				}
				if name != "" {
					step["name"] = name
				}
				if p.IsError {
					step["is_error"] = true
				}
				steps = append(steps, step)
			}
		}
		flushContent()
	}

	req := map[string]any{
		"model": model,
		"input": steps,
		"store": false,
	}
	if r.Stream {
		req["stream"] = true
	}
	if r.System != "" {
		req["system_instruction"] = r.System
	}
	if len(r.Tools) > 0 {
		tools := make([]map[string]any, 0, len(r.Tools))
		for _, t := range r.Tools {
			fn := map[string]any{
				"type": "function",
				"name": t.Name,
			}
			if t.Description != "" {
				fn["description"] = t.Description
			}
			if len(bytes.TrimSpace(t.Schema)) > 0 {
				fn["parameters"] = t.Schema
			}
			tools = append(tools, fn)
		}
		req["tools"] = tools
	}

	gen := map[string]any{}
	if r.MaxTokens > 0 {
		gen["max_output_tokens"] = r.MaxTokens
	}
	if r.Temp != nil {
		gen["temperature"] = *r.Temp
	}
	if r.TopP != nil {
		gen["top_p"] = *r.TopP
	}
	if len(r.Stop) > 0 {
		gen["stop_sequences"] = r.Stop
	}
	if len(r.Tools) > 0 && r.ToolChoice != "" {
		switch {
		case r.ToolChoice == "auto":
			gen["tool_choice"] = "auto"
		case r.ToolChoice == "none":
			gen["tool_choice"] = "none"
		case r.ToolChoice == "required":
			gen["tool_choice"] = "any"
		case strings.HasPrefix(r.ToolChoice, "name:"):
			toolName := strings.TrimPrefix(r.ToolChoice, "name:")
			gen["tool_choice"] = map[string]any{
				"allowed_tools": map[string]any{
					"mode":  "any",
					"tools": []string{toolName},
				},
			}
		}
	}
	switch {
	case r.ThinkOff:
		lvl := cmp.Or(r.OffLevel, "minimal")
		if mapped := interactionsThinkingLevel(model, lvl); mapped != "" {
			gen["thinking_level"] = mapped
		}
	case r.Effort != "":
		if r.Effort == "none" {
			lvl := cmp.Or(r.OffLevel, "minimal")
			if mapped := interactionsThinkingLevel(model, lvl); mapped != "" {
				gen["thinking_level"] = mapped
			}
		} else if mapped := interactionsThinkingLevel(model, r.Effort); mapped != "" {
			gen["thinking_level"] = mapped
			gen["thinking_summaries"] = "auto"
		}
	case r.Thinking:
		gen["thinking_summaries"] = "auto"
	}
	if len(gen) > 0 {
		req["generation_config"] = gen
	}

	if r.Format != nil {
		switch r.Format.Type {
		case "json_schema":
			rf := map[string]any{
				"type":      "text",
				"mime_type": "application/json",
			}
			if len(bytes.TrimSpace(r.Format.Schema)) > 0 {
				rf["schema"] = r.Format.Schema
			}
			req["response_format"] = rf
		case "json_object":
			req["response_format"] = map[string]any{
				"type":      "text",
				"mime_type": "application/json",
			}
		}
	}

	return marshalBody(req, "")
}

// interactionsEventType reads the official Interactions SSE "event_type" field.
func interactionsEventType(data string) string {
	var v struct {
		EventType string `json:"event_type"`
	}
	if json.Unmarshal([]byte(data), &v) != nil {
		return ""
	}
	return v.EventType
}

// interactionsErrorStatus maps official Interactions API string error codes
// to HTTP status codes, falling back to namedStatusOf / streamStatus / 502.
func interactionsErrorStatus(code, msg string) int {
	switch strings.ToLower(strings.TrimSpace(code)) {
	case "invalid_argument", "bad_request", "invalid_request":
		return http.StatusBadRequest
	case "unauthenticated", "unauthorized":
		return http.StatusUnauthorized
	case "permission_denied", "forbidden":
		return http.StatusForbidden
	case "not_found":
		return http.StatusNotFound
	case "resource_exhausted", "rate_limit_exceeded", "too_many_requests":
		return http.StatusTooManyRequests
	case "internal", "internal_error", "server_error":
		return http.StatusInternalServerError
	case "unavailable", "overloaded", "service_unavailable":
		return http.StatusServiceUnavailable
	case "deadline_exceeded", "gateway_timeout", "timeout":
		return http.StatusGatewayTimeout
	}
	if rawErr, err := json.Marshal(map[string]string{"code": code, "message": msg}); err == nil {
		if st := namedStatusOf(rawErr); st >= 400 && st < 600 {
			return st
		}
	}
	if st := streamStatus(msg); st >= 400 && st < 600 {
		return st
	}
	return http.StatusBadGateway
}

type interactionsUsagePayload struct {
	TotalInputTokens   int `json:"total_input_tokens"`
	TotalCachedTokens  int `json:"total_cached_tokens"`
	TotalOutputTokens  int `json:"total_output_tokens"`
	TotalThoughtTokens int `json:"total_thought_tokens"`
	TotalTokens        int `json:"total_tokens"`
}

func parseInteractionsUsage(u *interactionsUsagePayload, prompts *promptCount) (Usage, bool) {
	if u == nil {
		return Usage{}, false
	}
	if u.TotalInputTokens == 0 && u.TotalCachedTokens == 0 && u.TotalOutputTokens == 0 && u.TotalThoughtTokens == 0 && u.TotalTokens == 0 {
		return Usage{}, false
	}
	out := Usage{
		Output:    u.TotalOutputTokens + u.TotalThoughtTokens,
		Reasoning: u.TotalThoughtTokens,
		CacheRead: u.TotalCachedTokens,
	}
	out = prompts.fit(out, u.TotalInputTokens)
	return out, true
}

type interactionsOutcome struct {
	status            string
	continuationToken string
	stop              string
	usage             Usage
	hasUsage          bool
	ended             bool
	emittedTool       bool
	errEvent          *Event
}

type interStepState struct {
	kind      string
	hopSlot   int
	stopped   bool
	id        string
	name      string
	startArgs string
	argsBuf   strings.Builder
	hasArgs   bool
	summary   strings.Builder
	signature string
	contents  []map[string]any
	textBuf   strings.Builder
}

type interactionsDecoder struct {
	by           string
	model        string
	steps        map[int]*interStepState
	pendingTools []*interStepState
	hopSteps     []json.RawMessage
	prompts      promptCount
	out          *interactionsOutcome
	turnSteps    *[]json.RawMessage
}

func newInteractionsDecoder(by, model string, turnSteps *[]json.RawMessage) (func(string, func(Event)) error, *interactionsOutcome) {
	out := &interactionsOutcome{}
	d := &interactionsDecoder{
		by:        by,
		model:     model,
		steps:     map[int]*interStepState{},
		out:       out,
		turnSteps: turnSteps,
	}
	return d.decode, out
}

func (d *interactionsDecoder) stepAt(idx int) *interStepState {
	st, ok := d.steps[idx]
	if !ok {
		st = &interStepState{hopSlot: -1}
		d.steps[idx] = st
	}
	return st
}

func (d *interactionsDecoder) setHopStep(slot int, raw json.RawMessage) {
	if d.turnSteps == nil || len(raw) == 0 {
		return
	}
	if slot >= 0 && slot < len(d.hopSteps) {
		d.hopSteps[slot] = raw
		return
	}
	d.hopSteps = append(d.hopSteps, raw)
}

func (d *interactionsDecoder) commitHopSteps() {
	if d.turnSteps == nil || len(d.hopSteps) == 0 {
		return
	}
	for _, raw := range d.hopSteps {
		if len(raw) > 0 {
			*d.turnSteps = append(*d.turnSteps, raw)
		}
	}
	d.hopSteps = nil
}

func (d *interactionsDecoder) flushTools(emit func(Event), force bool) {
	for len(d.pendingTools) > 0 {
		st := d.pendingTools[0]
		if !st.stopped && !force {
			break
		}
		d.pendingTools = d.pendingTools[1:]
		argsText := st.argsBuf.String()
		if !st.hasArgs {
			if st.startArgs != "" {
				argsText = st.startArgs
			} else {
				argsText = "{}"
			}
		}
		emit(Event{Kind: KToolStart, ID: st.id, Name: st.name})
		emit(Event{Kind: KToolArgs, Text: argsText})
		if d.turnSteps != nil && st.id != "" && st.name != "" {
			rawArgs := json.RawMessage(strings.TrimSpace(argsText))
			if len(rawArgs) == 0 || !json.Valid(rawArgs) {
				rawArgs = json.RawMessage(`{}`)
			}
			if stepJSON, err := json.Marshal(map[string]any{
				"type":      "function_call",
				"id":        st.id,
				"name":      st.name,
				"arguments": rawArgs,
			}); err == nil {
				d.setHopStep(st.hopSlot, stepJSON)
			}
		}
	}
}

func (d *interactionsDecoder) flushModelOutputText(st *interStepState) {
	if st.textBuf.Len() > 0 {
		st.contents = append(st.contents, map[string]any{"type": "text", "text": st.textBuf.String()})
		st.textBuf.Reset()
	}
}

func (d *interactionsDecoder) decode(data string, emit func(Event)) error {
	trimmed := strings.TrimSpace(data)
	if trimmed == "" || trimmed == "[DONE]" || trimmed == "done" {
		return nil
	}
	var ev struct {
		EventType   string `json:"event_type"`
		Index       int    `json:"index"`
		Interaction *struct {
			ID                string                    `json:"id"`
			Model             string                    `json:"model"`
			Status            string                    `json:"status"`
			ContinuationToken string                    `json:"continuation_token"`
			ServiceTier       string                    `json:"service_tier"`
			Usage             *interactionsUsagePayload `json:"usage"`
			Errors            []struct {
				Code    string `json:"code"`
				Message string `json:"message"`
			} `json:"errors"`
		} `json:"interaction"`
		Step *struct {
			Type      string          `json:"type"`
			ID        string          `json:"id"`
			Name      string          `json:"name"`
			Arguments json.RawMessage `json:"arguments"`
			Signature string          `json:"signature"`
			Summary   []struct {
				Type string `json:"type"`
				Text string `json:"text"`
			} `json:"summary"`
			Content []struct {
				Type     string `json:"type"`
				Text     string `json:"text"`
				MimeType string `json:"mime_type"`
				Data     string `json:"data"`
				URI      string `json:"uri"`
			} `json:"content"`
			Error *struct {
				Code    string `json:"code"`
				Message string `json:"message"`
			} `json:"error"`
		} `json:"step"`
		Delta *struct {
			Type      string  `json:"type"`
			Text      string  `json:"text"`
			MimeType  string  `json:"mime_type"`
			Data      string  `json:"data"`
			URI       string  `json:"uri"`
			Signature string  `json:"signature"`
			Arguments *string `json:"arguments"`
			Content   *struct {
				Type string `json:"type"`
				Text string `json:"text"`
			} `json:"content"`
		} `json:"delta"`
		Usage *interactionsUsagePayload `json:"usage"`
		Error *struct {
			Code    string `json:"code"`
			Message string `json:"message"`
		} `json:"error"`
	}
	if json.Unmarshal([]byte(trimmed), &ev) != nil {
		return nil
	}

	switch ev.EventType {
	case "interaction.created":
		id, m := "", ""
		if ev.Interaction != nil {
			id, m = ev.Interaction.ID, ev.Interaction.Model
		}
		emit(Event{Kind: KStart, MsgID: id, Model: m})

	case "step.start":
		if ev.Step == nil {
			return nil
		}
		st := d.stepAt(ev.Index)
		st.kind = ev.Step.Type
		if st.hopSlot < 0 && d.turnSteps != nil {
			st.hopSlot = len(d.hopSteps)
			d.hopSteps = append(d.hopSteps, nil)
		}
		switch ev.Step.Type {
		case "thought":
			emit(Event{Kind: KThinkStart})
			if ev.Step.Signature != "" {
				st.signature = ev.Step.Signature
			}
			for _, item := range ev.Step.Summary {
				if item.Text != "" {
					st.summary.WriteString(item.Text)
					emit(Event{Kind: KThink, Text: item.Text})
				}
			}
		case "model_output":
			if ev.Step.Error != nil {
				msg := cmp.Or(ev.Step.Error.Message, ev.Step.Error.Code, "model output error")
				errEv := Event{Kind: KError, Text: msg, Code: ev.Step.Error.Code, Status: interactionsErrorStatus(ev.Step.Error.Code, msg)}
				d.out.errEvent = &errEv
				emit(errEv)
				return nil
			}
			for _, c := range ev.Step.Content {
				switch c.Type {
				case "text":
					if c.Text != "" {
						st.textBuf.WriteString(c.Text)
						emit(Event{Kind: KText, Text: c.Text})
					}
				case "image":
					if c.Data != "" {
						d.flushModelOutputText(st)
						st.contents = append(st.contents, map[string]any{"type": "image", "mime_type": c.MimeType, "data": c.Data})
						emit(Event{Kind: KImage, Name: c.MimeType, Text: c.Data})
					}
				}
			}
		case "function_call":
			if strings.TrimSpace(ev.Step.ID) == "" || strings.TrimSpace(ev.Step.Name) == "" {
				msg := "interactions: function_call step missing required id or name"
				errEv := Event{Kind: KError, Text: msg, Status: http.StatusBadGateway}
				d.out.errEvent = &errEv
				emit(errEv)
				return nil
			}
			st.id = ev.Step.ID
			st.name = ev.Step.Name
			rawArgs := bytes.TrimSpace(ev.Step.Arguments)
			if len(rawArgs) > 0 && string(rawArgs) != "{}" && string(rawArgs) != "null" {
				st.startArgs = string(rawArgs)
			}
			d.out.emittedTool = true
			d.pendingTools = append(d.pendingTools, st)
		}

	case "step.delta":
		if ev.Delta == nil {
			return nil
		}
		st := d.stepAt(ev.Index)
		switch ev.Delta.Type {
		case "text":
			if ev.Delta.Text != "" {
				st.textBuf.WriteString(ev.Delta.Text)
				emit(Event{Kind: KText, Text: ev.Delta.Text})
			}
		case "image":
			if ev.Delta.Data != "" {
				d.flushModelOutputText(st)
				st.contents = append(st.contents, map[string]any{"type": "image", "mime_type": ev.Delta.MimeType, "data": ev.Delta.Data})
				emit(Event{Kind: KImage, Name: ev.Delta.MimeType, Text: ev.Delta.Data})
			}
		case "thought_summary":
			text := ev.Delta.Text
			if ev.Delta.Content != nil && ev.Delta.Content.Text != "" {
				text = ev.Delta.Content.Text
			}
			if text != "" {
				st.summary.WriteString(text)
				emit(Event{Kind: KThink, Text: text})
			}
		case "thought_signature":
			if ev.Delta.Signature != "" {
				st.signature += ev.Delta.Signature
			}
		case "arguments_delta":
			if ev.Delta.Arguments != nil && *ev.Delta.Arguments != "" {
				st.hasArgs = true
				st.argsBuf.WriteString(*ev.Delta.Arguments)
			}
		}

	case "step.stop":
		if st, ok := d.steps[ev.Index]; ok {
			switch st.kind {
			case "function_call":
				st.stopped = true
				d.flushTools(emit, false)
			case "thought":
				if st.signature != "" {
					m := map[string]any{
						"type":      "thought",
						"signature": st.signature,
					}
					if st.summary.Len() > 0 {
						m["summary"] = []map[string]any{{"type": "text", "text": st.summary.String()}}
					}
					if stepJSON, err := json.Marshal(m); err == nil {
						noteInteractionsOrigin(string(stepJSON), d.by, d.model)
						emit(Event{Kind: KSealed, Name: sealInteractions, Text: string(stepJSON)})
						d.setHopStep(st.hopSlot, stepJSON)
					}
				}
			case "model_output":
				d.flushModelOutputText(st)
				if d.turnSteps != nil && len(st.contents) > 0 {
					if stepJSON, err := json.Marshal(map[string]any{
						"type":    "model_output",
						"content": st.contents,
					}); err == nil {
						d.setHopStep(st.hopSlot, stepJSON)
					}
				}
			}
			delete(d.steps, ev.Index)
		}
		// Only top-level cumulative "usage" updates hop usage (never "step_usage").
		if u, ok := parseInteractionsUsage(ev.Usage, &d.prompts); ok {
			d.out.usage = u
			d.out.hasUsage = true
		}

	case "interaction.completed":
		d.out.ended = true
		if ev.Interaction == nil {
			return nil
		}
		d.out.status = ev.Interaction.Status
		d.out.continuationToken = ev.Interaction.ContinuationToken
		if u, ok := parseInteractionsUsage(ev.Interaction.Usage, &d.prompts); ok {
			if ev.Interaction.ServiceTier != "" {
				u.Tier = ev.Interaction.ServiceTier
			}
			d.out.usage = u
			d.out.hasUsage = true
		}
		switch ev.Interaction.Status {
		case "failed":
			code, msg := "", ""
			var parts []string
			for _, e := range ev.Interaction.Errors {
				if code == "" && e.Code != "" {
					code = e.Code
				}
				if e.Message != "" {
					parts = append(parts, e.Message)
				} else if e.Code != "" {
					parts = append(parts, e.Code)
				}
			}
			msg = cmp.Or(strings.Join(parts, "; "), "interaction failed")
			errEv := Event{Kind: KError, Text: msg, Code: code, Status: interactionsErrorStatus(code, msg)}
			d.out.errEvent = &errEv
			emit(errEv)
		case "cancelled":
			errEv := Event{Kind: KError, Text: "interaction cancelled", Code: "cancelled", Status: http.StatusBadGateway}
			d.out.errEvent = &errEv
			emit(errEv)
		case "requires_continuation":
			// Continuation hop: flush completed/pending tools and commit step order,
			// do not emit KStop yet.
			d.flushTools(emit, true)
			d.commitHopSteps()
		case "requires_action":
			d.flushTools(emit, true)
			d.commitHopSteps()
			d.out.stop = "tool"
		case "incomplete", "budget_exceeded":
			d.flushTools(emit, true)
			d.commitHopSteps()
			d.out.stop = "length"
		default:
			d.flushTools(emit, true)
			d.commitHopSteps()
			if d.out.emittedTool {
				d.out.stop = "tool"
			} else {
				d.out.stop = "stop"
			}
		}

	case "error":
		d.out.ended = true
		code, msg := "", "upstream error"
		if ev.Error != nil {
			code = ev.Error.Code
			msg = cmp.Or(ev.Error.Message, ev.Error.Code, msg)
		}
		errEv := Event{Kind: KError, Text: msg, Code: code, Status: interactionsErrorStatus(code, msg), Said: json.RawMessage(trimmed)}
		d.out.errEvent = &errEv
		emit(errEv)
	}
	return nil
}

func isInteractionsStatus(status string) bool {
	switch status {
	case "in_progress", "requires_action", "completed", "failed", "cancelled", "incomplete", "budget_exceeded", "queued", "requires_continuation":
		return true
	}
	return false
}

// interactionsWholeEvents converts a non-streaming Interaction JSON reply into
// standard Interactions SSE events so streaming and non-streaming share one
// decoder. Start copies clear content/summary/signature/arguments placeholders
// so each piece is emitted exactly once via step.delta.
func interactionsWholeEvents(b []byte) []wholeEvent {
	var m obj
	if json.Unmarshal(b, &m) != nil {
		return nil
	}
	objectType := str(m, "object")
	status := str(m, "status")
	if len(m["choices"]) > 0 || len(m["candidates"]) > 0 || len(m["output"]) > 0 || str(m, "type") == "message" || objectType == "response" {
		return nil
	}
	if objectType != "interaction" && !(isInteractionsStatus(status) && (str(m, "id") != "" || len(m["steps"]) > 0 || len(m["errors"]) > 0 || str(m, "continuation_token") != "")) {
		return nil
	}

	meta := obj{}
	for _, k := range []string{"id", "model", "object", "role", "created", "service_tier"} {
		if v, ok := m[k]; ok {
			meta[k] = v
		}
	}
	meta["status"] = raw("in_progress")

	events := []wholeEvent{
		{name: "interaction.created", data: obj{"event_type": raw("interaction.created"), "interaction": raw(meta)}},
	}

	var rawSteps []json.RawMessage
	_ = json.Unmarshal(m["steps"], &rawSteps)
	for idx, rs := range rawSteps {
		var st obj
		if json.Unmarshal(rs, &st) != nil {
			continue
		}
		stepType := str(st, "type")
		switch stepType {
		case "thought":
			events = append(events, wholeEvent{
				name: "step.start",
				data: obj{"event_type": raw("step.start"), "index": raw(idx), "step": raw(obj{"type": raw("thought")})},
			})
			var summary []struct {
				Type string `json:"type"`
				Text string `json:"text"`
			}
			_ = json.Unmarshal(st["summary"], &summary)
			for _, item := range summary {
				if item.Text != "" {
					events = append(events, wholeEvent{
						name: "step.delta",
						data: obj{
							"event_type": raw("step.delta"),
							"index":      raw(idx),
							"delta":      raw(map[string]any{"type": "thought_summary", "content": map[string]any{"type": "text", "text": item.Text}}),
						},
					})
				}
			}
			if sig := str(st, "signature"); sig != "" {
				events = append(events, wholeEvent{
					name: "step.delta",
					data: obj{
						"event_type": raw("step.delta"),
						"index":      raw(idx),
						"delta":      raw(map[string]any{"type": "thought_signature", "signature": sig}),
					},
				})
			}
			events = append(events, wholeEvent{
				name: "step.stop",
				data: obj{"event_type": raw("step.stop"), "index": raw(idx)},
			})

		case "model_output":
			startStep := obj{"type": raw("model_output")}
			if errRaw, ok := st["error"]; ok && len(bytes.TrimSpace(errRaw)) > 0 && string(bytes.TrimSpace(errRaw)) != "null" {
				startStep["error"] = errRaw
			}
			events = append(events, wholeEvent{
				name: "step.start",
				data: obj{"event_type": raw("step.start"), "index": raw(idx), "step": raw(startStep)},
			})
			var contents []struct {
				Type     string `json:"type"`
				Text     string `json:"text"`
				MimeType string `json:"mime_type"`
				Data     string `json:"data"`
			}
			_ = json.Unmarshal(st["content"], &contents)
			for _, c := range contents {
				switch c.Type {
				case "text":
					if c.Text != "" {
						events = append(events, wholeEvent{
							name: "step.delta",
							data: obj{
								"event_type": raw("step.delta"),
								"index":      raw(idx),
								"delta":      raw(map[string]any{"type": "text", "text": c.Text}),
							},
						})
					}
				case "image":
					if c.Data != "" {
						events = append(events, wholeEvent{
							name: "step.delta",
							data: obj{
								"event_type": raw("step.delta"),
								"index":      raw(idx),
								"delta":      raw(map[string]any{"type": "image", "mime_type": c.MimeType, "data": c.Data}),
							},
						})
					}
				}
			}
			events = append(events, wholeEvent{
				name: "step.stop",
				data: obj{"event_type": raw("step.stop"), "index": raw(idx)},
			})

		case "function_call":
			startStep := obj{"type": raw("function_call"), "arguments": json.RawMessage(`{}`)}
			if v, ok := st["id"]; ok {
				startStep["id"] = v
			}
			if v, ok := st["name"]; ok {
				startStep["name"] = v
			}
			events = append(events, wholeEvent{
				name: "step.start",
				data: obj{"event_type": raw("step.start"), "index": raw(idx), "step": raw(startStep)},
			})
			if rawArgs := bytes.TrimSpace(st["arguments"]); len(rawArgs) > 0 && string(rawArgs) != "{}" && string(rawArgs) != "null" {
				var compact bytes.Buffer
				argStr := string(rawArgs)
				if json.Compact(&compact, rawArgs) == nil {
					argStr = compact.String()
				}
				events = append(events, wholeEvent{
					name: "step.delta",
					data: obj{
						"event_type": raw("step.delta"),
						"index":      raw(idx),
						"delta":      raw(map[string]any{"type": "arguments_delta", "arguments": argStr}),
					},
				})
			}
			events = append(events, wholeEvent{
				name: "step.stop",
				data: obj{"event_type": raw("step.stop"), "index": raw(idx)},
			})
		}
	}

	done := obj{}
	for _, k := range []string{"id", "model", "object", "role", "created", "status", "usage", "continuation_token", "errors", "service_tier"} {
		if v, ok := m[k]; ok {
			done[k] = v
		}
	}
	events = append(events, wholeEvent{
		name: "interaction.completed",
		data: obj{"event_type": raw("interaction.completed"), "interaction": raw(done)},
	})
	return events
}

// capturedHop pins the exact effective first-hop request parameters so
// subsequent requires_continuation hops reuse the same provider/key, URL,
// effective headers, context metadata, and body bytes (only adding
// continuation_token), without re-entering forwardTranslated.
type capturedHop struct {
	p        provider.Provider
	base     string
	path     string
	body     []byte
	hdr      http.Header
	in       http.Header
	conv     provider.Conversation
	model    string
	sentName string
	whole    bool
	set      bool
}

type capturedHopKey struct{}

func withHopCapture(ctx context.Context) (context.Context, *capturedHop) {
	c := &capturedHop{}
	return context.WithValue(ctx, capturedHopKey{}, c), c
}

func hopCaptureOf(ctx context.Context) *capturedHop {
	c, _ := ctx.Value(capturedHopKey{}).(*capturedHop)
	return c
}

// sendCapturedHop sends one continuation hop reusing the exact effective
// headers, context values, signing, metering (sentUp/gotDown), and Provider.Do
// from hop 1, honoring the caller's live ctx for cancellation.
func (s *Server) sendCapturedHop(ctx context.Context, cap *capturedHop, token string) (*http.Response, error) {
	if cap == nil || !cap.set {
		return nil, errors.New("interactions: missing first-hop request snapshot for continuation")
	}
	nextBody := withFields(cap.body, map[string]any{"continuation_token": token})
	hopCtx := provider.WithConversation(ctx, cap.conv)
	hopCtx = provider.WithClientHeaders(hopCtx, cap.p.ID, cap.in)
	if cap.model != "" {
		hopCtx = provider.WithModel(hopCtx, cap.p.ID, cap.model)
	}
	if cap.sentName != "" {
		hopCtx = provider.WithSentName(hopCtx, cap.p.ID, cap.sentName)
	}
	req, err := http.NewRequestWithContext(hopCtx, http.MethodPost, cap.base+cap.path, nil)
	if err != nil {
		return nil, err
	}
	provider.SetBody(req, nextBody)
	defer provider.LetGo(req)
	for k, vs := range cap.hdr {
		req.Header[k] = slices.Clone(vs)
	}
	if err := cap.p.Sign(hopCtx, req, provider.Interactions, nextBody); err != nil {
		return nil, err
	}
	sentUp(hopCtx, len(nextBody), len(nextBody))
	res, err := cap.p.Do(s.client, req)
	res = gotDown(hopCtx, res)
	if err != nil {
		return nil, err
	}
	if cap.whole {
		res = streamedWhole(provider.Interactions, res)
	}
	return res, nil
}

type interactionsRunResult struct {
	hopCount    int
	ended       bool
	emittedAny  bool
	emittedTool bool
	noRetry     bool
	usage       Usage
	hasUsage    bool
	stop        string
	err         error
	errEvent    *Event
}

// runInteractionsHops is the single shared multi-hop execution engine used by
// streamTranslated, non-streaming translate, and askTranslated.
//
// chatCarrier enables whole-turn Chat carrier bundling (true only for
// client-facing Chat callers, never for internal search/advisor rounds).
func (s *Server) runInteractionsHops(
	ctx context.Context,
	cap *capturedHop,
	p provider.Provider,
	model string,
	firstRes *http.Response,
	chatCarrier bool,
	abort func() bool,
	onRaw func(data string),
	keepalive func(),
	emit func(Event),
) interactionsRunResult {
	var res interactionsRunResult
	var prevHops Usage
	hasPrevHops := false
	prevToken := ""
	startedClient := false
	curRes := firstRes

	// One whole-turn step accumulator shared across all hops for Chat carrier.
	var turnSteps []json.RawMessage
	var turnStepsPtr *[]json.RawMessage
	if chatCarrier {
		turnStepsPtr = &turnSteps
	}
	// For Chat clients, once the first KToolStart arrives, buffer tool and
	// subsequent events until logical reply end so the first tool_call.id can
	// carry the complete multi-hop carriedTurn bundle.
	var heldChat []Event
	holdingChat := false

	forwardEv := func(ev Event) {
		if saysSomething(ev) {
			res.emittedAny = true
		}
		if ev.Kind == KToolStart {
			res.emittedTool = true
		}
		if chatCarrier {
			if ev.Kind == KToolStart {
				holdingChat = true
			}
			if holdingChat {
				heldChat = append(heldChat, ev)
				return
			}
		}
		emit(ev)
	}

	mergeUsage := func(out *interactionsOutcome) (Usage, bool) {
		switch {
		case out != nil && out.hasUsage && hasPrevHops:
			return out.usage.after(prevHops, false), true
		case out != nil && out.hasUsage:
			return out.usage, true
		case hasPrevHops:
			return prevHops, true
		default:
			return Usage{}, false
		}
	}

	for {
		res.hopCount++
		hopNum := res.hopCount
		rd, sse := eventStream(curRes)
		if !sse {
			b, _ := io.ReadAll(io.LimitReader(rd, 1<<20))
			curRes.Body.Close()
			res.err = fmt.Errorf("%s %s: %s", p.Name, didNotStream, provider.APIError(b, "unexpected reply"))
			res.usage, res.hasUsage = mergeUsage(nil)
			res.noRetry = hopNum > 1 || res.emittedTool
			return res
		}

		dec, out := newInteractionsDecoder(p.ID, model, turnStepsPtr)
		serr := readSSEAlive(rd, func(_, data string) error {
			if onRaw != nil {
				onRaw(data)
			}
			if err := dec(data, func(ev Event) {
				switch ev.Kind {
				case KStart:
					if !startedClient {
						startedClient = true
						emit(ev)
					}
				case KUsage, KStop:
					// Emitted once at logical reply completion by the runner.
				case KError:
					// Handled cleanly after hop read finishes so multi-hop usage
					// and retry flags stay consistent.
				default:
					forwardEv(ev)
				}
			}); err != nil {
				return err
			}
			if out.errEvent != nil {
				return errStreamCut
			}
			if abort != nil && abort() {
				return errLooped
			}
			if saidOver(provider.Interactions, data) {
				return errDoneSaid
			}
			return nil
		}, keepalive)
		curRes.Body.Close()
		if errors.Is(serr, errStreamCut) || errors.Is(serr, errDoneSaid) {
			serr = nil
		}

		res.ended = out.ended
		if out.emittedTool {
			res.emittedTool = true
		}

		if errors.Is(serr, errLooped) || (abort != nil && abort()) {
			res.err = errLooped
			res.usage, res.hasUsage = mergeUsage(out)
			res.noRetry = true
			return res
		}
		if serr != nil {
			res.err = serr
			res.usage, res.hasUsage = mergeUsage(out)
			res.noRetry = hopNum > 1 || res.emittedTool
			return res
		}
		if out.errEvent != nil {
			res.errEvent = out.errEvent
			res.usage, res.hasUsage = mergeUsage(out)
			res.noRetry = hopNum > 1 || res.emittedTool
			return res
		}
		if !out.ended && ctx.Err() == nil {
			res.err = errEndedShort
			res.usage, res.hasUsage = mergeUsage(out)
			res.noRetry = hopNum > 1 || res.emittedTool
			return res
		}

		if out.status == "requires_continuation" {
			if abort != nil && abort() {
				res.err = errLooped
				res.usage, res.hasUsage = mergeUsage(out)
				res.noRetry = true
				return res
			}
			if ctx.Err() != nil {
				res.err = ctx.Err()
				res.usage, res.hasUsage = mergeUsage(out)
				res.noRetry = true
				return res
			}
			tok := strings.TrimSpace(out.continuationToken)
			if tok == "" || tok == prevToken {
				res.err = errors.New("interactions: requires_continuation without advancing continuation_token")
				res.usage, res.hasUsage = mergeUsage(out)
				res.noRetry = true
				return res
			}
			if out.hasUsage {
				if hasPrevHops {
					prevHops = out.usage.after(prevHops, false)
				} else {
					prevHops = out.usage
					hasPrevHops = true
				}
			}
			prevToken = tok
			if keepalive != nil {
				keepalive()
			}
			nextRes, err := s.sendCapturedHop(ctx, cap, tok)
			if err != nil {
				res.err = err
				res.usage, res.hasUsage = prevHops, hasPrevHops
				res.noRetry = true
				return res
			}
			if nextRes.StatusCode >= 400 {
				b, _ := io.ReadAll(io.LimitReader(nextRes.Body, 1<<20))
				nextRes.Body.Close()
				msg := providerError(p, nextRes.Status, b)
				errEv := Event{Kind: KError, Text: msg, Status: nextRes.StatusCode, Said: b}
				res.errEvent = &errEv
				res.usage, res.hasUsage = prevHops, hasPrevHops
				res.noRetry = true
				return res
			}
			curRes = nextRes
			continue
		}

		// Final logical reply completed!
		finalUsage, hasFinalUsage := mergeUsage(out)
		res.usage, res.hasUsage = finalUsage, hasFinalUsage
		res.stop = cmp.Or(out.stop, "stop")
		if res.emittedTool && res.stop == "stop" {
			res.stop = "tool"
		}

		// Flush Chat whole-turn carrier and any buffered tool events once.
		if chatCarrier {
			var rawTurn string
			if len(turnSteps) > 0 {
				if b, err := json.Marshal(carriedTurn{V: 1, By: sealInteractionsTurn, Steps: turnSteps}); err == nil {
					rawTurn = string(b)
					noteInteractionsOrigin(rawTurn, p.ID, model)
				}
			}
			if len(heldChat) > 0 {
				tagged := false
				for _, ev := range heldChat {
					if !tagged && ev.Kind == KToolStart && rawTurn != "" {
						ev.ID = reasonedTurnID(ev.ID, rawTurn)
						tagged = true
					}
					emit(ev)
				}
			}
			if rawTurn != "" {
				emit(Event{Kind: KSealed, Name: sealInteractionsTurn, Text: rawTurn})
			}
		}

		if hasFinalUsage {
			emit(Event{Kind: KUsage, Usage: finalUsage})
		}
		emit(Event{Kind: KStop, Stop: res.stop})
		res.noRetry = hopNum > 1 || res.emittedTool
		return res
	}
}
