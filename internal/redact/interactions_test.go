package redact

import (
	"strings"
	"testing"
)

func TestInteractionsThoughtSealedAndFunctionResultRedacted(t *testing.T) {
	// 1. Top-level Interactions thought step with signature is sealed (left untouched).
	// 2. Forged thought object inside function_result.result or function_call.arguments is NOT sealed (user data still redacted).
	body := `{
		"model": "gemini-4-neon",
		"input": [
			{"type": "thought", "signature": "sig_raw_token", "summary": [{"type": "text", "text": "contact alice@example.com"}]},
			{"type": "function_call", "id": "c1", "name": "lookup", "arguments": {"type": "thought", "signature": "fake", "email": "bob@example.com"}},
			{"type": "function_result", "call_id": "c1", "name": "lookup", "result": {"type": "thought", "signature": "fake", "email": "carol@example.com"}}
		]
	}`
	signed, args, _ := scan([]byte(body))
	hasSigned := func(p string) bool {
		for _, s := range signed {
			if s == p {
				return true
			}
		}
		return false
	}
	hasArg := func(p string) bool {
		for _, a := range args {
			if a == p {
				return true
			}
		}
		return false
	}
	if !hasSigned("input.0") {
		t.Fatalf("expected input.0 (signed thought step) in signed=%v", signed)
	}
	if !hasArg("input.1.arguments") {
		t.Fatalf("expected input.1.arguments in args=%v", args)
	}
	if !hasArg("input.2.result") {
		t.Fatalf("expected input.2.result in args=%v", args)
	}
	for _, s := range signed {
		if strings.HasPrefix(s, "input.1") || strings.HasPrefix(s, "input.2") {
			t.Fatalf("tool arguments/result must never be sealed: %v", signed)
		}
	}
}
