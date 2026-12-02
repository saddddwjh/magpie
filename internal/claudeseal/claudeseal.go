// Package claudeseal carries Claude's signed reasoning through a Responses
// client (mysterious_dove_96933 on Discord).
//
// Claude signs each thinking block and seals a redacted_thinking block
// whole, and Anthropic wants both back as they came on the next request
// of a tool loop. A Responses client such as Codex, with store off, keeps
// only what a reply's reasoning items carry, and of those only
// encrypted_content is opaque. So magpie writes the block there: "magpie-
// claude1:" and the block's JSON in base64, which only magpie reads. Sent
// to OpenAI it would be refused as invalid_encrypted_content, so the
// gateway drops it before any Responses upstream, and a rollout is made
// portable by dropping it there (sessions.PortCodexRollouts).
package claudeseal

import (
	"encoding/base64"
	"encoding/json"
	"strings"
)

// Mark begins the encrypted_content of a reasoning item carrying a
// Claude block.
const Mark = "magpie-claude1:"

// Seal is the encrypted_content carrying block, a Messages content block
// (thinking with its signature, or redacted_thinking).
func Seal(block []byte) string {
	return Mark + base64.StdEncoding.EncodeToString(block)
}

// Open is the block an encrypted_content carries: ours is false for one
// magpie didn't seal, and block nil for one of magpie's that can't be
// read.
func Open(encrypted string) (block json.RawMessage, ours bool) {
	b64, ok := strings.CutPrefix(encrypted, Mark)
	if !ok {
		return nil, false
	}
	b, err := base64.StdEncoding.DecodeString(b64)
	if err != nil || !json.Valid(b) {
		return nil, true
	}
	return b, true
}

// Is reports whether encrypted is one magpie sealed.
func Is(encrypted string) bool { return strings.HasPrefix(encrypted, Mark) }

// InterMark begins an opaque carrier wrapping a Google Interactions API step
// (such as a signed thought step).
const InterMark = "magpie-inter1:"

// SealInter wraps a raw Interactions step JSON object under InterMark.
func SealInter(step []byte) string {
	return InterMark + base64.StdEncoding.EncodeToString(step)
}

// OpenInter unpacks an InterMark carrier. ours is false when encrypted does
// not start with InterMark; step is nil when ours is true but the payload is
// malformed.
func OpenInter(encrypted string) (step json.RawMessage, ours bool) {
	b64, ok := strings.CutPrefix(encrypted, InterMark)
	if !ok {
		return nil, false
	}
	b, err := base64.StdEncoding.DecodeString(b64)
	if err != nil || !json.Valid(b) {
		return nil, true
	}
	return b, true
}

// IsInter reports whether encrypted starts with InterMark.
func IsInter(encrypted string) bool { return strings.HasPrefix(encrypted, InterMark) }

// IsAny reports whether encrypted starts with either Mark or InterMark.
func IsAny(encrypted string) bool { return Is(encrypted) || IsInter(encrypted) }
