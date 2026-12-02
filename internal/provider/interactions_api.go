package provider

import (
	"net/url"
	"strings"

	"github.com/yetone/magpie/internal/lazyre"
)

const InteractionsPath = "/interactions"

var interactionsMethod = lazyre.New(`(?i)/interactions(?:[/?#].*)?$`)

func InteractionsBase(u string) string {
	u = strings.TrimRight(WithScheme(strings.TrimSpace(u), "https"), "/")
	if u == "" {
		return ""
	}
	u = strings.TrimRight(interactionsMethod.ReplaceAllString(u, ""), "/")
	if pu, err := url.Parse(u); err == nil && strings.EqualFold(pu.Hostname(), "generativelanguage.googleapis.com") && strings.Trim(pu.Path, "/") == "" {
		return u + "/v1beta"
	}
	return u
}

func InteractionsAsked(u string) string {
	if u == "" || interactionsKept(u) {
		return u
	}
	return InteractionsBase(u)
}

func interactionsKept(u string) bool {
	if strings.TrimSpace(u) != u || strings.HasSuffix(u, "/") || strings.ContainsAny(u, "?#") || containsFoldASCII(u, "/interactions") {
		return false
	}
	i := strings.Index(u, "://")
	if i <= 0 {
		return false
	}
	j := strings.IndexByte(u[i+3:], '/')
	return j > 0
}

func containsFoldASCII(s, sub string) bool {
	n := len(sub)
	if n == 0 || len(s) < n {
		return false
	}
	for i := 0; i <= len(s)-n; i++ {
		if strings.EqualFold(s[i:i+n], sub) {
			return true
		}
	}
	return false
}

func (p Provider) AIStudioInteractionsPair() bool {
	return strings.EqualFold(p.Chat, AIStudioChat) && strings.EqualFold(p.Interactions, AIStudioGemini)
}
