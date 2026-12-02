package claudeseal

import "testing"

func TestInterSealIsolation(t *testing.T) {
	step := []byte(`{"type":"thought","signature":"sig-abc","summary":[{"type":"text","text":"hi"}]}`)
	sealed := SealInter(step)
	if !IsInter(sealed) || !IsAny(sealed) {
		t.Fatalf("expected IsInter and IsAny true for %q", sealed)
	}
	if Is(sealed) {
		t.Fatalf("Claude Is() must be false for InterMark")
	}
	if block, ours := Open(sealed); ours || block != nil {
		t.Fatalf("Claude Open() must not claim InterMark: block=%s ours=%v", block, ours)
	}
	got, ours := OpenInter(sealed)
	if !ours || string(got) != string(step) {
		t.Fatalf("OpenInter = %s, %v; want %s, true", got, ours, step)
	}
	if got, ours := OpenInter(InterMark + "!!!not-base64!!!"); !ours || got != nil {
		t.Fatalf("malformed InterMark = %v, %v; want nil, true", got, ours)
	}
	claudeSealed := Seal([]byte(`{"type":"thinking","signature":"csig"}`))
	if IsInter(claudeSealed) || !IsAny(claudeSealed) {
		t.Fatalf("IsInter/IsAny mismatch on Claude seal")
	}
	if got, ours := OpenInter(claudeSealed); ours || got != nil {
		t.Fatalf("OpenInter must not claim Claude Mark")
	}
}
