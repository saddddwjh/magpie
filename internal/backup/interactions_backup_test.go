package backup

import (
	"encoding/json"
	"testing"

	"github.com/yetone/magpie/internal/appdir"
	"github.com/yetone/magpie/internal/provider"
)

func TestBackupRestoresInteractionsFields(t *testing.T) {
	home(t)
	appdir.UseExecutable("")
	orig := provider.Provider{
		ID:                 "google-custom",
		Name:               "Google Custom",
		Interactions:       "https://api.example.com/v1beta",
		InteractionsFilled: true,
		Key:                "AIza-backup-test",
	}
	if err := provider.Save(orig); err != nil {
		t.Fatal(err)
	}
	b, err := Collect(true, "test")
	if err != nil {
		t.Fatal(err)
	}
	raw, err := json.Marshal(b)
	if err != nil {
		t.Fatal(err)
	}
	// Restore into a fresh home.
	home(t)
	appdir.UseExecutable("")
	var in Bundle
	if err := json.Unmarshal(raw, &in); err != nil {
		t.Fatal(err)
	}
	if _, err := Restore(in, Parts{Providers: true}); err != nil {
		t.Fatal(err)
	}
	got, err := provider.Find("google-custom")
	if err != nil {
		t.Fatal(err)
	}
	if got.Interactions != orig.Interactions || !got.InteractionsFilled {
		t.Fatalf("restored provider lost Interactions fields: %+v", got)
	}
}
