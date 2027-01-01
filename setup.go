package main

import (
	"bufio"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/BurntSushi/toml"
)

func setupFailed(format string, args ...any) {
	fmt.Fprintf(os.Stderr, format+"\n", args...)
	os.Exit(1)
}

// runSetup exits the process with status 1 on any error.
func runSetup() {
	fmt.Println("=== codehalter LLM Setup ===")
	fmt.Println()

	reader := bufio.NewReader(os.Stdin)
	// required, if non-empty, is printed before exiting on an empty answer.
	ask := func(prompt, required string) string {
		fmt.Print(prompt)
		line, err := reader.ReadString('\n')
		if err != nil {
			setupFailed("Error reading input: %v", err)
		}
		line = strings.TrimSpace(line)
		if line == "" && required != "" {
			setupFailed("%s", required)
		}
		return line
	}
	server := ask("LLM server URL (e.g. http://localhost:8080): ", "Server URL is required.")
	apiKey := ask("API key (optional, press Enter to skip): ", "")
	model := ask("Model name (e.g. llama-3.1-8b): ", "Model name is required.")

	settings := Settings{
		LLM: []LLMConnection{{
			Server: server,
			APIKey: apiKey,
			Model:  model,
		}},
	}

	fmt.Println()
	fmt.Println("Testing connection...")

	// probeLLM already logs the failure reason to stderr via slog.
	result := probeLLM(context.Background(), &settings.LLM[0])
	switch {
	case !result.Reachable:
		c := &settings.LLM[0]
		setupFailed("Connection failed: neither %s nor %s answered with 200. Check the URL and the API key.", c.endpoint("/v1/models"), c.endpoint("/props"))
	case !result.ModelKnown:
		fmt.Println("Connection successful, but the server does not list its models, so the model name could not be checked.")
	case !result.ModelLoaded:
		fmt.Println("Server is reachable, but model not found in /v1/models list.")
		fmt.Println("You may still be able to use it: double-check the model name.")
	default:
		fmt.Println("Connection successful!")
		fmt.Println("Model is loaded and ready.")
	}

	configPath, err := globalSettingsPath()
	if err != nil {
		setupFailed("Could not determine home directory: %v", err)
	}
	configDir := filepath.Dir(configPath)
	if err := os.MkdirAll(configDir, 0755); err != nil {
		setupFailed("Could not create config directory: %v", err)
	}

	// 0600 for the backup and the file: both can hold an api_key.
	if old, err := os.ReadFile(configPath); err == nil && len(old) > 0 {
		hash := sha256.Sum256(old)
		backupPath := filepath.Join(configDir, fmt.Sprintf("settings.backup-%s-%s", time.Now().Format("20060102150405"), hex.EncodeToString(hash[:])[:8]))
		if err := os.WriteFile(backupPath, old, 0o600); err != nil {
			fmt.Fprintf(os.Stderr, "Warning: could not create backup: %v\n", err)
		}
	}

	data, err := toml.Marshal(settings)
	if err != nil {
		setupFailed("Could not write settings.toml: %v", err)
	}
	// WriteFile keeps the mode of a file that already exists.
	if err := os.Chmod(configPath, 0o600); err != nil && !os.IsNotExist(err) {
		fmt.Fprintf(os.Stderr, "Warning: could not restrict settings.toml to your user: %v\n", err)
	}
	if err := os.WriteFile(configPath, data, 0o600); err != nil {
		setupFailed("Could not write settings.toml: %v", err)
	}

	fmt.Println()
	fmt.Printf("Settings written to %s\n", configPath)
	fmt.Println("Setup complete! You can now start codehalter.")
}
