// Package config loads config/default_config.yaml into a struct.
//
// The struct is deliberately minimal — only the fields the resolver
// actually reads. Everything else (crypto parameters, ensemble
// weights, etc.) is consumed by the Python sidecar and does not need
// to be duplicated here.
//
// Defaults are applied for every field so a partial YAML file
// (or a missing file) still produces a runnable server. This matters
// for CI: `go test ./...` runs against a synthetic config that
// contains only the fields the tests exercise.
package config

import (
	"fmt"
	"os"

	"gopkg.in/yaml.v3"
)

// Config is the subset of default_config.yaml that the Go resolver reads.
type Config struct {
	// From top-level "dns" section
	ListenHost     string `yaml:"listen_host"`
	ListenPort     int    `yaml:"listen_port"`
	EndpointPath   string `yaml:"listen_path"`
	UpstreamMode   string `yaml:"upstream_mode"`
	UpstreamAddr   string `yaml:"upstream_resolver"`
	TLS            TLSConfig `yaml:"tls"`
	QueryTimeoutMs int    `yaml:"query_timeout_ms"`

	// From "system" section
	DetectionMode    string  `yaml:"detection_mode"`
	AnomalyThreshold float64 `yaml:"anomaly_threshold"`

	// Not in the file — injected by CLI flags or defaults
	SidecarURL string `yaml:"-"`
}

// TLSConfig describes the certificate paths used by the HTTPS listener.
type TLSConfig struct {
	CertPath string `yaml:"cert_path"`
	KeyPath  string `yaml:"key_path"`
	// When both cert and key are empty, the server generates an
	// in-memory self-signed certificate for localhost. This is the
	// default for CI; production deployments inject real cert paths
	// (or a Kubernetes TLS Secret, mounted as files).
	AutoGenerate bool `yaml:"auto_generate"`
}

// Load reads a YAML file and returns a Config with defaults applied.
func Load(path string) (*Config, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("read %s: %w", path, err)
	}

	// The YAML has a "dns" section that maps to our top-level fields
	// plus other sections we ignore. Parse into an intermediate struct
	// to avoid a flat unmarshal mismatch.
	var rawDoc struct {
		DNS struct {
			ListenHost       string    `yaml:"listen_host"`
			ListenPort       int       `yaml:"listen_port"`
			ListenPath       string    `yaml:"listen_path"`
			UpstreamMode     string    `yaml:"upstream_mode"`
			UpstreamResolver string    `yaml:"upstream_resolver"`
			TLS              TLSConfig `yaml:"tls"`
			QueryTimeoutMs   int       `yaml:"query_timeout_ms"`
		} `yaml:"dns"`
		System struct {
			DetectionMode    string  `yaml:"detection_mode"`
			AnomalyThreshold float64 `yaml:"anomaly_threshold"`
		} `yaml:"system"`
	}
	if err := yaml.Unmarshal(raw, &rawDoc); err != nil {
		return nil, fmt.Errorf("parse %s: %w", path, err)
	}

	cfg := &Config{
		ListenHost:       rawDoc.DNS.ListenHost,
		ListenPort:       rawDoc.DNS.ListenPort,
		EndpointPath:     rawDoc.DNS.ListenPath,
		UpstreamMode:     rawDoc.DNS.UpstreamMode,
		UpstreamAddr:     rawDoc.DNS.UpstreamResolver,
		TLS:              rawDoc.DNS.TLS,
		QueryTimeoutMs:   rawDoc.DNS.QueryTimeoutMs,
		DetectionMode:    rawDoc.System.DetectionMode,
		AnomalyThreshold: rawDoc.System.AnomalyThreshold,
	}
	applyDefaults(cfg)
	return cfg, nil
}

func applyDefaults(c *Config) {
	if c.ListenHost == "" {
		c.ListenHost = "127.0.0.1"
	}
	if c.ListenPort == 0 {
		c.ListenPort = 8443
	}
	if c.EndpointPath == "" {
		c.EndpointPath = "/dns-query"
	}
	if c.UpstreamMode == "" {
		c.UpstreamMode = "synthetic"
	}
	if c.QueryTimeoutMs == 0 {
		c.QueryTimeoutMs = 500
	}
	if c.DetectionMode == "" {
		c.DetectionMode = "monitor"
	}
	if c.AnomalyThreshold == 0 {
		c.AnomalyThreshold = 0.5
	}
	if c.TLS.CertPath == "" && c.TLS.KeyPath == "" {
		c.TLS.AutoGenerate = true
	}
}
