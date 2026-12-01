// CITADEL-DoH — Go resolver module.
//
// Requires Go 1.21+ for:
//   - log/slog (std logger with structured output)
//   - slices and maps packages (for parser fuzz helpers)
//   - net/http ServeMux method+path routing ("POST /dns-query")
//
// All runtime dependencies are stdlib EXCEPT gopkg.in/yaml.v3, which
// is used to parse config/default_config.yaml (the same file the
// Python code reads). Keeping the config format shared across
// languages avoids the "two sources of truth" problem.
//
// The cgo path (parser_cgo.go) links against the Rust static library
// produced by `cargo build --release` in rust/dns_parser/.

module github.com/citadel-doh/citadel-doh

go 1.21

require (
	gopkg.in/yaml.v3 v3.0.1
)
