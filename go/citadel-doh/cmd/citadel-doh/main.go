// citadel-doh — production DNS-over-HTTPS resolver for CITADEL-DoH.
//
// This binary is the production artifact of the multi-language
// architecture. It:
//
//   - Serves RFC 8484 DoH over HTTPS (POST + GET)
//   - Parses DNS wire format via the Rust parser (when built with
//     the `citadel_parser` tag) or a pure-Go fallback
//   - Calls the Python detection sidecar over localhost HTTP
//   - Emits CITADEL-* response headers (score, action) for observability
//
// Architecture: resolver + sidecar in the same Kubernetes pod.
// The sidecar (Files 51-58) hosts the ML detection model; this
// process is the throughput-sensitive DoH front-end. Splitting them
// lets us scale the resolver horizontally without duplicating the
// ~50 MB model in every replica.
package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"log/slog"
	"net"
	"os"
	"os/signal"
	"runtime"
	"syscall"
	"time"

	"github.com/citadel-doh/citadel-doh/internal/config"
	"github.com/citadel-doh/citadel-doh/internal/detector"
	"github.com/citadel-doh/citadel-doh/internal/server"
)

// Version is set at build time via -ldflags="-X main.Version=...".
// Falls back to "dev" when building from source without ldflags.
var Version = "dev"

func main() {
	var (
		configPath = flag.String("config", "config/default_config.yaml",
			"path to default_config.yaml")
		listenHost = flag.String("host", "", "override listen host (default: from config)")
		listenPort = flag.Int("port", 0, "override listen port (default: from config)")
		sidecarURL = flag.String("sidecar", "",
			"override sidecar URL (default: from config)")
		showVersion = flag.Bool("version", false, "print version and exit")
		logLevel    = flag.String("log-level", "info", "log level: debug|info|warn|error")
	)
	flag.Parse()

	if *showVersion {
		fmt.Printf("citadel-doh %s (go %s, %s/%s)\n",
			Version, runtime.Version(), runtime.GOOS, runtime.GOARCH)
		fmt.Printf("parser backend: %s\n", parserBackend())
		os.Exit(0)
	}

	// Configure structured logging. slog gives us level filtering,
	// structured key/values, and JSON output when we need it — all
	// without pulling in a third-party logger.
	level, err := parseLogLevel(*logLevel)
	if err != nil {
		fmt.Fprintf(os.Stderr, "invalid --log-level: %v\n", err)
		os.Exit(2)
	}
	logger := slog.New(slog.NewJSONHandler(os.Stdout, &slog.HandlerOptions{
		Level: level,
	}))
	slog.SetDefault(logger)

	// Load configuration
	cfg, err := config.Load(*configPath)
	if err != nil {
		logger.Error("config load failed", "path", *configPath, "err", err)
		os.Exit(1)
	}
	if *listenHost != "" {
		cfg.ListenHost = *listenHost
	}
	if *listenPort != 0 {
		cfg.ListenPort = *listenPort
	}
	if *sidecarURL != "" {
		cfg.SidecarURL = *sidecarURL
	}
	if cfg.SidecarURL == "" {
		// Sensible default matching DetectionSidecar
		cfg.SidecarURL = "http://127.0.0.1:9090"
	}

	// Build the detector client (never fails — degrades to score 0.0)
	det := detector.New(cfg.SidecarURL, detector.Options{
		Timeout:        500 * time.Millisecond,
		AllowDegraded:  true,
		Logger:         logger,
	})

	// Build the DoH server
	srv, err := server.New(server.Config{
		Host:            cfg.ListenHost,
		Port:            cfg.ListenPort,
		Path:            cfg.EndpointPath,
		TLS:             cfg.TLS,
		Detector:        det,
		BlockingMode:    cfg.DetectionMode == "block",
		AnomalyThreshold: cfg.AnomalyThreshold,
		Logger:          logger,
	})
	if err != nil {
		logger.Error("server construction failed", "err", err)
		os.Exit(1)
	}

	// Bind first so we can print the actual port (important when
	// port == 0 in tests / K8s NodePort).
	ln, err := net.Listen("tcp", srv.Addr())
	if err != nil {
		logger.Error("bind failed", "addr", srv.Addr(), "err", err)
		os.Exit(1)
	}
	logger.Info("citadel-doh ready",
		"version", Version,
		"addr", ln.Addr().String(),
		"path", cfg.EndpointPath,
		"parser", parserBackend(),
		"sidecar", cfg.SidecarURL,
		"blocking_mode", cfg.DetectionMode == "block",
	)

	// Graceful shutdown: cancel on SIGINT/SIGTERM, give in-flight
	// requests up to 10 s to complete.
	ctx, stop := signal.NotifyContext(context.Background(),
		os.Interrupt, syscall.SIGTERM)
	defer stop()

	serveErr := make(chan error, 1)
	go func() { serveErr <- srv.Serve(ln) }()

	select {
	case <-ctx.Done():
		logger.Info("shutdown signal received")
	case err := <-serveErr:
		if err != nil && !errors.Is(err, context.Canceled) {
			logger.Error("server error", "err", err)
			os.Exit(1)
		}
	}

	shutdownCtx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	if err := srv.Shutdown(shutdownCtx); err != nil {
		logger.Error("graceful shutdown failed", "err", err)
		os.Exit(1)
	}
	logger.Info("shutdown complete")
}

func parseLogLevel(s string) (slog.Level, error) {
	switch s {
	case "debug":
		return slog.LevelDebug, nil
	case "info":
		return slog.LevelInfo, nil
	case "warn":
		return slog.LevelWarn, nil
	case "error":
		return slog.LevelError, nil
	}
	return 0, fmt.Errorf("unknown level %q (want debug|info|warn|error)", s)
}

// parserBackend is set by parser_cgo.go / parser.go depending on
// build tags. It lets --version and the startup log report which
// parser is linked.
func parserBackend() string {
	return backendName
}
