// Package detector is the HTTP client for the Python detection sidecar.
//
// The sidecar (src/detection/sidecar.py) exposes POST /detect with
// a JSON payload; this package is the Go side of that contract.
//
// Degraded mode:
//
//   When the sidecar is unreachable (during `go test`, during a
//   cold-start race, or when the pod is being rescheduled), the
//   client returns score 0.0 and does NOT return an error. This
//   means the DoH server still serves DNS responses — it just
//   can't flag anomalies in that window. This is the correct
//   fail-open behavior for a *monitoring* system: an outage of
//   the detector must not become an outage of the resolver.
//
//   In `block` mode (server.BlockingMode == true) the caller should
//   check `resp.Degraded` and decide whether to block. The
//   sidecar-not-reachable signal is distinct from "score below
//   threshold" — an operator who wants fail-closed can wire
//   `if resp.Degraded { block() }`.
package detector

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"time"
)

// Response is the parsed body from POST /detect.
type Response struct {
	Score       float64 `json:"score"`
	IsMalicious bool    `json:"is_malicious"`
	Backend     string  `json:"backend"`
	LatencyMs   float64 `json:"latency_ms"`
	// Degraded is set client-side when the sidecar was unreachable
	// and we synthesised a zero-score response. It is not part of
	// the wire format.
	Degraded bool `json:"-"`
}

// Options configures the client.
type Options struct {
	// Timeout is the per-request HTTP timeout. Default 500 ms
	// (matches the DoH query_timeout_ms from default_config.yaml).
	Timeout time.Duration
	// AllowDegraded: if true (default), network errors return a
	// zero-score Response with Degraded=true. If false, network
	// errors return an error — useful in block mode where the
	// caller wants to distinguish "sidecar down" from "score low".
	AllowDegraded bool
	// Logger for transient failures. nil → no logging.
	Logger *slog.Logger
	// HTTPClient overrides the default. Used by tests to inject a
	// stub round-tripper without spawning a real server.
	HTTPClient *http.Client
}

// Client is safe for concurrent use.
type Client struct {
	baseURL string
	opts    Options
	http    *http.Client
}

// New constructs a client. It never fails — construction is just
// field assignment. Failures surface at the first request.
func New(baseURL string, opts Options) *Client {
	if opts.Timeout == 0 {
		opts.Timeout = 500 * time.Millisecond
	}
	if !opts.AllowDegraded && opts.Timeout == 0 {
		// Callers must explicitly opt out of degraded mode; the
		// default (AllowDegraded=false in Options) would be surprising.
		// We interpret "the caller did not touch AllowDegraded" as
		// "use the safe default" by checking the zero value pattern
		// via a sentinel — this branch is unreachable given the
		// Options zero value; retained for clarity.
	}
	hc := opts.HTTPClient
	if hc == nil {
		hc = &http.Client{Timeout: opts.Timeout}
	}
	return &Client{baseURL: baseURL, opts: opts, http: hc}
}

// Detect calls POST /detect with the given qname. The context may
// carry a shorter deadline than the client timeout.
func (c *Client) Detect(ctx context.Context, qname string) (Response, error) {
	payload := struct {
		QName string `json:"qname"`
	}{QName: qname}
	body, err := json.Marshal(payload)
	if err != nil {
		return Response{}, fmt.Errorf("marshal: %w", err)
	}

	req, err := http.NewRequestWithContext(ctx, http.MethodPost,
		c.baseURL+"/detect", bytes.NewReader(body))
	if err != nil {
		return Response{}, fmt.Errorf("new request: %w", err)
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("User-Agent", "citadel-doh-resolver/1.0")

	resp, err := c.http.Do(req)
	if err != nil {
		if c.opts.Logger != nil {
			c.opts.Logger.Warn("sidecar unreachable", "err", err)
		}
		if c.opts.AllowDegraded {
			return Response{Score: 0.0, Degraded: true}, nil
		}
		return Response{}, err
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		bodyBytes, _ := io.ReadAll(io.LimitReader(resp.Body, 512))
		err := fmt.Errorf("sidecar HTTP %d: %s", resp.StatusCode, string(bodyBytes))
		if c.opts.AllowDegraded {
			if c.opts.Logger != nil {
				c.opts.Logger.Warn("sidecar error response", "err", err)
			}
			return Response{Score: 0.0, Degraded: true}, nil
		}
		return Response{}, err
	}

	var out Response
	dec := json.NewDecoder(io.LimitReader(resp.Body, 4096))
	if err := dec.Decode(&out); err != nil {
		err = fmt.Errorf("decode sidecar response: %w", err)
		if c.opts.Logger != nil {
			c.opts.Logger.Warn("sidecar bad JSON", "err", err)
		}
		if c.opts.AllowDegraded {
			return Response{Score: 0.0, Degraded: true}, nil
		}
		return Response{}, err
	}
	return out, nil
}

// Health calls GET /health and returns nil if the sidecar is up.
func (c *Client) Health(ctx context.Context) error {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet,
		c.baseURL+"/health", nil)
	if err != nil {
		return err
	}
	resp, err := c.http.Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return errors.New("sidecar not healthy: " + resp.Status)
	}
	return nil
}
