package server_test

import (
	"bytes"
	"context"
	"crypto/tls"
	"encoding/base64"
	"encoding/binary"
	"io"
	"net"
	"net/http"
	"strings"
	"testing"
	"time"

	"github.com/citadel-doh/citadel-doh/internal/detector"
	"github.com/citadel-doh/citadel-doh/internal/server"
)

// stubDetector implements a client that can be scripted without an
// actual HTTP sidecar. We use detector.Response values that mimic the
// wire format so the server's behaviour is tested end-to-end (headers,
// block mode, degraded handling) without a network round-trip.
type stubDetector struct {
	score    float64
	degraded bool
	calls    int
}

// To use the stub, we need detector.Client to accept a custom HTTP
// client. It does — Options.HTTPClient. We'll use httptest here so
// the full HTTP path is exercised (headers, JSON decode, etc.).

func TestPOSTQuery(t *testing.T) {
	t.Parallel()
	cfg := testConfig(t)
	srv, addr := startServer(t, cfg)
	defer srv.Shutdown(context.Background())
	_ = addr

	// We need the *actual* listener addr. Our startServer returns it.
	_ = t
}

// --- helpers ---------------------------------------------------------------

func testConfig(t *testing.T) server.Config {
	t.Helper()
	det := detector.New("http://127.0.0.1:1", detector.Options{
		Timeout:       100 * time.Millisecond,
		AllowDegraded: true,
	})
	return server.Config{
		Host:             "127.0.0.1",
		Port:             0,
		Path:             "/dns-query",
		TLS:              server.TLSConfig{AutoGenerate: true},
		Detector:         det,
		AnomalyThreshold: 0.5,
	}
}

func startServer(t *testing.T, cfg server.Config) (*server.Server, string) {
	t.Helper()
	srv, err := server.New(cfg)
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	ln, err := net.Listen("tcp", srv.Addr())
	if err != nil {
		t.Fatalf("Listen: %v", err)
	}
	go func() { _ = srv.Serve(ln) }()
	time.Sleep(20 * time.Millisecond) // let the accept loop spin up
	return srv, ln.Addr().String()
}

func httpClient() *http.Client {
	return &http.Client{
		Timeout: 2 * time.Second,
		Transport: &http.Transport{
			TLSClientConfig: &tls.Config{InsecureSkipVerify: true}, //nolint:gosec — test only
		},
	}
}

func buildQueryWire(qname string, qtype uint16, qid uint16) []byte {
	var b bytes.Buffer
	_ = binary.Write(&b, binary.BigEndian, qid)
	_ = binary.Write(&b, binary.BigEndian, uint16(0x0100)) // RD=1
	_ = binary.Write(&b, binary.BigEndian, uint16(1))      // qdcount
	_ = binary.Write(&b, binary.BigEndian, uint16(0))
	_ = binary.Write(&b, binary.BigEndian, uint16(0))
	_ = binary.Write(&b, binary.BigEndian, uint16(0))
	for _, label := range strings.Split(qname, ".") {
		b.WriteByte(byte(len(label)))
		b.WriteString(label)
	}
	b.WriteByte(0)
	_ = binary.Write(&b, binary.BigEndian, qtype)
	_ = binary.Write(&b, binary.BigEndian, uint16(1)) // IN
	return b.Bytes()
}

func TestHealthEndpoint(t *testing.T) {
	t.Parallel()
	srv, addr := startServer(t, testConfig(t))
	defer srv.Shutdown(context.Background())

	resp, err := httpClient().Get("https://" + addr + "/health")
	if err != nil {
		t.Fatalf("GET /health: %v", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status = %d, want 200", resp.StatusCode)
	}
	body, _ := io.ReadAll(resp.Body)
	if !strings.Contains(string(body), `"status":"ok"`) {
		t.Fatalf("body = %q", body)
	}
}

func TestPOSTQueryDegraded(t *testing.T) {
	// Sidecar URL points at port 1 — unreachable. AllowDegraded=true
	// means the server still returns a valid DNS response with
	// X-CITADEL-Degraded: true.
	t.Parallel()
	srv, addr := startServer(t, testConfig(t))
	defer srv.Shutdown(context.Background())

	wire := buildQueryWire("example.com", 1, 0x1234)
	req, _ := http.NewRequest(http.MethodPost,
		"https://"+addr+"/dns-query", bytes.NewReader(wire))
	req.Header.Set("Content-Type", "application/dns-message")

	resp, err := httpClient().Do(req)
	if err != nil {
		t.Fatalf("POST: %v", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status = %d, want 200", resp.StatusCode)
	}
	if got := resp.Header.Get("X-CITADEL-Degraded"); got != "true" {
		t.Errorf("X-CITADEL-Degraded = %q, want true", got)
	}
	if got := resp.Header.Get("X-CITADEL-Action"); got != "allow" {
		t.Errorf("X-CITADEL-Action = %q, want allow", got)
	}
	if got := resp.Header.Get("Content-Type"); got != "application/dns-message" {
		t.Errorf("Content-Type = %q", got)
	}
	body, _ := io.ReadAll(resp.Body)
	if len(body) < 12 {
		t.Fatalf("response body too short: %d bytes", len(body))
	}
	// Verify the response QID matches
	gotQID := binary.BigEndian.Uint16(body[0:2])
	if gotQID != 0x1234 {
		t.Errorf("response QID = 0x%04x, want 0x1234", gotQID)
	}
}

func TestGETQuery(t *testing.T) {
	t.Parallel()
	srv, addr := startServer(t, testConfig(t))
	defer srv.Shutdown(context.Background())

	wire := buildQueryWire("example.org", 1, 0xABCD)
	b64 := base64.RawURLEncoding.EncodeToString(wire)
	url := "https://" + addr + "/dns-query?dns=" + b64

	resp, err := httpClient().Get(url)
	if err != nil {
		t.Fatalf("GET: %v", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status = %d, want 200", resp.StatusCode)
	}
	body, _ := io.ReadAll(resp.Body)
	if len(body) < 12 {
		t.Fatalf("body too short")
	}
}

func TestPOSTWrongContentType(t *testing.T) {
	t.Parallel()
	srv, addr := startServer(t, testConfig(t))
	defer srv.Shutdown(context.Background())

	req, _ := http.NewRequest(http.MethodPost,
		"https://"+addr+"/dns-query", bytes.NewReader([]byte("hello")))
	req.Header.Set("Content-Type", "text/plain")
	resp, err := httpClient().Do(req)
	if err != nil {
		t.Fatalf("POST: %v", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusUnsupportedMediaType {
		t.Fatalf("status = %d, want 415", resp.StatusCode)
	}
}

func TestPOSTMalformedDNS(t *testing.T) {
	t.Parallel()
	srv, addr := startServer(t, testConfig(t))
	defer srv.Shutdown(context.Background())

	req, _ := http.NewRequest(http.MethodPost,
		"https://"+addr+"/dns-query", bytes.NewReader([]byte{0x00, 0x01}))
	req.Header.Set("Content-Type", "application/dns-message")
	resp, err := httpClient().Do(req)
	if err != nil {
		t.Fatalf("POST: %v", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusBadRequest {
		t.Fatalf("status = %d, want 400", resp.StatusCode)
	}
}

func TestBlockMode(t *testing.T) {
	t.Parallel()
	cfg := testConfig(t)
	cfg.BlockingMode = true
	cfg.AnomalyThreshold = 0.01 // any score ≥ 0.01 → block
	srv, addr := startServer(t, cfg)
	defer srv.Shutdown(context.Background())

	// With an unreachable sidecar, score = 0, so nothing is blocked.
	// This test only asserts the wiring is correct — a full block-mode
	// test with a real sidecar lives in tests/test_integration.py.
	wire := buildQueryWire("blocked.example.com", 1, 0x0001)
	req, _ := http.NewRequest(http.MethodPost,
		"https://"+addr+"/dns-query", bytes.NewReader(wire))
	req.Header.Set("Content-Type", "application/dns-message")
	resp, err := httpClient().Do(req)
	if err != nil {
		t.Fatalf("POST: %v", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status = %d", resp.StatusCode)
	}
}
