// Package server implements the RFC 8484 DoH server.
//
// Each HTTP request runs through a fixed pipeline:
//
//     Parse DNS wire → score via sidecar → build response → return
//
// The server is stateless (except for a request counter used in /health)
// and safe for horizontal scaling.
package server

import (
	"context"
	"crypto/ecdsa"
	"crypto/elliptic"
	"crypto/rand"
	"crypto/tls"
	"crypto/x509"
	"crypto/x509/pkix"
	"encoding/base64"
	"encoding/pem"
	"fmt"
	"io"
	"log/slog"
	"math/big"
	"net"
	"net/http"
	"strings"
	"sync/atomic"
	"time"

	"github.com/citadel-doh/citadel-doh/internal/detector"
	"github.com/citadel-doh/citadel-doh/internal/parser"
)

// Config configures the server.
type Config struct {
	Host             string
	Port             int
	Path             string
	TLS              TLSConfig
	Detector         *detector.Client
	BlockingMode     bool
	AnomalyThreshold float64
	Logger           *slog.Logger
}

// TLSConfig is duplicated from the config package to avoid a circular
// import (config → server is fine, but server should not import config
// when its only use is for the TLS field). This mirrors config.TLSConfig.
type TLSConfig struct {
	CertPath     string
	KeyPath      string
	AutoGenerate bool
}

// Server wraps *http.Server with the DoH handler.
type Server struct {
	cfg      Config
	http     *http.Server
	start    time.Time
	requests atomic.Uint64
}

// New constructs a Server. The HTTP server is configured but not
// started; call Serve(listener) to start it.
func New(cfg Config) (*Server, error) {
	if cfg.Path == "" {
		cfg.Path = "/dns-query"
	}
	if cfg.Detector == nil {
		return nil, fmt.Errorf("Detector is required")
	}
	if cfg.Logger == nil {
		cfg.Logger = slog.Default()
	}
	if cfg.AnomalyThreshold == 0 {
		cfg.AnomalyThreshold = 0.5
	}

	tlsCfg, err := buildTLS(cfg.TLS)
	if err != nil {
		return nil, fmt.Errorf("TLS setup: %w", err)
	}

	mux := http.NewServeMux()
	s := &Server{cfg: cfg, start: time.Now()}
	mux.HandleFunc("POST "+cfg.Path, s.handlePOST)
	mux.HandleFunc("GET "+cfg.Path, s.handleGET)
	mux.HandleFunc("GET /health", s.handleHealth)

	httpSrv := &http.Server{
		Addr:              fmt.Sprintf("%s:%d", cfg.Host, cfg.Port),
		Handler:           mux,
		TLSConfig:         tlsCfg,
		ReadHeaderTimeout: 5 * time.Second,
		ReadTimeout:       10 * time.Second,
		WriteTimeout:      10 * time.Second,
		IdleTimeout:       60 * time.Second,
		MaxHeaderBytes:    1 << 14, // 16 KB — DoH headers are tiny
	}
	s.http = httpSrv
	return s, nil
}

// Addr returns the configured host:port string.
func (s *Server) Addr() string { return s.http.Addr }

// Serve starts serving on the listener. Always use TLS.
func (s *Server) Serve(ln net.Listener) error {
	tlsLn := tls.NewListener(ln, s.http.TLSConfig)
	err := s.http.Serve(tlsLn)
	if err == http.ErrServerClosed {
		return nil
	}
	return err
}

// Shutdown gracefully stops the server.
func (s *Server) Shutdown(ctx context.Context) error {
	return s.http.Shutdown(ctx)
}

// --- handlers --------------------------------------------------------------

func (s *Server) handlePOST(w http.ResponseWriter, r *http.Request) {
	// Content-Type must be application/dns-message per RFC 8484 §4.1
	ct := r.Header.Get("Content-Type")
	if ct != "application/dns-message" {
		http.Error(w, "unsupported Content-Type", http.StatusUnsupportedMediaType)
		return
	}
	body, err := io.ReadAll(io.LimitReader(r.Body, 65536))
	if err != nil {
		http.Error(w, "read body", http.StatusBadRequest)
		return
	}
	s.process(w, r, body)
}

func (s *Server) handleGET(w http.ResponseWriter, r *http.Request) {
	b64 := r.URL.Query().Get("dns")
	if b64 == "" {
		http.Error(w, "missing ?dns=", http.StatusBadRequest)
		return
	}
	// Base64url without padding, per RFC 8484 §4.1
	raw, err := base64.RawURLEncoding.DecodeString(b64)
	if err != nil {
		http.Error(w, "invalid base64url", http.StatusBadRequest)
		return
	}
	s.process(w, r, raw)
}

func (s *Server) process(w http.ResponseWriter, r *http.Request, query []byte) {
	s.requests.Add(1)

	q, code := parser.Parse(query)
	if code != parser.OK {
		s.cfg.Logger.Warn("parse failed",
			"code", int(code), "err", code.Error(),
			"remote", r.RemoteAddr)
		http.Error(w, "malformed DNS query: "+code.Error(), http.StatusBadRequest)
		return
	}
	q.QName = strings.ToLower(q.QName) // canonicalise for detection

	// Score (non-blocking; sidecar failure → degraded zero)
	ctx, cancel := context.WithTimeout(r.Context(), 200*time.Millisecond)
	defer cancel()
	score, degraded, err := s.score(ctx, q.QName)
	if err != nil {
		// Score returned an error only when AllowDegraded=false;
		// our default is AllowDegraded=true, so this branch is
		// only reachable if the operator overrode it.
		s.cfg.Logger.Error("detection failed", "qname", q.QName, "err", err)
		http.Error(w, "detection error", http.StatusInternalServerError)
		return
	}

	isMalicious := score >= s.cfg.AnomalyThreshold
	action := "allow"
	if isMalicious && s.cfg.BlockingMode {
		action = "block"
	}

	// Build a minimal A-record response
	answerIP := net.ParseIP("192.0.2.1").To4()
	if action == "block" {
		answerIP = nil // NXDOMAIN → no answer
	}
	wire := buildResponse(q, answerIP, 300, action == "block")

	w.Header().Set("Content-Type", "application/dns-message")
	w.Header().Set("X-CITADEL-Score", fmt.Sprintf("%.4f", score))
	w.Header().Set("X-CITADEL-Action", action)
	w.Header().Set("X-CITADEL-Degraded", fmt.Sprintf("%t", degraded))
	w.Header().Set("Content-Length", fmt.Sprintf("%d", len(wire)))
	w.WriteHeader(http.StatusOK)
	_, _ = w.Write(wire)

	s.cfg.Logger.Debug("query",
		"qname", q.QName,
		"qtype", q.QType,
		"score", score,
		"action", action,
		"degraded", degraded,
		"bytes", len(wire))
}

func (s *Server) score(ctx context.Context, qname string) (float64, bool, error) {
	resp, err := s.cfg.Detector.Detect(ctx, qname)
	if err != nil {
		return 0.0, false, err
	}
	return resp.Score, resp.Degraded, nil
}

func (s *Server) handleHealth(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(http.StatusOK)
	fmt.Fprintf(w,
		`{"status":"ok","uptime_s":%.1f,"requests":%d}`+"\n",
		time.Since(s.start).Seconds(), s.requests.Load())
}

// --- DNS response builder --------------------------------------------------

// buildResponse constructs a minimal DNS response: same ID and flags
// as the query, one A record (or zero if nxdomain). The wire format
// is hand-built because we don't need a full encoder — the query
// contains only qname+qtype+qclass, and we hard-code the answer's
// structure.
func buildResponse(q parser.Query, answerIP net.IP, ttl uint32, nxdomain bool) []byte {
	// Response header: same ID as query
	// flags: QR=1 AA=1 RA=1 RD=query.RD RCODE=0 (NOERROR) or 3 (NXDOMAIN)
	flags := uint16(0x8000 | 0x0400 | 0x0080)
	if q.Flags&0x0100 != 0 { // copy RD bit
		flags |= 0x0100
	}
	rcode := uint16(0)
	if nxdomain {
		rcode = 3
		flags |= rcode
	}

	// Encode qname back to wire format
	qnameWire := encodeName(q.QName)

	// Question section
	question := append(qnameWire,
		byte(q.QType>>8), byte(q.QType),
		byte(q.QClass>>8), byte(q.QClass),
	)

	// Answer section
	var answer []byte
	ancount := uint16(0)
	if answerIP != nil {
		ancount = 1
		answer = append(answer, qnameWire...)
		answer = append(answer,
			0x00, 0x01, // A
			0x00, 0x01, // IN
			byte(ttl>>24), byte(ttl>>16), byte(ttl>>8), byte(ttl),
			0x00, 0x04, // RDLENGTH=4
		)
		answer = append(answer, answerIP...)
	}

	// Header
	var out []byte
	out = append(out,
		byte(q.QID>>8), byte(q.QID),
		byte(flags>>8), byte(flags),
		0x00, 0x01, // QDCOUNT=1
		byte(ancount>>8), byte(ancount),
		0x00, 0x00, // NSCOUNT
		0x00, 0x00, // ARCOUNT
	)
	out = append(out, question...)
	out = append(out, answer...)
	return out
}

// encodeName converts a dotted name to wire format.
func encodeName(name string) []byte {
	var out []byte
	for _, label := range strings.Split(name, ".") {
		if len(label) == 0 {
			continue
		}
		out = append(out, byte(len(label)))
		out = append(out, []byte(label)...)
	}
	out = append(out, 0x00)
	return out
}

// --- TLS -------------------------------------------------------------------

func buildTLS(cfg TLSConfig) (*tls.Config, error) {
	if cfg.CertPath != "" && cfg.KeyPath != "" {
		cert, err := tls.LoadX509KeyPair(cfg.CertPath, cfg.KeyPath)
		if err != nil {
			return nil, fmt.Errorf("load cert/key: %w", err)
		}
		return &tls.Config{
			Certificates: []tls.Certificate{cert},
			MinVersion:   tls.VersionTLS13,
		}, nil
	}
	if cfg.AutoGenerate {
		cert, err := generateSelfSigned()
		if err != nil {
			return nil, fmt.Errorf("generate self-signed: %w", err)
		}
		return &tls.Config{
			Certificates: []tls.Certificate{cert},
			MinVersion:   tls.VersionTLS13,
		}, nil
	}
	return nil, fmt.Errorf("no cert/key and AutoGenerate is false")
}

func generateSelfSigned() (tls.Certificate, error) {
	priv, err := ecdsa.GenerateKey(elliptic.P256(), rand.Reader)
	if err != nil {
		return tls.Certificate{}, err
	}
	tmpl := &x509.Certificate{
		SerialNumber: big.NewInt(1),
		Subject:      pkix.Name{CommonName: "localhost"},
		DNSNames:     []string{"localhost", "127.0.0.1"},
		NotBefore:    time.Now().Add(-time.Hour),
		NotAfter:     time.Now().Add(365 * 24 * time.Hour),
		KeyUsage:     x509.KeyUsageDigitalSignature | x509.KeyUsageCertSign,
		ExtKeyUsage:  []x509.ExtKeyUsage{x509.ExtKeyUsageServerAuth},
		BasicConstraintsValid: true,
		IsCA:                  false,
	}
	der, err := x509.CreateCertificate(rand.Reader, tmpl, tmpl, &priv.PublicKey, priv)
	if err != nil {
		return tls.Certificate{}, err
	}
	certPEM := pem.EncodeToMemory(&pem.Block{Type: "CERTIFICATE", Bytes: der})
	privDER, err := x509.MarshalECPrivateKey(priv)
	if err != nil {
		return tls.Certificate{}, err
	}
	keyPEM := pem.EncodeToMemory(&pem.Block{Type: "EC PRIVATE KEY", Bytes: privDER})
	return tls.X509KeyPair(certPEM, keyPEM)
}
