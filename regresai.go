// Package regresai provides a Go SDK for Regres.ai spot auditing.
//
// The SDK samples production AI inputs/outputs and sends them to Regres.ai
// for accuracy monitoring and review. Sampling happens client-side to minimize
// overhead — only sampled entries are sent over the network.
//
// Usage:
//
//	client, err := regresai.New(regresai.Config{
//	    APIKey:    os.Getenv("REGRESAI_API_KEY"),
//	    ProjectID: os.Getenv("REGRESAI_PROJECT_ID"),
//	    SampleRate: 0.10,
//	})
//	defer client.Close()
//
//	client.Record(ctx, regresai.Entry{
//	    Input:  input,
//	    Output: result,
//	    ModelVersion: "gpt-4-0125",
//	})
package regresai

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"math/rand"
	"net/http"
	"sync"
	"time"
)

const (
	defaultBaseURL       = "https://app.regres.ai"
	defaultSampleRate    = 0.05
	defaultBatchSize     = 50
	defaultFlushInterval = 5 * time.Second
	defaultMaxRetries    = 3
	defaultRetryBackoff  = 1 * time.Second
	defaultReservoirSize = 10000
	defaultReservoirWindow = 1 * time.Hour
	maxBatchSize         = 100
)

// Config configures the Regres.ai client.
type Config struct {
	// Required
	APIKey    string
	ProjectID string

	// Server
	BaseURL string // default: "https://app.regres.ai"

	// Sampling
	SamplingStrategy string  // "random", "stratified", "confidence", "composite" (default: "random")
	SampleRate       float64 // 0.0 - 1.0 (default: 0.05)
	ConfidenceField  string  // JSON path to confidence score in output
	ConfidenceAlpha  float64 // Boost factor for low-confidence entries (default: 2.0)
	StrataFields     []string
	ReservoirSize    int           // Max entries per window (default: 10000)
	ReservoirWindow  time.Duration // Window for reservoir (default: 1h)

	// Batching
	BatchSize     int           // Entries per batch (default: 50)
	FlushInterval time.Duration // Max wait before flush (default: 5s)

	// Reliability
	MaxRetries   int           // Default: 3
	RetryBackoff time.Duration // Default: 1s (exponential)

	// HTTP client (optional, for testing)
	HTTPClient *http.Client
}

// Entry represents a single AI interaction to audit.
type Entry struct {
	Input           interface{}       // Arbitrary input (will be JSON-encoded)
	Output          interface{}       // Arbitrary output (will be JSON-encoded)
	ModelVersion    string            // e.g. "gpt-4-0125"
	AgentVersion    string            // e.g. "v2.3.1"
	ConfidenceScore *float64          // 0.0 - 1.0
	ExecutionTimeMs int               // Execution time in milliseconds
	SessionID       string            // Correlate multi-turn conversations
	Tags            map[string]string // User-defined key-value pairs
	OccurredAt      time.Time         // When it happened (defaults to time.Now())
	IdempotencyKey  string            // Dedup key (defaults to UUID)
}

// Client is the Regres.ai spot audit SDK client.
type Client struct {
	cfg        Config
	httpClient *http.Client
	sampler    sampler
	reservoir  *reservoir

	mu       sync.Mutex
	buffer   []ingestEntry
	closed   bool
	done     chan struct{}
	wg       sync.WaitGroup
	rng      *rand.Rand
}

// ingestEntry is the wire format for a single entry sent to the API.
type ingestEntry struct {
	ProjectID       string            `json:"project_id"`
	Input           json.RawMessage   `json:"input"`
	Output          json.RawMessage   `json:"output"`
	ModelVersion    *string           `json:"model_version,omitempty"`
	AgentVersion    *string           `json:"agent_version,omitempty"`
	ConfidenceScore *float64          `json:"confidence_score,omitempty"`
	ExecutionTimeMs *int32            `json:"execution_time_ms,omitempty"`
	SessionID       *string           `json:"session_id,omitempty"`
	Tags            map[string]string `json:"tags,omitempty"`
	OccurredAt      *time.Time        `json:"occurred_at,omitempty"`
	IdempotencyKey  *string           `json:"idempotency_key,omitempty"`
	SdkMetadata     map[string]any    `json:"sdk_metadata,omitempty"`
}

// New creates a new Regres.ai client.
func New(cfg Config) (*Client, error) {
	if cfg.APIKey == "" {
		return nil, fmt.Errorf("regresai: APIKey is required")
	}
	if cfg.ProjectID == "" {
		return nil, fmt.Errorf("regresai: ProjectID is required")
	}

	// Apply defaults
	if cfg.BaseURL == "" {
		cfg.BaseURL = defaultBaseURL
	}
	if cfg.SampleRate <= 0 {
		cfg.SampleRate = defaultSampleRate
	}
	if cfg.SampleRate > 1 {
		cfg.SampleRate = 1.0
	}
	if cfg.SamplingStrategy == "" {
		cfg.SamplingStrategy = "random"
	}
	if cfg.ConfidenceAlpha <= 0 {
		cfg.ConfidenceAlpha = 2.0
	}
	if cfg.BatchSize <= 0 {
		cfg.BatchSize = defaultBatchSize
	}
	if cfg.BatchSize > maxBatchSize {
		cfg.BatchSize = maxBatchSize
	}
	if cfg.FlushInterval <= 0 {
		cfg.FlushInterval = defaultFlushInterval
	}
	if cfg.MaxRetries <= 0 {
		cfg.MaxRetries = defaultMaxRetries
	}
	if cfg.RetryBackoff <= 0 {
		cfg.RetryBackoff = defaultRetryBackoff
	}
	if cfg.ReservoirSize <= 0 {
		cfg.ReservoirSize = defaultReservoirSize
	}
	if cfg.ReservoirWindow <= 0 {
		cfg.ReservoirWindow = defaultReservoirWindow
	}

	httpClient := cfg.HTTPClient
	if httpClient == nil {
		httpClient = &http.Client{Timeout: 30 * time.Second}
	}

	c := &Client{
		cfg:        cfg,
		httpClient: httpClient,
		sampler:    newSampler(cfg),
		reservoir:  newReservoir(cfg.ReservoirSize, cfg.ReservoirWindow),
		buffer:     make([]ingestEntry, 0, cfg.BatchSize),
		done:       make(chan struct{}),
		rng:        rand.New(rand.NewSource(time.Now().UnixNano())),
	}

	// Start background flush loop
	c.wg.Add(1)
	go c.flushLoop()

	return c, nil
}

// Record records an AI interaction for spot auditing.
// The entry is sampled according to the configured strategy — most calls
// will return immediately without any network I/O.
func (c *Client) Record(ctx context.Context, entry Entry) error {
	if c.closed {
		return fmt.Errorf("regresai: client is closed")
	}

	// Apply sampling decision
	if !c.sampler.shouldSample(entry, c.rng) {
		return nil
	}

	// Check reservoir capacity
	if !c.reservoir.tryAcquire() {
		return nil
	}

	// Marshal input/output
	inputJSON, err := json.Marshal(entry.Input)
	if err != nil {
		return fmt.Errorf("regresai: failed to marshal input: %w", err)
	}
	outputJSON, err := json.Marshal(entry.Output)
	if err != nil {
		return fmt.Errorf("regresai: failed to marshal output: %w", err)
	}

	// Build wire entry
	ie := ingestEntry{
		ProjectID: c.cfg.ProjectID,
		Input:     inputJSON,
		Output:    outputJSON,
		Tags:      entry.Tags,
		SdkMetadata: map[string]any{
			"sdk":      "go",
			"version":  Version,
			"strategy": c.cfg.SamplingStrategy,
		},
	}

	if entry.ModelVersion != "" {
		ie.ModelVersion = &entry.ModelVersion
	}
	if entry.AgentVersion != "" {
		ie.AgentVersion = &entry.AgentVersion
	}
	if entry.ConfidenceScore != nil {
		ie.ConfidenceScore = entry.ConfidenceScore
	}
	if entry.ExecutionTimeMs > 0 {
		ms := int32(entry.ExecutionTimeMs)
		ie.ExecutionTimeMs = &ms
	}
	if entry.SessionID != "" {
		ie.SessionID = &entry.SessionID
	}
	if !entry.OccurredAt.IsZero() {
		ie.OccurredAt = &entry.OccurredAt
	} else {
		now := time.Now()
		ie.OccurredAt = &now
	}
	if entry.IdempotencyKey != "" {
		ie.IdempotencyKey = &entry.IdempotencyKey
	}

	// Add to buffer
	c.mu.Lock()
	c.buffer = append(c.buffer, ie)
	shouldFlush := len(c.buffer) >= c.cfg.BatchSize
	c.mu.Unlock()

	if shouldFlush {
		go c.flush(context.Background())
	}

	return nil
}

// Flush sends all buffered entries immediately.
func (c *Client) Flush(ctx context.Context) error {
	return c.flush(ctx)
}

// Close flushes remaining entries and releases resources.
func (c *Client) Close() error {
	c.mu.Lock()
	if c.closed {
		c.mu.Unlock()
		return nil
	}
	c.closed = true
	c.mu.Unlock()

	close(c.done)
	c.wg.Wait()

	// Final flush
	return c.flush(context.Background())
}

func (c *Client) flushLoop() {
	defer c.wg.Done()
	ticker := time.NewTicker(c.cfg.FlushInterval)
	defer ticker.Stop()

	for {
		select {
		case <-ticker.C:
			c.flush(context.Background())
		case <-c.done:
			return
		}
	}
}

func (c *Client) flush(ctx context.Context) error {
	c.mu.Lock()
	if len(c.buffer) == 0 {
		c.mu.Unlock()
		return nil
	}
	entries := c.buffer
	c.buffer = make([]ingestEntry, 0, c.cfg.BatchSize)
	c.mu.Unlock()

	// Send in batches of maxBatchSize
	for i := 0; i < len(entries); i += maxBatchSize {
		end := i + maxBatchSize
		if end > len(entries) {
			end = len(entries)
		}
		batch := entries[i:end]
		if err := c.sendBatch(ctx, batch); err != nil {
			// Re-buffer failed entries (best effort)
			c.mu.Lock()
			c.buffer = append(batch, c.buffer...)
			c.mu.Unlock()
			return err
		}
	}
	return nil
}

func (c *Client) sendBatch(ctx context.Context, entries []ingestEntry) error {
	body := struct {
		Entries []ingestEntry `json:"entries"`
	}{Entries: entries}

	payload, err := json.Marshal(body)
	if err != nil {
		return fmt.Errorf("regresai: failed to marshal batch: %w", err)
	}

	url := c.cfg.BaseURL + "/api/v1/audit/ingest/batch"

	var lastErr error
	for attempt := 0; attempt <= c.cfg.MaxRetries; attempt++ {
		if attempt > 0 {
			backoff := c.cfg.RetryBackoff * time.Duration(1<<uint(attempt-1))
			select {
			case <-time.After(backoff):
			case <-ctx.Done():
				return ctx.Err()
			}
		}

		req, err := http.NewRequestWithContext(ctx, http.MethodPost, url, bytes.NewReader(payload))
		if err != nil {
			return fmt.Errorf("regresai: failed to create request: %w", err)
		}
		req.Header.Set("Content-Type", "application/json")
		req.Header.Set("Authorization", "Bearer "+c.cfg.APIKey)
		req.Header.Set("User-Agent", "regresai-go/"+Version)

		resp, err := c.httpClient.Do(req)
		if err != nil {
			lastErr = err
			continue
		}
		resp.Body.Close()

		if resp.StatusCode >= 200 && resp.StatusCode < 300 {
			return nil
		}
		if resp.StatusCode >= 400 && resp.StatusCode < 500 {
			// Client error — don't retry
			return fmt.Errorf("regresai: API returned %d", resp.StatusCode)
		}
		// Server error — retry
		lastErr = fmt.Errorf("regresai: API returned %d", resp.StatusCode)
	}

	return lastErr
}

// Version is the SDK version.
const Version = "0.1.0"
