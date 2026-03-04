package regresai

import (
	"context"
	"encoding/json"
	"math/rand"
	"net/http"
	"net/http/httptest"
	"sync/atomic"
	"testing"
	"time"
)

func TestNew_Validation(t *testing.T) {
	_, err := New(Config{})
	if err == nil {
		t.Fatal("expected error for empty config")
	}

	_, err = New(Config{APIKey: "test"})
	if err == nil {
		t.Fatal("expected error for missing ProjectID")
	}

	client, err := New(Config{APIKey: "test", ProjectID: "proj-123"})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	client.Close()
}

func TestRecord_Sampling(t *testing.T) {
	var received int64

	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body struct {
			Entries []json.RawMessage `json:"entries"`
		}
		json.NewDecoder(r.Body).Decode(&body)
		atomic.AddInt64(&received, int64(len(body.Entries)))
		w.WriteHeader(http.StatusOK)
		json.NewEncoder(w).Encode(map[string]int{"accepted": len(body.Entries)})
	}))
	defer server.Close()

	client, err := New(Config{
		APIKey:        "test-key",
		ProjectID:     "proj-123",
		BaseURL:       server.URL,
		SampleRate:    1.0, // 100% sampling for test
		BatchSize:     10,
		FlushInterval: 100 * time.Millisecond,
		HTTPClient:    server.Client(),
	})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	for i := 0; i < 5; i++ {
		err := client.Record(context.Background(), Entry{
			Input:        map[string]string{"query": "test"},
			Output:       map[string]string{"answer": "result"},
			ModelVersion: "gpt-4",
		})
		if err != nil {
			t.Fatalf("unexpected error on record: %v", err)
		}
	}

	client.Close()

	if atomic.LoadInt64(&received) != 5 {
		t.Errorf("expected 5 entries, got %d", atomic.LoadInt64(&received))
	}
}

func TestRecord_ZeroSampling(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		t.Fatal("should not have received any requests with 0% sampling")
	}))
	defer server.Close()

	client, err := New(Config{
		APIKey:     "test-key",
		ProjectID:  "proj-123",
		BaseURL:    server.URL,
		SampleRate: 0.0001,
		HTTPClient: server.Client(),
	})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	// Override sampler to never sample
	client.sampler = &randomSampler{rate: 0}

	for i := 0; i < 100; i++ {
		client.Record(context.Background(), Entry{
			Input:  "test",
			Output: "result",
		})
	}

	client.Close()
}

func TestReservoir(t *testing.T) {
	r := newReservoir(5, 1*time.Second)

	for i := 0; i < 5; i++ {
		if !r.tryAcquire() {
			t.Fatalf("expected acquire to succeed at %d", i)
		}
	}

	if r.tryAcquire() {
		t.Fatal("expected acquire to fail after capacity reached")
	}

	if r.remaining() != 0 {
		t.Fatalf("expected 0 remaining, got %d", r.remaining())
	}
}

func TestConfidenceSampler(t *testing.T) {
	s := &confidenceSampler{
		baseRate: 0.05,
		alpha:    2.0,
	}

	lowConf := 0.0
	highConf := 1.0

	lowEntry := Entry{ConfidenceScore: &lowConf}
	highEntry := Entry{ConfidenceScore: &highConf}

	lowSampled := 0
	highSampled := 0
	n := 100000

	for i := 0; i < n; i++ {
		rng := rand.New(rand.NewSource(int64(i * 7919)))
		if s.shouldSample(lowEntry, rng) {
			lowSampled++
		}
		rng2 := rand.New(rand.NewSource(int64(i * 7919)))
		if s.shouldSample(highEntry, rng2) {
			highSampled++
		}
	}

	lowRate := float64(lowSampled) / float64(n)
	highRate := float64(highSampled) / float64(n)

	// Low confidence should have ~3x higher sample rate than high confidence
	if lowRate < highRate*2 {
		t.Errorf("expected low confidence rate (%.4f) to be at least 2x high confidence rate (%.4f)", lowRate, highRate)
	}
}
