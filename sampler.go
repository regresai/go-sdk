package regresai

import (
	"encoding/json"
	"math/rand"
	"strings"
)

// sampler decides whether an entry should be sampled.
type sampler interface {
	shouldSample(entry Entry, rng *rand.Rand) bool
}

// newSampler creates the appropriate sampler based on config.
func newSampler(cfg Config) sampler {
	switch cfg.SamplingStrategy {
	case "confidence":
		return &confidenceSampler{
			baseRate: cfg.SampleRate,
			alpha:    cfg.ConfidenceAlpha,
			field:    cfg.ConfidenceField,
		}
	case "stratified":
		return &stratifiedSampler{
			baseRate:     cfg.SampleRate,
			strataFields: cfg.StrataFields,
			strata:       make(map[string]*strataCounter),
		}
	case "composite":
		return &compositeSampler{
			confidence: &confidenceSampler{
				baseRate: cfg.SampleRate,
				alpha:    cfg.ConfidenceAlpha,
				field:    cfg.ConfidenceField,
			},
			stratified: &stratifiedSampler{
				baseRate:     cfg.SampleRate,
				strataFields: cfg.StrataFields,
				strata:       make(map[string]*strataCounter),
			},
		}
	default: // "random"
		return &randomSampler{rate: cfg.SampleRate}
	}
}

// --- Random Sampler ---

type randomSampler struct {
	rate float64
}

func (s *randomSampler) shouldSample(_ Entry, rng *rand.Rand) bool {
	return rng.Float64() < s.rate
}

// --- Confidence-Based Sampler ---

type confidenceSampler struct {
	baseRate float64
	alpha    float64
	field    string // JSON path to confidence in output (e.g. "confidence")
}

func (s *confidenceSampler) shouldSample(entry Entry, rng *rand.Rand) bool {
	confidence := 1.0

	// Use explicit confidence score if provided
	if entry.ConfidenceScore != nil {
		confidence = *entry.ConfidenceScore
	} else if s.field != "" {
		// Try to extract from output
		confidence = extractFloat(entry.Output, s.field, 1.0)
	}

	// effective_rate = base_rate × (1 + alpha × (1 - confidence))
	effectiveRate := s.baseRate * (1.0 + s.alpha*(1.0-confidence))
	if effectiveRate > 1.0 {
		effectiveRate = 1.0
	}

	return rng.Float64() < effectiveRate
}

// --- Stratified Sampler ---

type strataCounter struct {
	total   int64
	sampled int64
}

type stratifiedSampler struct {
	baseRate     float64
	strataFields []string
	strata       map[string]*strataCounter
}

func (s *stratifiedSampler) shouldSample(entry Entry, rng *rand.Rand) bool {
	key := s.strataKey(entry)
	counter, ok := s.strata[key]
	if !ok {
		counter = &strataCounter{}
		s.strata[key] = counter
	}
	counter.total++

	// Sample proportionally within each stratum
	if rng.Float64() < s.baseRate {
		counter.sampled++
		return true
	}
	return false
}

func (s *stratifiedSampler) strataKey(entry Entry) string {
	if len(s.strataFields) == 0 {
		return "__default__"
	}

	parts := make([]string, 0, len(s.strataFields))
	for _, field := range s.strataFields {
		val := ""
		if strings.HasPrefix(field, "input.") {
			val = extractString(entry.Input, strings.TrimPrefix(field, "input."))
		} else if strings.HasPrefix(field, "output.") {
			val = extractString(entry.Output, strings.TrimPrefix(field, "output."))
		} else {
			// Check tags
			if entry.Tags != nil {
				val = entry.Tags[field]
			}
			if val == "" && field == "model_version" {
				val = entry.ModelVersion
			}
		}
		parts = append(parts, field+"="+val)
	}
	return strings.Join(parts, "|")
}

// --- Composite Sampler ---
// Uses confidence-based sampling gated by stratified grouping.

type compositeSampler struct {
	confidence *confidenceSampler
	stratified *stratifiedSampler
}

func (s *compositeSampler) shouldSample(entry Entry, rng *rand.Rand) bool {
	// Both must agree to sample
	return s.confidence.shouldSample(entry, rng) || s.stratified.shouldSample(entry, rng)
}

// --- Helpers ---

// extractFloat extracts a float64 from a JSON-encodable value at a simple dotted path.
func extractFloat(v interface{}, path string, defaultVal float64) float64 {
	raw := extractRaw(v, path)
	if raw == nil {
		return defaultVal
	}
	switch val := raw.(type) {
	case float64:
		return val
	case int:
		return float64(val)
	case json.Number:
		f, err := val.Float64()
		if err != nil {
			return defaultVal
		}
		return f
	}
	return defaultVal
}

// extractString extracts a string from a JSON-encodable value at a simple dotted path.
func extractString(v interface{}, path string) string {
	raw := extractRaw(v, path)
	if raw == nil {
		return ""
	}
	switch val := raw.(type) {
	case string:
		return val
	default:
		b, _ := json.Marshal(val)
		return string(b)
	}
}

// extractRaw navigates a simple dotted path (e.g. "foo.bar") through maps.
func extractRaw(v interface{}, path string) interface{} {
	if v == nil || path == "" {
		return v
	}

	// If v isn't already a map, try JSON-encoding then decoding it
	m, ok := toMap(v)
	if !ok {
		return nil
	}

	parts := strings.Split(path, ".")
	current := interface{}(m)

	for _, part := range parts {
		cm, ok := toMap(current)
		if !ok {
			return nil
		}
		current, ok = cm[part]
		if !ok {
			return nil
		}
	}
	return current
}

func toMap(v interface{}) (map[string]interface{}, bool) {
	switch val := v.(type) {
	case map[string]interface{}:
		return val, true
	default:
		// Try JSON round-trip
		b, err := json.Marshal(v)
		if err != nil {
			return nil, false
		}
		var m map[string]interface{}
		if err := json.Unmarshal(b, &m); err != nil {
			return nil, false
		}
		return m, true
	}
}
