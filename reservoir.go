package regresai

import (
	"sync"
	"time"
)

// reservoir implements a fixed-size rate limiter per time window.
// It guarantees at most N samples per window regardless of traffic spikes.
type reservoir struct {
	maxSize int
	window  time.Duration

	mu          sync.Mutex
	count       int
	windowStart time.Time
}

func newReservoir(maxSize int, window time.Duration) *reservoir {
	return &reservoir{
		maxSize:     maxSize,
		window:      window,
		windowStart: time.Now(),
	}
}

// tryAcquire returns true if the reservoir has capacity in the current window.
func (r *reservoir) tryAcquire() bool {
	r.mu.Lock()
	defer r.mu.Unlock()

	now := time.Now()

	// Reset window if expired
	if now.Sub(r.windowStart) >= r.window {
		r.count = 0
		r.windowStart = now
	}

	if r.count >= r.maxSize {
		return false
	}

	r.count++
	return true
}

// remaining returns how many slots are left in the current window.
func (r *reservoir) remaining() int {
	r.mu.Lock()
	defer r.mu.Unlock()

	now := time.Now()
	if now.Sub(r.windowStart) >= r.window {
		return r.maxSize
	}
	rem := r.maxSize - r.count
	if rem < 0 {
		return 0
	}
	return rem
}
