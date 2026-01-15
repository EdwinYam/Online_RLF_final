# =============================================================================
# Unit Tests for Online KNN
# =============================================================================

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest
import config
from online_knn import OnlineKNN, StreamSimulator


class TestOnlineKNN:
    """Tests for OnlineKNN class."""
    
    def test_init(self):
        """Test initialization."""
        knn = OnlineKNN()
        
        assert knn.max_samples == config.MAX_KNN_SAMPLES
        assert knn.k_neighbors == config.K_NEIGHBORS
        assert knn.num_stored_samples == 0
        assert len(knn.pending_queue) == 0
    
    def test_custom_init(self):
        """Test initialization with custom parameters."""
        knn = OnlineKNN(
            max_samples=100,
            k_neighbors=3,
            delay_window_frc=1000,
            rlf_ratio=0.6
        )
        
        assert knn.max_samples == 100
        assert knn.k_neighbors == 3
        assert knn.delay_window_frc == 1000
        assert knn.rlf_ratio == 0.6
        assert knn.max_rlf_samples == 60
        assert knn.max_normal_samples == 40
    
    def test_queue_sample(self):
        """Test queuing samples."""
        knn = OnlineKNN()
        
        embedding = np.random.randn(16)
        timestamp = 1000
        
        knn.queue_sample(embedding, timestamp)
        
        assert len(knn.pending_queue) == 1
        assert knn.num_stored_samples == 0
    
    def test_update_before_delay(self):
        """Test update doesn't move samples before delay."""
        knn = OnlineKNN(delay_window_frc=1000)
        
        embedding = np.random.randn(16)
        timestamp = 1000
        
        knn.queue_sample(embedding, timestamp)
        
        # Update with time less than delay
        def label_fn(t):
            return 1
        
        moved = knn.update(timestamp + 500, label_fn)
        
        assert moved == 0
        assert len(knn.pending_queue) == 1
        assert knn.num_stored_samples == 0
    
    def test_update_after_delay(self):
        """Test update moves samples after delay."""
        knn = OnlineKNN(delay_window_frc=1000)
        
        embedding = np.random.randn(16)
        timestamp = 1000
        
        knn.queue_sample(embedding, timestamp)
        
        # Update with time after delay
        def label_fn(t):
            return 1  # RLF
        
        moved = knn.update(timestamp + 1000, label_fn)
        
        assert moved == 1
        assert len(knn.pending_queue) == 0
        assert knn.num_stored_samples == 1
        assert len(knn.rlf_embeddings) == 1
    
    def test_class_balance(self):
        """Test class-balanced storage."""
        knn = OnlineKNN(max_samples=10, rlf_ratio=0.7, delay_window_frc=100)
        
        # Add 7 RLF samples
        for i in range(7):
            knn.queue_sample(np.random.randn(16), i * 10)
        
        def rlf_label(t):
            return 1
        
        knn.update(1000, rlf_label)
        assert len(knn.rlf_embeddings) == 7
        
        # Try to add more (should trigger reservoir sampling)
        for i in range(10):
            knn.queue_sample(np.random.randn(16), 1000 + i * 10)
        
        knn.update(2000, rlf_label)
        
        # Should not exceed max_rlf_samples
        assert len(knn.rlf_embeddings) == knn.max_rlf_samples
    
    def test_predict_no_samples(self):
        """Test prediction with no samples returns default."""
        knn = OnlineKNN()
        
        p_rlf, pred = knn.predict(np.random.randn(16))
        
        assert p_rlf == 0.5
        assert pred == 0  # Default to Normal
    
    def test_predict_with_samples(self):
        """Test prediction with stored samples."""
        knn = OnlineKNN(delay_window_frc=100, k_neighbors=3)
        
        # Add RLF samples centered at [1, 1, ...]
        for i in range(5):
            emb = np.ones(16) + np.random.randn(16) * 0.1
            knn.queue_sample(emb, i * 10)
        
        def rlf_label(t):
            return 1
        
        knn.update(1000, rlf_label)
        
        # Add Normal samples centered at [-1, -1, ...]
        for i in range(5):
            emb = -np.ones(16) + np.random.randn(16) * 0.1
            knn.queue_sample(emb, 1000 + i * 10)
        
        def normal_label(t):
            return 0
        
        knn.update(2000, normal_label)
        
        # Query near RLF cluster
        p_rlf, pred = knn.predict(np.ones(16))
        assert p_rlf > 0.5
        assert pred == 1
        
        # Query near Normal cluster
        p_rlf, pred = knn.predict(-np.ones(16))
        assert p_rlf < 0.5
        assert pred == 0
    
    def test_predict_batch(self):
        """Test batch prediction."""
        knn = OnlineKNN(delay_window_frc=100, k_neighbors=3)
        
        # Add some samples
        for i in range(10):
            knn.queue_sample(np.random.randn(16), i * 10)
        
        def label_fn(t):
            return 1 if t < 50 else 0
        
        knn.update(1000, label_fn)
        
        # Batch predict
        query = np.random.randn(5, 16)
        probs, preds = knn.predict_batch(query)
        
        assert probs.shape == (5,)
        assert preds.shape == (5,)
    
    def test_storage_stats(self):
        """Test storage statistics."""
        knn = OnlineKNN(delay_window_frc=100)
        
        for i in range(5):
            knn.queue_sample(np.random.randn(16), i * 10)
        
        def label_fn(t):
            return 1 if t < 30 else 0
        
        knn.update(1000, label_fn)
        
        stats = knn.get_storage_stats()
        
        assert stats["total_samples"] == 5
        assert stats["rlf_samples"] == 3
        assert stats["normal_samples"] == 2
        assert stats["pending_samples"] == 0
    
    def test_clear(self):
        """Test clearing storage."""
        knn = OnlineKNN(delay_window_frc=100)
        
        for i in range(5):
            knn.queue_sample(np.random.randn(16), i * 10)
        
        def label_fn(t):
            return 1
        
        knn.update(1000, label_fn)
        
        knn.clear()
        
        assert knn.num_stored_samples == 0
        assert len(knn.pending_queue) == 0
        assert knn.total_rlf_seen == 0


class TestStreamSimulator:
    """Tests for StreamSimulator class."""
    
    def test_step(self):
        """Test stepping through stream."""
        n_samples = 10
        embeddings = np.random.randn(n_samples, 16)
        timestamps = np.arange(n_samples) * 100
        labels = np.array([1 if i < 3 else 0 for i in range(n_samples)])
        
        stream = StreamSimulator(embeddings, timestamps, labels)
        
        for i in range(n_samples):
            result = stream.step()
            assert result is not None
            emb, ts, label = result
            
            np.testing.assert_array_equal(emb, embeddings[i])
            assert ts == timestamps[i]
            assert label == labels[i]
        
        # Stream should be exhausted
        assert stream.step() is None
    
    def test_reset(self):
        """Test resetting stream."""
        n_samples = 5
        embeddings = np.random.randn(n_samples, 16)
        timestamps = np.arange(n_samples) * 100
        labels = np.ones(n_samples)
        
        stream = StreamSimulator(embeddings, timestamps, labels)
        
        # Exhaust stream
        for _ in range(n_samples):
            stream.step()
        
        assert stream.step() is None
        
        # Reset and try again
        stream.reset()
        result = stream.step()
        assert result is not None
    
    def test_get_label_at_time(self):
        """Test getting label at specific time."""
        n_samples = 5
        embeddings = np.random.randn(n_samples, 16)
        timestamps = np.array([100, 200, 300, 400, 500])
        labels = np.array([1, 0, 1, 0, 1])
        
        stream = StreamSimulator(
            embeddings, timestamps, labels,
            delay_window_frc=50
        )
        
        # Before delay
        assert stream.get_label_at_time(100, 140) is None
        
        # After delay
        assert stream.get_label_at_time(100, 160) == 1
        assert stream.get_label_at_time(200, 260) == 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
