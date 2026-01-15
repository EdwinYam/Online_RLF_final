# =============================================================================
# Unit Tests for Advanced Online KNN
# =============================================================================

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest
import config
from online_knn_advanced import OnlineKNNAdvanced, create_advanced_knn


class TestOnlineKNNAdvanced:
    """Tests for OnlineKNNAdvanced class."""
    
    def test_init_with_all_enhancements(self):
        """Test initialization with all enhancements enabled."""
        knn = OnlineKNNAdvanced()
        
        assert knn.use_distance_weighting == True
        assert knn.use_time_decay == True
        assert knn.use_hard_negative_mining == True
        assert knn.use_synthetic_augmentation == True
        assert knn.use_drift_detection == True
    
    def test_init_with_selective_enhancements(self):
        """Test initialization with selective enhancements."""
        knn = OnlineKNNAdvanced(
            use_distance_weighting=True,
            use_time_decay=False,
            use_hard_negative_mining=True,
            use_synthetic_augmentation=False,
            use_drift_detection=False
        )
        
        assert knn.use_time_decay == False
        assert knn.use_synthetic_augmentation == False
    
    def test_synthetic_augmentation(self):
        """Test that synthetic samples are created for RLF."""
        knn = OnlineKNNAdvanced(
            delay_window_frc=100,
            use_synthetic_augmentation=True,
            num_synthetic_per_rlf=2
        )
        
        # Add one RLF sample
        embedding = np.random.randn(16)
        knn.queue_sample(embedding, 0)
        
        def rlf_label(t):
            return 1
        
        knn.update(1000, rlf_label)
        
        # Should have 1 real + 2 synthetic = 3
        stats = knn.get_storage_stats()
        assert stats["rlf_samples_real"] == 1
        assert stats["rlf_samples_synthetic"] == 2
    
    def test_hard_negative_mining(self):
        """Test that hard negatives are prioritized."""
        knn = OnlineKNNAdvanced(
            delay_window_frc=100,
            use_hard_negative_mining=True,
            use_synthetic_augmentation=False,
            hard_negative_threshold=0.3,
            max_samples=20
        )
        
        # First, add some RLF samples to create a region
        for i in range(5):
            emb = np.ones(16) + np.random.randn(16) * 0.1
            knn.queue_sample(emb, i * 10)
        
        def rlf_label(t):
            return 1
        
        knn.update(1000, rlf_label)
        
        # Now add normal samples - some near RLF, some far
        for i in range(15):
            if i < 5:
                # Near RLF cluster (hard)
                emb = np.ones(16) * 0.8 + np.random.randn(16) * 0.1
            else:
                # Far from RLF (easy)
                emb = -np.ones(16) + np.random.randn(16) * 0.1
            knn.queue_sample(emb, 1000 + i * 10)
        
        def normal_label(t):
            return 0
        
        knn.update(2000, normal_label)
        
        # Check that hard negatives were detected
        stats = knn.get_storage_stats()
        assert stats["hard_negatives_added"] > 0 or stats["easy_negatives_skipped"] > 0
    
    def test_distance_weighting(self):
        """Test distance-weighted prediction."""
        knn = OnlineKNNAdvanced(
            delay_window_frc=100,
            use_distance_weighting=True,
            use_synthetic_augmentation=False,
            k_neighbors=5
        )
        
        # Add one close RLF and multiple far Normal
        close_rlf = np.zeros(16)
        knn.queue_sample(close_rlf, 0)
        
        for i in range(4):
            far_normal = np.ones(16) * 5 + np.random.randn(16) * 0.1
            knn.queue_sample(far_normal, 10 + i * 10)
        
        def label_fn(t):
            return 1 if t == 0 else 0
        
        knn.update(1000, label_fn)
        
        # Query very close to the RLF sample
        query = np.zeros(16) + np.random.randn(16) * 0.01
        p_rlf_weighted, _, _ = knn.predict(query, 1000)
        
        # With distance weighting, close RLF should dominate despite 4 Normal
        assert p_rlf_weighted > 0.3  # Should be influenced by close neighbor
    
    def test_time_decay(self):
        """Test time decay weighting."""
        knn = OnlineKNNAdvanced(
            delay_window_frc=100,
            use_time_decay=True,
            use_synthetic_augmentation=False,
            time_decay_lambda=0.01,  # Fast decay for testing
            k_neighbors=2
        )
        
        # Add old RLF
        knn.queue_sample(np.zeros(16), 0)
        # Add recent Normal
        knn.queue_sample(np.zeros(16) + 0.01, 900)
        
        def label_fn(t):
            return 1 if t == 0 else 0
        
        knn.update(1000, label_fn)
        
        # Query - with time decay, recent Normal should have more weight
        query = np.zeros(16) + 0.005
        p_rlf, _, _ = knn.predict(query, 1000)
        
        # Recent Normal should have more influence
        assert p_rlf < 0.7  # Should be pulled toward Normal
    
    def test_confidence_estimation(self):
        """Test confidence is high when neighbors agree."""
        knn = OnlineKNNAdvanced(
            delay_window_frc=100,
            use_synthetic_augmentation=False,
            k_neighbors=5
        )
        
        # Add 5 RLF samples close together
        for i in range(5):
            knn.queue_sample(np.zeros(16) + np.random.randn(16) * 0.01, i * 10)
        
        def rlf_label(t):
            return 1
        
        knn.update(1000, rlf_label)
        
        # Query near the cluster - should have high confidence
        query = np.zeros(16)
        p_rlf, pred, confidence = knn.predict(query, 1000)
        
        assert confidence > 0.5  # High confidence when unanimous
    
    def test_drift_detection(self):
        """Test concept drift is detected with bad accuracy."""
        knn = OnlineKNNAdvanced(
            delay_window_frc=100,
            use_drift_detection=True,
            drift_window_size=10,
            drift_accuracy_threshold=0.7,
            use_synthetic_augmentation=False
        )
        
        # Record many incorrect predictions
        for _ in range(15):
            knn.record_prediction_result(predicted=1, actual=0)  # Wrong
        
        # Trigger drift check
        knn._check_drift(current_time_frc=10000)
        
        assert knn.drift_detected == True
        assert knn.stats["drift_events"] >= 1
    
    def test_storage_stats_comprehensive(self):
        """Test comprehensive statistics."""
        knn = OnlineKNNAdvanced(
            delay_window_frc=100,
            use_synthetic_augmentation=True,
            num_synthetic_per_rlf=1
        )
        
        # Add samples
        for i in range(3):
            knn.queue_sample(np.random.randn(16), i * 10)
        
        def rlf_label(t):
            return 1 if t < 20 else 0
        
        knn.update(1000, rlf_label)
        
        stats = knn.get_storage_stats()
        
        assert "rlf_samples_real" in stats
        assert "rlf_samples_synthetic" in stats
        assert "avg_normal_hardness" in stats
        assert "drift_detected" in stats
        assert "synthetic_rlf_added" in stats


class TestCreateAdvancedKNN:
    """Tests for preset factory function."""
    
    def test_balanced_preset(self):
        """Test balanced preset."""
        knn = create_advanced_knn("balanced")
        assert knn.use_distance_weighting == True
        assert knn.use_hard_negative_mining == True
    
    def test_high_recall_preset(self):
        """Test high recall preset."""
        knn = create_advanced_knn("high_recall")
        assert knn.num_synthetic_per_rlf == 3
        assert knn.hard_negative_threshold == 0.2
    
    def test_low_far_preset(self):
        """Test low FAR preset."""
        knn = create_advanced_knn("low_far")
        assert knn.use_synthetic_augmentation == False
        assert knn.k_neighbors == 7
    
    def test_adaptive_preset(self):
        """Test adaptive preset."""
        knn = create_advanced_knn("adaptive")
        assert knn.time_decay_lambda == 0.0005
        assert knn.drift_window_size == 50
    
    def test_preset_with_override(self):
        """Test preset with override."""
        knn = create_advanced_knn("balanced", k_neighbors=10)
        assert knn.k_neighbors == 10
    
    def test_invalid_preset(self):
        """Test invalid preset raises error."""
        with pytest.raises(ValueError):
            create_advanced_knn("invalid_preset")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
