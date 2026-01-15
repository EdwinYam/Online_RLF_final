# =============================================================================
# Advanced Online KNN with Enhanced Techniques for RLF Prediction
# =============================================================================
# Implements:
# 1. Inverse Distance Weighting - Closer neighbors vote stronger
# 2. Hard Negative Sampling - Store confusing normal samples, not easy ones
# 3. Time-Decay Weighting - Recent samples matter more
# 4. Synthetic Jitter Augmentation - SMOTE-like minority oversampling
# 5. Concept Drift Detection - Adapt to distribution changes
# 6. Uncertainty Estimation - Confidence in predictions
# =============================================================================

import numpy as np
from collections import deque
from typing import Callable, Optional, Tuple, List, Dict
import config


class OnlineKNNAdvanced:
    """
    Advanced Online KNN with multiple enhancement techniques.
    
    Enhancements over basic OnlineKNN:
    1. Distance-weighted voting (not just count)
    2. Hard negative mining (store confusing samples)
    3. Time-decay weighting (recent samples matter more)
    4. Synthetic augmentation for RLF (SMOTE-like)
    5. Concept drift detection
    """
    
    def __init__(
        self,
        max_samples: int = config.MAX_KNN_SAMPLES,
        k_neighbors: int = config.K_NEIGHBORS,
        delay_window_frc: int = config.DELAY_WINDOW_FRC,
        rlf_ratio: float = config.RLF_STORAGE_RATIO,
        # Enhancement parameters
        use_distance_weighting: bool = True,
        use_time_decay: bool = True,
        use_hard_negative_mining: bool = True,
        use_synthetic_augmentation: bool = True,
        use_drift_detection: bool = True,
        # Hyperparameters
        hard_negative_threshold: float = 0.3,
        easy_sample_keep_prob: float = 0.05,
        time_decay_lambda: float = 0.0001,
        synthetic_noise_std: float = 0.01,
        num_synthetic_per_rlf: int = 2,
        drift_window_size: int = 100,
        drift_accuracy_threshold: float = 0.6,
    ):
        self.max_samples = max_samples
        self.k_neighbors = k_neighbors
        self.delay_window_frc = delay_window_frc
        self.rlf_ratio = rlf_ratio
        
        # Enhancement flags
        self.use_distance_weighting = use_distance_weighting
        self.use_time_decay = use_time_decay
        self.use_hard_negative_mining = use_hard_negative_mining
        self.use_synthetic_augmentation = use_synthetic_augmentation
        self.use_drift_detection = use_drift_detection
        
        # Enhancement hyperparameters
        self.hard_negative_threshold = hard_negative_threshold
        self.easy_sample_keep_prob = easy_sample_keep_prob
        self.time_decay_lambda = time_decay_lambda
        self.synthetic_noise_std = synthetic_noise_std
        self.num_synthetic_per_rlf = num_synthetic_per_rlf
        self.drift_window_size = drift_window_size
        self.drift_accuracy_threshold = drift_accuracy_threshold
        
        # Pending queue
        self.pending_queue: deque = deque()
        
        # Storage: now includes timestamps
        self.rlf_embeddings: List[np.ndarray] = []
        self.rlf_timestamps: List[int] = []
        self.rlf_is_synthetic: List[bool] = []  # Track real vs synthetic
        
        self.normal_embeddings: List[np.ndarray] = []
        self.normal_timestamps: List[int] = []
        self.normal_hardness: List[float] = []  # Track hardness score
        
        # Counters
        self.total_rlf_seen = 0
        self.total_normal_seen = 0
        
        # Drift detection
        self.recent_predictions: deque = deque(maxlen=drift_window_size)
        self.drift_detected = False
        self.last_drift_time = 0
        
        # Statistics
        self.stats = {
            "hard_negatives_added": 0,
            "easy_negatives_skipped": 0,
            "synthetic_rlf_added": 0,
            "drift_events": 0,
        }
    
    @property
    def max_rlf_samples(self) -> int:
        """Account for synthetic samples in RLF budget."""
        base = int(self.max_samples * self.rlf_ratio)
        if self.use_synthetic_augmentation:
            # Reserve space for synthetics
            return base // (1 + self.num_synthetic_per_rlf)
        return base
    
    @property
    def max_normal_samples(self) -> int:
        return self.max_samples - int(self.max_samples * self.rlf_ratio)
    
    @property
    def num_stored_samples(self) -> int:
        return len(self.rlf_embeddings) + len(self.normal_embeddings)
    
    def queue_sample(self, embedding: np.ndarray, timestamp_frc: int) -> None:
        """Add sample to pending queue."""
        self.pending_queue.append((embedding.copy(), timestamp_frc))
    
    def update(
        self,
        current_time_frc: int,
        label_fn: Callable[[int], Optional[int]]
    ) -> int:
        """Process pending queue and move eligible samples to storage."""
        moved_count = 0
        
        while self.pending_queue:
            embedding, sample_time = self.pending_queue[0]
            
            if current_time_frc - sample_time < self.delay_window_frc:
                break
            
            self.pending_queue.popleft()
            
            label = label_fn(sample_time)
            if label is None:
                continue
            
            if label == 1:  # RLF
                self._add_rlf_sample(embedding, sample_time)
            else:  # Normal
                self._add_normal_sample(embedding, sample_time, current_time_frc)
            
            moved_count += 1
        
        # Check for concept drift
        if self.use_drift_detection:
            self._check_drift(current_time_frc)
        
        return moved_count
    
    def _add_rlf_sample(self, embedding: np.ndarray, timestamp: int) -> None:
        """Add RLF sample with optional synthetic augmentation."""
        self.total_rlf_seen += 1
        
        # Add the real sample
        self._store_rlf(embedding, timestamp, is_synthetic=False)
        
        # Synthetic augmentation (SMOTE-like)
        if self.use_synthetic_augmentation:
            for _ in range(self.num_synthetic_per_rlf):
                noise = np.random.normal(0, self.synthetic_noise_std, embedding.shape)
                synthetic_embedding = embedding + noise
                # Renormalize if embeddings are L2 normalized
                synthetic_embedding = synthetic_embedding / (
                    np.linalg.norm(synthetic_embedding) + 1e-8
                )
                self._store_rlf(synthetic_embedding, timestamp, is_synthetic=True)
                self.stats["synthetic_rlf_added"] += 1
    
    def _store_rlf(
        self, 
        embedding: np.ndarray, 
        timestamp: int, 
        is_synthetic: bool
    ) -> None:
        """Store RLF sample with reservoir sampling."""
        total_rlf_slots = int(self.max_samples * self.rlf_ratio)
        
        if len(self.rlf_embeddings) < total_rlf_slots:
            self.rlf_embeddings.append(embedding)
            self.rlf_timestamps.append(timestamp)
            self.rlf_is_synthetic.append(is_synthetic)
        else:
            # Reservoir sampling - prefer replacing synthetic with real
            if not is_synthetic:
                # Try to replace a synthetic sample first
                synthetic_indices = [
                    i for i, s in enumerate(self.rlf_is_synthetic) if s
                ]
                if synthetic_indices:
                    replace_idx = np.random.choice(synthetic_indices)
                else:
                    replace_idx = np.random.randint(0, len(self.rlf_embeddings))
            else:
                # Synthetic can only replace synthetic
                synthetic_indices = [
                    i for i, s in enumerate(self.rlf_is_synthetic) if s
                ]
                if synthetic_indices:
                    replace_idx = np.random.choice(synthetic_indices)
                else:
                    return  # Don't replace real with synthetic
            
            self.rlf_embeddings[replace_idx] = embedding
            self.rlf_timestamps[replace_idx] = timestamp
            self.rlf_is_synthetic[replace_idx] = is_synthetic
    
    def _add_normal_sample(
        self, 
        embedding: np.ndarray, 
        timestamp: int,
        current_time: int
    ) -> None:
        """Add normal sample with hard negative mining."""
        self.total_normal_seen += 1
        
        # If storage not full, just add
        if len(self.normal_embeddings) < self.max_normal_samples:
            self.normal_embeddings.append(embedding)
            self.normal_timestamps.append(timestamp)
            self.normal_hardness.append(0.0)  # Unknown hardness initially
            return
        
        # Hard Negative Mining
        if self.use_hard_negative_mining and self.num_stored_samples > 0:
            # Predict what model thinks of this known-Normal sample
            p_rlf, _, confidence = self.predict(embedding, current_time)
            
            if p_rlf > self.hard_negative_threshold:
                # Hard negative: model confused, thinks it's RLF but it's Normal
                # VERY valuable sample - must store
                self._replace_easiest_normal(embedding, timestamp, hardness=p_rlf)
                self.stats["hard_negatives_added"] += 1
            elif np.random.random() < self.easy_sample_keep_prob:
                # Easy sample: small chance to keep (maintain distribution)
                replace_idx = np.random.randint(0, self.max_normal_samples)
                self.normal_embeddings[replace_idx] = embedding
                self.normal_timestamps[replace_idx] = timestamp
                self.normal_hardness[replace_idx] = p_rlf
            else:
                self.stats["easy_negatives_skipped"] += 1
        else:
            # Standard reservoir sampling
            replace_idx = np.random.randint(0, self.total_normal_seen)
            if replace_idx < self.max_normal_samples:
                self.normal_embeddings[replace_idx] = embedding
                self.normal_timestamps[replace_idx] = timestamp
                self.normal_hardness[replace_idx] = 0.0
    
    def _replace_easiest_normal(
        self, 
        embedding: np.ndarray, 
        timestamp: int, 
        hardness: float
    ) -> None:
        """Replace the easiest (lowest hardness) normal sample."""
        if not self.normal_hardness:
            return
        
        # Find the easiest sample (lowest hardness score)
        easiest_idx = np.argmin(self.normal_hardness)
        
        # Only replace if new sample is harder
        if hardness > self.normal_hardness[easiest_idx]:
            self.normal_embeddings[easiest_idx] = embedding
            self.normal_timestamps[easiest_idx] = timestamp
            self.normal_hardness[easiest_idx] = hardness
    
    def predict(
        self, 
        embedding: np.ndarray, 
        current_time_frc: int = None
    ) -> Tuple[float, int, float]:
        """
        Predict RLF probability with advanced techniques.
        
        Returns:
            Tuple of (P(RLF), predicted_class, confidence)
        """
        if self.num_stored_samples == 0:
            return 0.5, 0, 0.0
        
        # Combine all embeddings
        all_embeddings = np.array(self.rlf_embeddings + self.normal_embeddings)
        all_labels = np.array([1] * len(self.rlf_embeddings) + 
                              [0] * len(self.normal_embeddings))
        all_timestamps = np.array(self.rlf_timestamps + self.normal_timestamps)
        
        # Compute distances
        dists = np.linalg.norm(all_embeddings - embedding, axis=1)
        
        # Get k nearest neighbors
        k = min(self.k_neighbors, len(dists))
        nearest_indices = np.argpartition(dists, k-1)[:k]
        
        k_dists = dists[nearest_indices]
        k_labels = all_labels[nearest_indices]
        k_timestamps = all_timestamps[nearest_indices]
        
        # === Enhancement 1: Distance Weighting ===
        if self.use_distance_weighting:
            dist_weights = 1.0 / (k_dists + 1e-6)
        else:
            dist_weights = np.ones_like(k_dists)
        
        # === Enhancement 2: Time Decay Weighting ===
        if self.use_time_decay and current_time_frc is not None:
            ages = current_time_frc - k_timestamps
            ages = np.maximum(ages, 0)  # Handle edge cases
            time_weights = np.exp(-self.time_decay_lambda * ages)
        else:
            time_weights = np.ones_like(k_dists)
        
        # Combine weights
        final_weights = dist_weights * time_weights
        
        # Weighted probability
        total_weight = np.sum(final_weights)
        rlf_weight = np.sum(final_weights[k_labels == 1])
        
        p_rlf = rlf_weight / (total_weight + 1e-8)
        
        # === Enhancement 3: Confidence Estimation ===
        # Confidence based on:
        # - Weight concentration (are neighbors unanimous?)
        # - Distance to nearest neighbor (closer = more confident)
        weight_entropy = self._compute_weight_entropy(final_weights, k_labels)
        distance_confidence = 1.0 / (1.0 + np.min(k_dists))
        confidence = (1.0 - weight_entropy) * distance_confidence
        
        predicted_class = 1 if p_rlf > 0.5 else 0
        
        return p_rlf, predicted_class, confidence
    
    def _compute_weight_entropy(
        self, 
        weights: np.ndarray, 
        labels: np.ndarray
    ) -> float:
        """Compute entropy of weighted label distribution."""
        total = np.sum(weights)
        if total < 1e-8:
            return 1.0
        
        p_rlf = np.sum(weights[labels == 1]) / total
        p_normal = 1.0 - p_rlf
        
        # Binary entropy
        entropy = 0.0
        if p_rlf > 1e-8:
            entropy -= p_rlf * np.log2(p_rlf + 1e-8)
        if p_normal > 1e-8:
            entropy -= p_normal * np.log2(p_normal + 1e-8)
        
        return entropy  # 0 = unanimous, 1 = maximum uncertainty
    
    def _check_drift(self, current_time_frc: int) -> None:
        """Check for concept drift using recent prediction accuracy."""
        if len(self.recent_predictions) < self.drift_window_size:
            return
        
        # Compute recent accuracy
        correct = sum(1 for pred, true in self.recent_predictions if pred == true)
        accuracy = correct / len(self.recent_predictions)
        
        if accuracy < self.drift_accuracy_threshold:
            if not self.drift_detected:
                self.drift_detected = True
                self.last_drift_time = current_time_frc
                self.stats["drift_events"] += 1
                
                # Response: increase replacement rate by clearing some old samples
                self._handle_drift()
        else:
            self.drift_detected = False
    
    def _handle_drift(self) -> None:
        """Handle detected concept drift."""
        # Strategy: Clear oldest 20% of samples to make room for fresh data
        clear_ratio = 0.2
        
        # Clear oldest normals
        n_clear_normal = int(len(self.normal_embeddings) * clear_ratio)
        if n_clear_normal > 0:
            # Sort by timestamp and remove oldest
            sorted_indices = np.argsort(self.normal_timestamps)
            keep_indices = sorted_indices[n_clear_normal:]
            
            self.normal_embeddings = [self.normal_embeddings[i] for i in keep_indices]
            self.normal_timestamps = [self.normal_timestamps[i] for i in keep_indices]
            self.normal_hardness = [self.normal_hardness[i] for i in keep_indices]
    
    def record_prediction_result(self, predicted: int, actual: int) -> None:
        """Record prediction result for drift detection."""
        self.recent_predictions.append((predicted, actual))
    
    def predict_batch(
        self, 
        embeddings: np.ndarray, 
        current_time_frc: int = None
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Predict for a batch of embeddings."""
        probs = []
        preds = []
        confs = []
        
        for emb in embeddings:
            p, pred, conf = self.predict(emb, current_time_frc)
            probs.append(p)
            preds.append(pred)
            confs.append(conf)
        
        return np.array(probs), np.array(preds), np.array(confs)
    
    def get_storage_stats(self) -> dict:
        """Get comprehensive storage statistics."""
        n_real_rlf = sum(1 for s in self.rlf_is_synthetic if not s)
        n_synthetic_rlf = sum(1 for s in self.rlf_is_synthetic if s)
        
        avg_hardness = (
            np.mean(self.normal_hardness) if self.normal_hardness else 0.0
        )
        
        return {
            "total_samples": self.num_stored_samples,
            "rlf_samples_real": n_real_rlf,
            "rlf_samples_synthetic": n_synthetic_rlf,
            "normal_samples": len(self.normal_embeddings),
            "avg_normal_hardness": avg_hardness,
            "pending_samples": len(self.pending_queue),
            "total_rlf_seen": self.total_rlf_seen,
            "total_normal_seen": self.total_normal_seen,
            "drift_detected": self.drift_detected,
            **self.stats,
        }
    
    def clear(self) -> None:
        """Clear all storage."""
        self.pending_queue.clear()
        self.rlf_embeddings.clear()
        self.rlf_timestamps.clear()
        self.rlf_is_synthetic.clear()
        self.normal_embeddings.clear()
        self.normal_timestamps.clear()
        self.normal_hardness.clear()
        self.recent_predictions.clear()
        self.total_rlf_seen = 0
        self.total_normal_seen = 0
        self.drift_detected = False
        self.stats = {k: 0 for k in self.stats}


# =============================================================================
# Factory function to create configured KNN
# =============================================================================

def create_advanced_knn(
    preset: str = "balanced",
    **kwargs
) -> OnlineKNNAdvanced:
    """
    Create an advanced KNN with preset configurations.
    
    Presets:
    - "balanced": All enhancements with balanced settings
    - "high_recall": Aggressive settings for catching all RLF
    - "low_far": Conservative settings to minimize false alarms
    - "adaptive": Focus on drift detection and adaptation
    """
    presets = {
        "balanced": {
            "use_distance_weighting": True,
            "use_time_decay": True,
            "use_hard_negative_mining": True,
            "use_synthetic_augmentation": True,
            "use_drift_detection": True,
            "hard_negative_threshold": 0.3,
            "num_synthetic_per_rlf": 2,
        },
        "high_recall": {
            "use_distance_weighting": True,
            "use_time_decay": True,
            "use_hard_negative_mining": True,
            "use_synthetic_augmentation": True,
            "use_drift_detection": True,
            "hard_negative_threshold": 0.2,  # Lower = more hard negatives
            "num_synthetic_per_rlf": 3,  # More synthetic RLF
            "rlf_ratio": 0.8,  # More RLF storage
        },
        "low_far": {
            "use_distance_weighting": True,
            "use_time_decay": True,
            "use_hard_negative_mining": True,
            "use_synthetic_augmentation": False,  # No synthetic to avoid over-prediction
            "use_drift_detection": True,
            "hard_negative_threshold": 0.4,  # Higher = fewer hard negatives
            "k_neighbors": 7,  # More neighbors = smoother decision
        },
        "adaptive": {
            "use_distance_weighting": True,
            "use_time_decay": True,
            "use_hard_negative_mining": True,
            "use_synthetic_augmentation": True,
            "use_drift_detection": True,
            "time_decay_lambda": 0.0005,  # Faster decay
            "drift_window_size": 50,  # Faster drift detection
            "drift_accuracy_threshold": 0.65,  # More sensitive
        },
    }
    
    if preset not in presets:
        raise ValueError(f"Unknown preset: {preset}. Choose from {list(presets.keys())}")
    
    config_dict = presets[preset].copy()
    config_dict.update(kwargs)  # Allow overrides
    
    return OnlineKNNAdvanced(**config_dict)
