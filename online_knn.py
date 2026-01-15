# =============================================================================
# Online KNN with Streaming Data for RLF Prediction
# =============================================================================

import numpy as np
from collections import deque
from typing import Callable, Optional, Tuple, List
import config


class OnlineKNN:
    """
    Online KNN classifier with streaming data and delayed labeling.
    
    Key features:
    - Samples wait in pending queue until label is known (0.9 sec delay)
    - Class-balanced storage to handle imbalanced RLF/Normal data
    - Reservoir sampling when storage is full
    
    Attributes:
        max_samples: Maximum samples to store
        k_neighbors: Number of neighbors for KNN prediction
        delay_window_frc: Delay in frc units before sample can be labeled
        rlf_ratio: Target ratio of RLF samples in storage
    """
    
    def __init__(
        self,
        max_samples: int = config.MAX_KNN_SAMPLES,
        k_neighbors: int = config.K_NEIGHBORS,
        delay_window_frc: int = config.DELAY_WINDOW_FRC,
        rlf_ratio: float = config.RLF_STORAGE_RATIO
    ):
        self.max_samples = max_samples
        self.k_neighbors = k_neighbors
        self.delay_window_frc = delay_window_frc
        self.rlf_ratio = rlf_ratio
        
        # Pending queue: samples waiting for labels
        # Each entry: (embedding, timestamp_frc)
        self.pending_queue: deque = deque()
        
        # Storage: labeled samples
        # Separate lists for class balance management
        self.rlf_embeddings: List[np.ndarray] = []
        self.rlf_labels: List[int] = []  # 1 for binary
        self.normal_embeddings: List[np.ndarray] = []
        self.normal_labels: List[int] = []  # 0 for binary
        
        # Counters for reservoir sampling
        self.total_rlf_seen = 0
        self.total_normal_seen = 0
        
    @property
    def max_rlf_samples(self) -> int:
        """Maximum RLF samples based on storage ratio."""
        return int(self.max_samples * self.rlf_ratio)
    
    @property
    def max_normal_samples(self) -> int:
        """Maximum Normal samples based on storage ratio."""
        return self.max_samples - self.max_rlf_samples
    
    @property
    def num_stored_samples(self) -> int:
        """Total number of samples in storage."""
        return len(self.rlf_embeddings) + len(self.normal_embeddings)
    
    def queue_sample(self, embedding: np.ndarray, timestamp_frc: int) -> None:
        """
        Add a sample to the pending queue.
        Label is unknown at this point (will be known after delay_window).
        
        Args:
            embedding: The embedding vector from the model
            timestamp_frc: Current timestamp in frc units
        """
        self.pending_queue.append((embedding.copy(), timestamp_frc))
    
    def update(
        self,
        current_time_frc: int,
        label_fn: Callable[[int], Optional[int]]
    ) -> int:
        """
        Process pending queue and move eligible samples to storage.
        
        A sample is eligible if current_time - sample_time >= delay_window.
        
        Args:
            current_time_frc: Current timestamp in frc units
            label_fn: Function that takes timestamp and returns binary label
                     (1=RLF, 0=Normal, None if unknown)
        
        Returns:
            Number of samples moved to storage
        """
        moved_count = 0
        
        while self.pending_queue:
            embedding, sample_time = self.pending_queue[0]
            
            # Check if sample has waited long enough
            if current_time_frc - sample_time < self.delay_window_frc:
                break  # Queue is ordered by time, so stop here
            
            # Remove from pending queue
            self.pending_queue.popleft()
            
            # Get label
            label = label_fn(sample_time)
            if label is None:
                continue  # Skip if label still unknown
            
            # Add to appropriate storage
            if label == 1:  # RLF
                self._add_rlf_sample(embedding)
            else:  # Normal
                self._add_normal_sample(embedding)
            
            moved_count += 1
        
        return moved_count
    
    def _add_rlf_sample(self, embedding: np.ndarray) -> None:
        """Add RLF sample with reservoir sampling if full."""
        self.total_rlf_seen += 1
        
        if len(self.rlf_embeddings) < self.max_rlf_samples:
            self.rlf_embeddings.append(embedding)
            self.rlf_labels.append(1)
        else:
            # Reservoir sampling: replace with probability max_samples/total_seen
            replace_idx = np.random.randint(0, self.total_rlf_seen)
            if replace_idx < self.max_rlf_samples:
                self.rlf_embeddings[replace_idx] = embedding
    
    def _add_normal_sample(self, embedding: np.ndarray) -> None:
        """Add Normal sample with reservoir sampling if full."""
        self.total_normal_seen += 1
        
        if len(self.normal_embeddings) < self.max_normal_samples:
            self.normal_embeddings.append(embedding)
            self.normal_labels.append(0)
        else:
            # Reservoir sampling
            replace_idx = np.random.randint(0, self.total_normal_seen)
            if replace_idx < self.max_normal_samples:
                self.normal_embeddings[replace_idx] = embedding
    
    def predict(self, embedding: np.ndarray) -> Tuple[float, int]:
        """
        Predict RLF probability using KNN.
        
        Args:
            embedding: Query embedding vector
        
        Returns:
            Tuple of (P(RLF), predicted_class)
            predicted_class: 1 for RLF, 0 for Normal
        """
        if self.num_stored_samples == 0:
            # No samples yet, return uniform probability
            return 0.5, 0
        
        # Combine all embeddings
        all_embeddings = self.rlf_embeddings + self.normal_embeddings
        all_labels = self.rlf_labels + self.normal_labels
        
        # Compute distances
        distances = []
        for i, stored_emb in enumerate(all_embeddings):
            dist = np.linalg.norm(embedding - stored_emb)
            distances.append((dist, all_labels[i]))
        
        # Sort by distance and get k nearest
        distances.sort(key=lambda x: x[0])
        k = min(self.k_neighbors, len(distances))
        k_nearest = distances[:k]
        
        # Count RLF in k nearest
        rlf_count = sum(1 for _, label in k_nearest if label == 1)
        p_rlf = rlf_count / k
        
        # Predict class
        predicted_class = 1 if p_rlf > 0.5 else 0
        
        return p_rlf, predicted_class
    
    def predict_batch(self, embeddings: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Predict RLF probability for a batch of embeddings.
        
        Args:
            embeddings: Array of shape (N, embedding_dim)
        
        Returns:
            Tuple of (probabilities, predictions) arrays
        """
        probs = []
        preds = []
        for emb in embeddings:
            p, pred = self.predict(emb)
            probs.append(p)
            preds.append(pred)
        return np.array(probs), np.array(preds)
    
    def get_storage_stats(self) -> dict:
        """Get statistics about current storage."""
        return {
            "total_samples": self.num_stored_samples,
            "rlf_samples": len(self.rlf_embeddings),
            "normal_samples": len(self.normal_embeddings),
            "pending_samples": len(self.pending_queue),
            "total_rlf_seen": self.total_rlf_seen,
            "total_normal_seen": self.total_normal_seen,
            "rlf_ratio_actual": (
                len(self.rlf_embeddings) / self.num_stored_samples
                if self.num_stored_samples > 0 else 0
            ),
        }
    
    def clear(self) -> None:
        """Clear all storage and pending queue."""
        self.pending_queue.clear()
        self.rlf_embeddings.clear()
        self.rlf_labels.clear()
        self.normal_embeddings.clear()
        self.normal_labels.clear()
        self.total_rlf_seen = 0
        self.total_normal_seen = 0


class StreamSimulator:
    """
    Simulates streaming data for testing Online KNN.
    
    Takes a dataset and simulates samples arriving one at a time,
    with labels becoming available after the delay window.
    """
    
    def __init__(
        self,
        embeddings: np.ndarray,
        timestamps: np.ndarray,
        labels: np.ndarray,
        delay_window_frc: int = config.DELAY_WINDOW_FRC
    ):
        """
        Args:
            embeddings: Array of shape (N, embedding_dim)
            timestamps: Array of timestamps in frc units
            labels: Binary labels (1=RLF, 0=Normal)
            delay_window_frc: Delay before labels are available
        """
        self.embeddings = embeddings
        self.timestamps = timestamps
        self.labels = labels
        self.delay_window_frc = delay_window_frc
        
        self.current_idx = 0
        self.n_samples = len(embeddings)
    
    def get_label_at_time(self, query_timestamp: int, current_time: int) -> Optional[int]:
        """
        Get label for a sample if enough time has passed.
        
        Args:
            query_timestamp: Timestamp of the sample
            current_time: Current simulation time
        
        Returns:
            Label if available, None otherwise
        """
        if current_time - query_timestamp >= self.delay_window_frc:
            # Find matching sample
            idx = np.searchsorted(self.timestamps, query_timestamp)
            if idx < self.n_samples and self.timestamps[idx] == query_timestamp:
                return int(self.labels[idx])
        return None
    
    def step(self) -> Optional[Tuple[np.ndarray, int, int]]:
        """
        Get next sample in stream.
        
        Returns:
            Tuple of (embedding, timestamp, true_label) or None if stream ended
        """
        if self.current_idx >= self.n_samples:
            return None
        
        embedding = self.embeddings[self.current_idx]
        timestamp = self.timestamps[self.current_idx]
        label = self.labels[self.current_idx]
        
        self.current_idx += 1
        
        return embedding, int(timestamp), int(label)
    
    def reset(self) -> None:
        """Reset stream to beginning."""
        self.current_idx = 0
