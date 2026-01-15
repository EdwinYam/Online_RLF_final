# =============================================================================
# Custom Loss Functions for RLF Prediction
# =============================================================================

import tensorflow as tf
from tensorflow import keras
import numpy as np
import config


class WeightedCrossEntropyLoss(keras.losses.Loss):
    """
    Weighted cross-entropy loss for imbalanced classification.
    
    Applies higher weights to minority classes (RLF) to handle class imbalance.
    """
    
    def __init__(
        self,
        class_weights: list = None,
        num_classes: int = config.NUM_CLASSES_FULL,
        name: str = "weighted_cross_entropy"
    ):
        super().__init__(name=name)
        
        if class_weights is None:
            # Default: equal weights
            class_weights = [1.0] * num_classes
        
        self.class_weights = tf.constant(class_weights, dtype=tf.float32)
        self.num_classes = num_classes
    
    def call(self, y_true, y_pred):
        """
        Args:
            y_true: Ground truth labels (sparse or one-hot)
            y_pred: Predicted probabilities
        """
        # Handle sparse labels
        if len(y_true.shape) == 1 or y_true.shape[-1] == 1:
            y_true = tf.squeeze(y_true)
            y_true_onehot = tf.one_hot(
                tf.cast(y_true, tf.int32), 
                depth=self.num_classes
            )
        else:
            y_true_onehot = y_true
        
        # Compute cross-entropy
        y_pred = tf.clip_by_value(y_pred, 1e-7, 1.0 - 1e-7)
        ce = -tf.reduce_sum(y_true_onehot * tf.math.log(y_pred), axis=-1)
        
        # Apply class weights
        sample_weights = tf.reduce_sum(
            self.class_weights * y_true_onehot, 
            axis=-1
        )
        
        return tf.reduce_mean(ce * sample_weights)


class ContrastiveLoss(keras.losses.Loss):
    """
    Supervised contrastive loss for embedding learning.
    
    Pulls together embeddings of same-class samples,
    pushes apart embeddings of different-class samples.
    """
    
    def __init__(
        self,
        temperature: float = config.CONTRASTIVE_TEMPERATURE,
        name: str = "contrastive_loss"
    ):
        super().__init__(name=name)
        self.temperature = temperature
    
    def call(self, labels, embeddings):
        """
        Args:
            labels: Ground truth labels (batch_size,)
            embeddings: L2-normalized embeddings (batch_size, embedding_dim)
        """
        labels = tf.squeeze(labels)
        batch_size = tf.shape(embeddings)[0]
        
        # Compute similarity matrix
        similarity = tf.matmul(embeddings, embeddings, transpose_b=True)
        similarity = similarity / self.temperature
        
        # Create mask for positive pairs (same label)
        labels_expand = tf.expand_dims(labels, axis=1)
        mask_positive = tf.equal(labels_expand, tf.transpose(labels_expand))
        mask_positive = tf.cast(mask_positive, tf.float32)
        
        # Remove diagonal (self-similarity)
        mask_self = tf.eye(batch_size)
        mask_positive = mask_positive * (1 - mask_self)
        
        # For numerical stability
        logits_max = tf.reduce_max(similarity, axis=1, keepdims=True)
        logits = similarity - logits_max
        
        # Compute log_prob
        exp_logits = tf.exp(logits) * (1 - mask_self)
        log_prob = logits - tf.math.log(
            tf.reduce_sum(exp_logits, axis=1, keepdims=True) + 1e-7
        )
        
        # Average log-likelihood over positive pairs
        num_positives = tf.reduce_sum(mask_positive, axis=1)
        num_positives = tf.maximum(num_positives, 1.0)  # Avoid division by zero
        
        mean_log_prob_pos = tf.reduce_sum(
            mask_positive * log_prob, axis=1
        ) / num_positives
        
        # Loss is negative of mean log probability
        loss = -mean_log_prob_pos
        
        return tf.reduce_mean(loss)


class TimeDiffAwareLoss(keras.losses.Loss):
    """
    Time-difference aware loss for handling temporal proximity.
    
    Samples close in time should have similar embeddings if same label,
    or get larger margin if different labels (especially near 1.2 sec boundary).
    
    This addresses the issue where samples 1.2 sec apart can have
    similar input patterns but distinct labels.
    """
    
    def __init__(
        self,
        margin_frc: int = config.TIMEDIFF_MARGIN_FRC,
        tau: float = config.TIMEDIFF_TAU,
        frc_per_sec: int = config.FRC_UNITS_PER_SECOND,
        name: str = "timediff_aware_loss"
    ):
        super().__init__(name=name)
        self.margin_frc = tf.constant(margin_frc, dtype=tf.float32)
        self.tau = tau
        self.frc_per_sec = tf.constant(frc_per_sec, dtype=tf.float32)
    
    def call(self, inputs, embeddings):
        """
        Args:
            inputs: Dict with 'labels', 'timediff' (time to nearest RLF in frc)
            embeddings: L2-normalized embeddings (batch_size, embedding_dim)
        """
        labels = inputs["labels"]
        timediff = inputs["timediff"]  # frc units, can be NaN for far-from-RLF
        
        labels = tf.squeeze(tf.cast(labels, tf.float32))
        timediff = tf.squeeze(tf.cast(timediff, tf.float32))
        
        batch_size = tf.shape(embeddings)[0]
        
        # Handle NaN timediff - treat as "far from RLF"
        # Replace NaN with large value
        large_value = 10.0 * self.frc_per_sec  # 10 seconds in frc
        timediff = tf.where(tf.math.is_nan(timediff), large_value, timediff)
        
        # Compute pairwise distance
        emb_i = tf.expand_dims(embeddings, axis=1)  # (B, 1, D)
        emb_j = tf.expand_dims(embeddings, axis=0)  # (1, B, D)
        pairwise_dist = tf.reduce_sum(tf.square(emb_i - emb_j), axis=-1)  # (B, B)
        
        # Compute pairwise label agreement
        labels_i = tf.expand_dims(labels, axis=1)
        labels_j = tf.expand_dims(labels, axis=0)
        same_label = tf.cast(tf.equal(labels_i, labels_j), tf.float32)
        
        # Compute time-diff based weights
        timediff_i = tf.expand_dims(timediff, axis=1)
        timediff_j = tf.expand_dims(timediff, axis=0)
        timediff_diff = tf.abs(timediff_i - timediff_j) / self.frc_per_sec
        
        # Weight: samples with similar timediff should have similar embeddings
        # if they have the same label
        weight_same = tf.exp(-timediff_diff / self.tau)
        
        # For different labels: apply larger margin if timediff is close
        # (samples near decision boundary ~1.2 sec)
        timediff_mean = (timediff_i + timediff_j) / (2.0 * self.frc_per_sec)
        near_boundary = tf.exp(
            -tf.square(timediff_mean - 0.9) / (2 * 0.3**2)
        )  # Gaussian around 0.9 sec
        margin_weight = 1.0 + near_boundary
        
        # Loss terms
        # Same label: minimize distance, weighted by timediff proximity
        loss_same = same_label * weight_same * pairwise_dist
        
        # Different label: maximize distance with margin
        margin = 2.0 * margin_weight  # Base margin * boundary weight
        loss_diff = (1 - same_label) * tf.maximum(0.0, margin - tf.sqrt(pairwise_dist + 1e-7))
        
        # Remove diagonal
        mask_diag = 1.0 - tf.eye(batch_size, dtype=tf.float32)
        loss_same = loss_same * mask_diag
        loss_diff = loss_diff * mask_diag
        
        # Total loss
        total_loss = tf.reduce_sum(loss_same + loss_diff) / (
            tf.cast(batch_size * (batch_size - 1), tf.float32) + 1e-7
        )
        
        return total_loss


class CombinedLoss(keras.losses.Loss):
    """
    Combined loss: Classification + Contrastive + Time-diff aware.
    """
    
    def __init__(
        self,
        classification_weight: float = config.CLASSIFICATION_WEIGHT_DEFAULT,
        contrastive_weight: float = config.CONTRASTIVE_WEIGHT_DEFAULT,
        timediff_weight: float = config.TIMEDIFF_WEIGHT_DEFAULT,
        class_weights_4class: list = None,
        class_weights_2class: list = None,
        name: str = "combined_loss"
    ):
        super().__init__(name=name)
        
        self.classification_weight = classification_weight
        self.contrastive_weight = contrastive_weight
        self.timediff_weight = timediff_weight
        
        # Classification losses
        self.ce_4class = WeightedCrossEntropyLoss(
            class_weights=class_weights_4class,
            num_classes=config.NUM_CLASSES_FULL,
            name="ce_4class"
        )
        self.ce_2class = WeightedCrossEntropyLoss(
            class_weights=class_weights_2class,
            num_classes=config.NUM_CLASSES_BINARY,
            name="ce_2class"
        )
        
        # Contrastive and time-diff losses
        self.contrastive = ContrastiveLoss()
        self.timediff_loss = TimeDiffAwareLoss()
    
    def call(self, y_true, y_pred):
        """
        Args:
            y_true: Dict with keys:
                - 'label_4class': 4-class labels
                - 'label_2class': Binary labels
                - 'timediff': Time diff to nearest RLF
            y_pred: Dict with keys:
                - 'output_4class': 4-class prediction
                - 'output_2class': 2-class prediction
                - 'embedding': L2-normalized embedding
        """
        # Classification losses
        loss_4class = self.ce_4class(
            y_true["label_4class"],
            y_pred["output_4class"]
        )
        loss_2class = self.ce_2class(
            y_true["label_2class"],
            y_pred["output_2class"]
        )
        
        # Contrastive loss (using 2-class labels for pulling RLF together)
        loss_contrastive = self.contrastive(
            y_true["label_2class"],
            y_pred["embedding"]
        )
        
        # Time-diff loss
        timediff_inputs = {
            "labels": y_true["label_2class"],
            "timediff": y_true["timediff"]
        }
        loss_timediff = self.timediff_loss(
            timediff_inputs,
            y_pred["embedding"]
        )
        
        # Combine
        total_loss = (
            self.classification_weight * (loss_4class + loss_2class) +
            self.contrastive_weight * loss_contrastive +
            self.timediff_weight * loss_timediff
        )
        
        return total_loss


def compute_class_weights(labels: np.ndarray, num_classes: int) -> list:
    """
    Compute class weights inversely proportional to frequency.
    
    Args:
        labels: Array of labels
        num_classes: Total number of classes
    
    Returns:
        List of class weights
    """
    from collections import Counter
    
    counts = Counter(labels)
    total = len(labels)
    
    weights = []
    for i in range(num_classes):
        count = counts.get(i, 1)  # Default 1 if class not present
        weight = total / (num_classes * count)
        weights.append(weight)
    
    return weights
