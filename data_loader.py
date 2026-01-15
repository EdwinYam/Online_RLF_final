# =============================================================================
# Data Loading and Preprocessing for RLF Prediction
# =============================================================================

import os
import numpy as np
import pandas as pd
from typing import Tuple, List, Optional, Dict
from sklearn.model_selection import train_test_split
from sklearn.feature_selection import SelectKBest, f_classif
import config


def load_csv_data(
    csv_paths: List[str],
    features_path: Optional[str] = None
) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray, List[str]]:
    """
    Load and combine data from multiple CSV files.
    
    Args:
        csv_paths: List of paths to CSV files
        features_path: Path to saved feature list JSON (optional)
    
    Returns:
        Tuple of (X_df, y_4class, y_2class, timediff, feature_names)
    """
    import json
    
    all_dfs = []
    final_features = None
    
    # Load saved features if available
    if features_path and os.path.exists(features_path):
        with open(features_path, "r") as f:
            final_features = json.load(f)
    
    for csv_path in csv_paths:
        if not os.path.exists(csv_path):
            print(f"Warning: {csv_path} not found, skipping...")
            continue
        
        df = pd.read_csv(csv_path)
        
        # Process labels
        df[config.LABEL_COLUMN] = df[config.LABEL_COLUMN].replace([" ", np.nan], config.NORMAL_CLASS)
        df[config.LABEL_COLUMN] = df[config.LABEL_COLUMN].astype(int)
        
        all_dfs.append(df)
    
    if not all_dfs:
        raise ValueError("No valid CSV files found")
    
    df = pd.concat(all_dfs, axis=0, ignore_index=True)
    
    # Feature selection
    if final_features is None:
        final_features = select_features(df)
    
    # Prepare data
    X = df[final_features].fillna(0).replace([np.inf, -np.inf], 0)
    
    # Labels
    y_4class = df[config.LABEL_COLUMN].values
    y_4class = np.nan_to_num(y_4class, nan=config.NORMAL_CLASS)
    
    # Binary labels: 1 = RLF (0,1,2), 0 = Normal (3)
    y_2class = np.where(np.isin(y_4class, config.RLF_CLASSES), 1, 0)
    
    # Time diff
    if config.TIMEDIFF_COLUMN in df.columns:
        timediff = df[config.TIMEDIFF_COLUMN].values.astype(float)
    else:
        # Create placeholder if column doesn't exist
        timediff = np.full(len(df), np.nan)
    
    return X, y_4class, y_2class, timediff, final_features


def select_features(df: pd.DataFrame) -> List[str]:
    """
    Select features using similar logic to baseline.py.
    
    Args:
        df: Full DataFrame
    
    Returns:
        List of selected feature names
    """
    # Start with all columns except excluded ones
    excluded = config.EXCLUDED_FEATURES + [config.LABEL_COLUMN, config.TIMEDIFF_COLUMN]
    feature_cols = [col for col in df.columns if col not in excluded]
    
    X = df[feature_cols].copy()
    y = df[config.LABEL_COLUMN].values
    
    # Clean data
    X = X.fillna(0).replace([np.inf, -np.inf], 0)
    y = np.nan_to_num(y, nan=config.NORMAL_CLASS)
    
    # Remove _ho_ columns
    ho_cols = [col for col in X.columns if "_ho_" in col]
    if ho_cols:
        X = X.drop(columns=ho_cols)
    
    # Remove constant features
    constant_features = [col for col in X.columns if X[col].nunique() == 1]
    X = X.drop(columns=constant_features)
    
    # Feature selection with SelectKBest
    k = min(X.shape[1], config.INPUT_DIM)
    selector = SelectKBest(f_classif, k=k)
    selector.fit(X, y)
    
    selected_indices = selector.get_support(indices=True)
    selected_features = X.columns[selected_indices].tolist()
    
    # Filter out keywords
    filtered_features = [
        feat for feat in selected_features
        if not any(kw in feat for kw in config.FILTER_KEYWORDS)
    ]
    
    return filtered_features


def create_train_val_test_split(
    X: np.ndarray,
    y_4class: np.ndarray,
    y_2class: np.ndarray,
    timediff: np.ndarray,
    train_ratio: float = config.TRAIN_RATIO,
    val_ratio: float = config.VAL_RATIO,
    random_state: int = 42
) -> Dict[str, np.ndarray]:
    """
    Split data into train/val/test sets.
    
    Uses time-based splitting (not random) to respect temporal order.
    
    Args:
        X: Feature array
        y_4class: 4-class labels
        y_2class: Binary labels
        timediff: Time diff values
        train_ratio: Training set ratio
        val_ratio: Validation set ratio
        random_state: Random seed (used for shuffling within splits)
    
    Returns:
        Dict with train/val/test arrays
    """
    n_samples = len(X)
    train_end = int(n_samples * train_ratio)
    val_end = int(n_samples * (train_ratio + val_ratio))
    
    return {
        "X_train": X[:train_end],
        "y_4class_train": y_4class[:train_end],
        "y_2class_train": y_2class[:train_end],
        "timediff_train": timediff[:train_end],
        
        "X_val": X[train_end:val_end],
        "y_4class_val": y_4class[train_end:val_end],
        "y_2class_val": y_2class[train_end:val_end],
        "timediff_val": timediff[train_end:val_end],
        
        "X_test": X[val_end:],
        "y_4class_test": y_4class[val_end:],
        "y_2class_test": y_2class[val_end:],
        "timediff_test": timediff[val_end:],
    }


def sample_class_balance(
    X: np.ndarray,
    y: np.ndarray,
    timediff: np.ndarray,
    step: int = 50,
    keep_all_rlf: bool = True
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Downsample majority class (Normal) to handle imbalance.
    
    Similar to sample_class3_v1 in baseline.py.
    
    Args:
        X: Feature array
        y: Binary labels (1=RLF, 0=Normal)
        timediff: Time diff values
        step: Keep every Nth normal sample
        keep_all_rlf: Whether to keep all RLF samples
    
    Returns:
        Tuple of (X_sampled, y_sampled, timediff_sampled)
    """
    rlf_mask = y == 1
    normal_mask = y == 0
    
    # Keep all RLF
    X_rlf = X[rlf_mask]
    y_rlf = y[rlf_mask]
    timediff_rlf = timediff[rlf_mask]
    
    # Downsample normal
    X_normal = X[normal_mask]
    y_normal = y[normal_mask]
    timediff_normal = timediff[normal_mask]
    
    # Take every Nth sample
    indices = np.arange(0, len(X_normal), step)
    X_normal = X_normal[indices]
    y_normal = y_normal[indices]
    timediff_normal = timediff_normal[indices]
    
    # Combine
    X_out = np.vstack([X_rlf, X_normal])
    y_out = np.concatenate([y_rlf, y_normal])
    timediff_out = np.concatenate([timediff_rlf, timediff_normal])
    
    # Shuffle
    perm = np.random.permutation(len(X_out))
    
    return X_out[perm], y_out[perm], timediff_out[perm]


def create_tf_dataset(
    X: np.ndarray,
    y_4class: np.ndarray,
    y_2class: np.ndarray,
    timediff: np.ndarray,
    batch_size: int = config.BATCH_SIZE,
    shuffle: bool = True,
    buffer_size: int = 10000
):
    """
    Create TensorFlow Dataset for training.
    
    Args:
        X: Feature array
        y_4class: 4-class labels
        y_2class: Binary labels
        timediff: Time diff values
        batch_size: Batch size
        shuffle: Whether to shuffle
        buffer_size: Shuffle buffer size
    
    Returns:
        tf.data.Dataset
    """
    import tensorflow as tf
    
    # Create dataset
    dataset = tf.data.Dataset.from_tensor_slices({
        "input": X.astype(np.float32),
        "label_4class": y_4class.astype(np.int32),
        "label_2class": y_2class.astype(np.int32),
        "timediff": timediff.astype(np.float32),
    })
    
    if shuffle:
        dataset = dataset.shuffle(buffer_size=buffer_size)
    
    dataset = dataset.batch(batch_size)
    dataset = dataset.prefetch(tf.data.AUTOTUNE)
    
    return dataset


def generate_synthetic_data(
    n_samples: int = 10000,
    n_rlf_ratio: float = 0.1,
    input_dim: int = config.INPUT_DIM,
    random_state: int = 42
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Generate synthetic data for testing.
    
    Creates data with:
    - Clear separation between RLF and Normal
    - Time-diff correlations near decision boundary
    
    Args:
        n_samples: Total number of samples
        n_rlf_ratio: Ratio of RLF samples
        input_dim: Input dimension
        random_state: Random seed
    
    Returns:
        Tuple of (X, y_4class, y_2class, timediff)
    """
    np.random.seed(random_state)
    
    n_rlf = int(n_samples * n_rlf_ratio)
    n_normal = n_samples - n_rlf
    
    # Generate RLF samples
    X_rlf = np.random.randn(n_rlf, input_dim) * 0.5 + 1.0
    y_4class_rlf = np.random.choice([0, 1, 2], size=n_rlf)
    y_2class_rlf = np.ones(n_rlf, dtype=np.int32)
    
    # Time diff for RLF: close to 0 (they are RLF events)
    timediff_rlf = np.random.exponential(
        scale=0.3 * config.FRC_UNITS_PER_SECOND,
        size=n_rlf
    )
    
    # Generate Normal samples
    X_normal = np.random.randn(n_normal, input_dim) * 0.5 - 1.0
    y_4class_normal = np.full(n_normal, config.NORMAL_CLASS)
    y_2class_normal = np.zeros(n_normal, dtype=np.int32)
    
    # Time diff for Normal: either NaN (far from RLF) or various values
    timediff_normal = np.full(n_normal, np.nan)
    # Some samples have valid timediff
    n_with_timediff = int(n_normal * 0.3)
    timediff_normal[:n_with_timediff] = np.random.uniform(
        0.5 * config.FRC_UNITS_PER_SECOND,
        5.0 * config.FRC_UNITS_PER_SECOND,
        size=n_with_timediff
    )
    
    # Add some boundary cases (similar features, different labels)
    n_boundary = int(n_samples * 0.05)
    X_boundary_rlf = np.random.randn(n_boundary, input_dim) * 0.5
    X_boundary_normal = X_boundary_rlf + np.random.randn(n_boundary, input_dim) * 0.1
    
    # Boundary samples have timediff around 0.9-1.2 sec
    timediff_boundary = np.random.uniform(
        0.9 * config.FRC_UNITS_PER_SECOND,
        1.5 * config.FRC_UNITS_PER_SECOND,
        size=n_boundary
    )
    
    # Combine
    X = np.vstack([
        X_rlf, X_normal,
        X_boundary_rlf, X_boundary_normal
    ])
    y_4class = np.concatenate([
        y_4class_rlf, y_4class_normal,
        np.random.choice([0, 1, 2], size=n_boundary),
        np.full(n_boundary, config.NORMAL_CLASS)
    ])
    y_2class = np.concatenate([
        y_2class_rlf, y_2class_normal,
        np.ones(n_boundary, dtype=np.int32),
        np.zeros(n_boundary, dtype=np.int32)
    ])
    timediff = np.concatenate([
        timediff_rlf, timediff_normal,
        timediff_boundary, timediff_boundary
    ])
    
    # Shuffle
    perm = np.random.permutation(len(X))
    
    return X[perm], y_4class[perm], y_2class[perm], timediff[perm]


def get_timestamps_from_timediff(timediff: np.ndarray) -> np.ndarray:
    """
    Generate synthetic timestamps for streaming simulation.
    
    Samples are assumed to be evenly spaced in time.
    
    Args:
        timediff: Time diff array
    
    Returns:
        Timestamp array in frc units
    """
    n_samples = len(timediff)
    # Assume samples come every 0.3 sec (FRAME_TIME_STEP)
    frame_step_frc = int(config.FRAME_TIME_STEP * config.FRC_UNITS_PER_SECOND)
    timestamps = np.arange(n_samples) * frame_step_frc
    return timestamps
