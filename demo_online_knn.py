# =============================================================================
# Demo: Online KNN with Trained Embedding Model
# =============================================================================

import os
import numpy as np
import json
import config
from online_knn import OnlineKNN, StreamSimulator
from online_knn_advanced import OnlineKNNAdvanced, create_advanced_knn
from model import EmbeddingModel
from data_loader import generate_synthetic_data, get_timestamps_from_timediff


def load_best_model(
    results_dir: str = config.RESULTS_DIR
) -> tuple:
    """
    Load the best model from Optuna results.
    
    Returns:
        Tuple of (model, hyperparams)
    """
    summary_path = os.path.join(results_dir, "study_summary.json")
    
    if not os.path.exists(summary_path):
        raise FileNotFoundError(f"No study summary found at {summary_path}")
    
    with open(summary_path, "r") as f:
        summary = json.load(f)
    
    best_trial = summary["best_trial"]
    best_params = summary["best_params"]
    
    trial_dir = os.path.join(
        results_dir,
        f"{config.TRIAL_DIR_PREFIX}{best_trial}"
    )
    
    # Load metrics to get hyperparams
    metrics_path = os.path.join(trial_dir, "metrics.json")
    with open(metrics_path, "r") as f:
        results = json.load(f)
    
    hyperparams = results["hyperparams"]
    
    # Rebuild model
    model = EmbeddingModel(
        embedding_dim=hyperparams["embedding_dim"],
        hidden_units=hyperparams["hidden_units"],
        dropout_rate=hyperparams["dropout_rate"]
    )
    
    # Build model by calling it once
    dummy_input = np.zeros((1, config.INPUT_DIM), dtype=np.float32)
    _ = model(dummy_input)
    
    # Load weights
    model_path = os.path.join(trial_dir, "model.h5")
    model.load_weights(model_path)
    
    print(f"Loaded model from trial {best_trial}")
    print(f"  Embedding dim: {hyperparams['embedding_dim']}")
    print(f"  Hidden units: {hyperparams['hidden_units']}")
    
    return model, hyperparams


def demo_online_knn(
    model: EmbeddingModel = None,
    n_samples: int = 1000,
    use_synthetic: bool = True,
    use_advanced: bool = True,
    preset: str = "balanced"
):
    """
    Demonstrate Online KNN with streaming data.
    
    Args:
        model: Trained embedding model (if None, uses linear projection)
        n_samples: Number of samples to stream
        use_synthetic: Whether to use synthetic data
        use_advanced: Whether to use advanced KNN with enhancements
        preset: Preset for advanced KNN ("balanced", "high_recall", "low_far", "adaptive")
    """
    print("\n" + "="*60)
    print("Online KNN Demo")
    print("="*60)
    
    if use_advanced:
        print(f"Using ADVANCED KNN with preset: {preset}")
        print("  - Distance weighting: ✓")
        print("  - Hard negative mining: ✓")
        print("  - Time decay: ✓")
        print("  - Synthetic augmentation: ✓")
        print("  - Drift detection: ✓")
    else:
        print("Using BASIC KNN")
    
    # Generate data
    if use_synthetic:
        X, y_4class, y_2class, timediff = generate_synthetic_data(
            n_samples=n_samples,
            n_rlf_ratio=0.1
        )
        timestamps = get_timestamps_from_timediff(timediff)
    else:
        raise NotImplementedError("Load real data here")
    
    # Get embeddings
    print("\nGenerating embeddings...")
    if model is not None:
        embeddings = model.get_embedding(X.astype(np.float32)).numpy()
    else:
        # Simple linear projection for demo
        np.random.seed(42)
        projection = np.random.randn(X.shape[1], config.EMBEDDING_DIM_DEFAULT)
        embeddings = X @ projection
        embeddings = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)
    
    print(f"Embedding shape: {embeddings.shape}")
    
    # Create KNN
    if use_advanced:
        knn = create_advanced_knn(preset)
    else:
        knn = OnlineKNN()
    
    # Create stream simulator
    stream = StreamSimulator(
        embeddings=embeddings,
        timestamps=timestamps,
        labels=y_2class,
        delay_window_frc=config.DELAY_WINDOW_FRC
    )
    
    # Run simulation
    print("\nStreaming data...")
    predictions = []
    true_labels = []
    confidences = []
    
    sample_count = 0
    while True:
        result = stream.step()
        if result is None:
            break
        
        embedding, timestamp, true_label = result
        
        # Predict (before seeing label)
        if knn.num_stored_samples > 0:
            if use_advanced:
                p_rlf, pred, conf = knn.predict(embedding, timestamp)
                confidences.append(conf)
                # Record for drift detection
                knn.record_prediction_result(pred, true_label)
            else:
                p_rlf, pred = knn.predict(embedding)
            predictions.append(pred)
            true_labels.append(true_label)
        
        # Queue sample (label unknown)
        knn.queue_sample(embedding, timestamp)
        
        # Update KNN with samples that have waited long enough
        def label_fn(t):
            return stream.get_label_at_time(t, timestamp)
        
        knn.update(timestamp, label_fn)
        
        sample_count += 1
        if sample_count % 200 == 0:
            stats = knn.get_storage_stats()
            if use_advanced:
                print(f"  Processed {sample_count} samples, "
                      f"Storage: {stats['total_samples']}/{knn.max_samples} "
                      f"(Real RLF: {stats['rlf_samples_real']}, "
                      f"Synthetic: {stats['rlf_samples_synthetic']}, "
                      f"Normal: {stats['normal_samples']})")
            else:
                print(f"  Processed {sample_count} samples, "
                      f"Storage: {stats['total_samples']}/{knn.max_samples}")
    
    # Final stats
    print("\n" + "-"*40)
    print("Final Statistics:")
    print("-"*40)
    
    stats = knn.get_storage_stats()
    for key, value in stats.items():
        if isinstance(value, float):
            print(f"  {key}: {value:.4f}")
        else:
            print(f"  {key}: {value}")
    
    # Compute accuracy (for samples where we had predictions)
    if predictions:
        predictions = np.array(predictions)
        true_labels = np.array(true_labels)
        
        accuracy = np.mean(predictions == true_labels)
        recall = np.sum((predictions == 1) & (true_labels == 1)) / max(np.sum(true_labels == 1), 1)
        far = np.sum((predictions == 1) & (true_labels == 0)) / max(np.sum(true_labels == 0), 1)
        
        print(f"\nPrediction Performance:")
        print(f"  Samples with predictions: {len(predictions)}")
        print(f"  Accuracy: {accuracy:.3f}")
        print(f"  Recall (RLF): {recall:.3f}")
        print(f"  FAR: {far*100:.2f}%")
        
        if use_advanced and confidences:
            avg_conf = np.mean(confidences)
            print(f"  Avg Confidence: {avg_conf:.3f}")


def main():
    """Main demo entry point."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Online KNN Demo")
    parser.add_argument(
        "--results-dir",
        type=str,
        default=config.RESULTS_DIR,
        help="Directory with trained models"
    )
    parser.add_argument(
        "--n-samples",
        type=int,
        default=1000,
        help="Number of samples to stream"
    )
    parser.add_argument(
        "--no-model",
        action="store_true",
        help="Run without trained model (use random projection)"
    )
    parser.add_argument(
        "--basic",
        action="store_true",
        help="Use basic KNN instead of advanced"
    )
    parser.add_argument(
        "--preset",
        type=str,
        default="balanced",
        choices=["balanced", "high_recall", "low_far", "adaptive"],
        help="Preset for advanced KNN"
    )
    
    args = parser.parse_args()
    
    # Try to load model
    model = None
    if not args.no_model:
        try:
            model, _ = load_best_model(args.results_dir)
        except FileNotFoundError:
            print("No trained model found, using random projection")
    
    # Run demo
    demo_online_knn(
        model=model,
        n_samples=args.n_samples,
        use_synthetic=True,
        use_advanced=not args.basic,
        preset=args.preset
    )


if __name__ == "__main__":
    main()

