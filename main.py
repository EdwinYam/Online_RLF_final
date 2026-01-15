# =============================================================================
# Main Entry Point for RLF Prediction Training
# =============================================================================

import os
import argparse
import numpy as np
import json
import config
from data_loader import (
    load_csv_data,
    create_train_val_test_split,
    sample_class_balance,
    generate_synthetic_data,
    get_timestamps_from_timediff
)
from train_optuna import OptunaTrainer
from visualize import create_all_trial_visualizations


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Train RLF prediction embedding model with Optuna"
    )
    
    # Data arguments
    parser.add_argument(
        "--csv-paths",
        nargs="+",
        default=None,
        help="Paths to training CSV files"
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Use synthetic data for testing"
    )
    parser.add_argument(
        "--n-synthetic-samples",
        type=int,
        default=10000,
        help="Number of synthetic samples"
    )
    
    # Training arguments
    parser.add_argument(
        "--n-trials",
        type=int,
        default=config.N_OPTUNA_TRIALS,
        help="Number of Optuna trials"
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=config.MAX_EPOCHS,
        help="Maximum epochs per trial"
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=config.BATCH_SIZE,
        help="Batch size"
    )
    parser.add_argument(
        "--far-threshold",
        type=float,
        default=config.FAR_THRESHOLD_K,
        help="FAR threshold (percentage)"
    )
    
    # Output arguments
    parser.add_argument(
        "--results-dir",
        type=str,
        default=config.RESULTS_DIR,
        help="Directory for results"
    )
    parser.add_argument(
        "--skip-viz",
        action="store_true",
        help="Skip creating visualizations"
    )
    
    return parser.parse_args()


def main():
    """Main entry point."""
    args = parse_args()
    
    print("="*60)
    print("RLF Prediction - Embedding Model Training")
    print("="*60)
    print(f"Results directory: {args.results_dir}")
    print(f"Optuna trials: {args.n_trials}")
    print(f"Max epochs: {args.epochs}")
    print(f"FAR threshold: {args.far_threshold}%")
    print("="*60 + "\n")
    
    # Load or generate data
    if args.synthetic:
        print("Using synthetic data for testing...")
        X, y_4class, y_2class, timediff = generate_synthetic_data(
            n_samples=args.n_synthetic_samples
        )
        feature_names = [f"feature_{i}" for i in range(X.shape[1])]
    else:
        if args.csv_paths is None:
            raise ValueError("Must provide --csv-paths or use --synthetic")
        
        print(f"Loading data from {len(args.csv_paths)} CSV files...")
        X, y_4class, y_2class, timediff, feature_names = load_csv_data(
            csv_paths=args.csv_paths
        )
    
    print(f"Data shape: {X.shape}")
    print(f"RLF samples: {np.sum(y_2class == 1)} ({100*np.mean(y_2class):.1f}%)")
    print(f"Normal samples: {np.sum(y_2class == 0)} ({100*(1-np.mean(y_2class)):.1f}%)")
    
    # Convert to numpy if DataFrame
    if hasattr(X, 'values'):
        X = X.values
    
    # Split data
    print("\nSplitting data...")
    splits = create_train_val_test_split(X, y_4class, y_2class, timediff)
    
    # Sample training data for class balance
    print("Balancing training data...")
    X_train_balanced, y_2class_train_balanced, timediff_train_balanced = sample_class_balance(
        splits["X_train"],
        splits["y_2class_train"],
        splits["timediff_train"]
    )
    
    # Get corresponding 4-class labels (need to track indices)
    # For simplicity, regenerate from 2-class
    y_4class_train_balanced = np.where(
        y_2class_train_balanced == 1,
        0,  # Assign RLF type 0 for now
        config.NORMAL_CLASS
    )
    
    print(f"Training samples (after balancing): {len(X_train_balanced)}")
    print(f"  RLF: {np.sum(y_2class_train_balanced == 1)}")
    print(f"  Normal: {np.sum(y_2class_train_balanced == 0)}")
    
    print(f"Validation samples: {len(splits['X_val'])}")
    print(f"Test samples: {len(splits['X_test'])}")
    
    # Create trainer
    print("\nInitializing Optuna trainer...")
    trainer = OptunaTrainer(
        X_train=X_train_balanced,
        y_4class_train=y_4class_train_balanced,
        y_2class_train=y_2class_train_balanced,
        timediff_train=timediff_train_balanced,
        X_val=splits["X_val"],
        y_4class_val=splits["y_4class_val"],
        y_2class_val=splits["y_2class_val"],
        timediff_val=splits["timediff_val"],
        X_test=splits["X_test"],
        y_4class_test=splits["y_4class_test"],
        y_2class_test=splits["y_2class_test"],
        timediff_test=splits["timediff_test"],
        far_threshold_k=args.far_threshold,
        results_dir=args.results_dir,
        max_epochs=args.epochs,
        batch_size=args.batch_size,
    )
    
    # Run optimization
    print("\nStarting Optuna optimization...")
    study = trainer.run(n_trials=args.n_trials)
    
    # Create visualizations
    if not args.skip_viz:
        print("\nCreating embedding visualizations...")
        create_all_trial_visualizations(args.results_dir)
    
    print("\n" + "="*60)
    print("TRAINING COMPLETE")
    print("="*60)
    print(f"Results saved to: {args.results_dir}")
    print(f"Best trial: {study.best_trial.number}")
    print(f"Best recall: {study.best_value:.4f}")
    
    return study


if __name__ == "__main__":
    main()
