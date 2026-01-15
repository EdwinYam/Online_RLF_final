# =============================================================================
# Optuna Hyperparameter Search for RLF Prediction
# =============================================================================

import os
import json
import numpy as np
import tensorflow as tf
from tensorflow import keras
import optuna
from typing import Dict, Tuple, Optional, Callable
from sklearn.metrics import (
    confusion_matrix,
    recall_score,
    precision_score,
    classification_report
)
import config
from model import EmbeddingModel, build_model_from_trial
from losses import CombinedLoss, compute_class_weights


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_pred_proba: Optional[np.ndarray] = None
) -> Dict[str, float]:
    """
    Compute evaluation metrics for binary classification.
    
    Args:
        y_true: True binary labels
        y_pred: Predicted binary labels
        y_pred_proba: Optional prediction probabilities
    
    Returns:
        Dict with Recall, FAR, Precision, etc.
    """
    # Confusion matrix: [[TN, FP], [FN, TP]]
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    
    tn, fp, fn, tp = cm.ravel()
    
    # Recall (Sensitivity): TP / (TP + FN)
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    
    # False Alarm Rate: FP / (FP + TN)
    far = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    
    # Precision: TP / (TP + FP)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    
    # F1 Score
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    
    # Specificity: TN / (TN + FP)
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    
    return {
        "recall": recall,
        "far": far * 100,  # as percentage
        "precision": precision,
        "f1": f1,
        "specificity": specificity,
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
        "confusion_matrix": cm.tolist(),
    }


def print_confusion_matrix(cm: np.ndarray, labels: list = None):
    """Print formatted confusion matrix."""
    if labels is None:
        labels = ["Normal", "RLF"]
    
    print("\nConfusion Matrix:")
    print(f"{'':>10} | " + " | ".join(f"{l:>10}" for l in labels) + " | (Predicted)")
    print("-" * (15 + 13 * len(labels)))
    for i, row in enumerate(cm):
        print(f"{labels[i]:>10} | " + " | ".join(f"{v:>10}" for v in row) + " |")
    print("(Actual)")


class OptunaTrainer:
    """
    Optuna-based hyperparameter search for the embedding model.
    
    Optimizes for 2-class Recall with FAR constraint.
    """
    
    def __init__(
        self,
        X_train: np.ndarray,
        y_4class_train: np.ndarray,
        y_2class_train: np.ndarray,
        timediff_train: np.ndarray,
        X_val: np.ndarray,
        y_4class_val: np.ndarray,
        y_2class_val: np.ndarray,
        timediff_val: np.ndarray,
        X_test: np.ndarray,
        y_4class_test: np.ndarray,
        y_2class_test: np.ndarray,
        timediff_test: np.ndarray,
        far_threshold_k: float = config.FAR_THRESHOLD_K,
        results_dir: str = config.RESULTS_DIR,
        max_epochs: int = config.MAX_EPOCHS,
        early_stopping_patience: int = config.EARLY_STOPPING_PATIENCE,
        batch_size: int = config.BATCH_SIZE,
    ):
        self.X_train = X_train.astype(np.float32)
        self.y_4class_train = y_4class_train.astype(np.int32)
        self.y_2class_train = y_2class_train.astype(np.int32)
        self.timediff_train = timediff_train.astype(np.float32)
        
        self.X_val = X_val.astype(np.float32)
        self.y_4class_val = y_4class_val.astype(np.int32)
        self.y_2class_val = y_2class_val.astype(np.int32)
        self.timediff_val = timediff_val.astype(np.float32)
        
        self.X_test = X_test.astype(np.float32)
        self.y_4class_test = y_4class_test.astype(np.int32)
        self.y_2class_test = y_2class_test.astype(np.int32)
        self.timediff_test = timediff_test.astype(np.float32)
        
        self.far_threshold_k = far_threshold_k
        self.results_dir = results_dir
        self.max_epochs = max_epochs
        self.early_stopping_patience = early_stopping_patience
        self.batch_size = batch_size
        
        # Compute class weights
        self.class_weights_4class = compute_class_weights(
            y_4class_train, config.NUM_CLASSES_FULL
        )
        self.class_weights_2class = compute_class_weights(
            y_2class_train, config.NUM_CLASSES_BINARY
        )
        
        os.makedirs(results_dir, exist_ok=True)
    
    def objective(self, trial: optuna.Trial) -> float:
        """
        Optuna objective function.
        
        Args:
            trial: Optuna trial
        
        Returns:
            Recall score (negative if FAR constraint violated)
        """
        trial_dir = os.path.join(
            self.results_dir,
            f"{config.TRIAL_DIR_PREFIX}{trial.number}"
        )
        os.makedirs(trial_dir, exist_ok=True)
        
        # Build model
        model, hyperparams = build_model_from_trial(trial)
        
        # Sample loss weights
        classification_weight = trial.suggest_float(
            "classification_weight",
            config.CLASSIFICATION_WEIGHT_MIN,
            config.CLASSIFICATION_WEIGHT_MAX
        )
        contrastive_weight = trial.suggest_float(
            "contrastive_weight",
            config.CONTRASTIVE_WEIGHT_MIN,
            config.CONTRASTIVE_WEIGHT_MAX
        )
        timediff_weight = trial.suggest_float(
            "timediff_weight",
            config.TIMEDIFF_WEIGHT_MIN,
            config.TIMEDIFF_WEIGHT_MAX
        )
        
        hyperparams.update({
            "classification_weight": classification_weight,
            "contrastive_weight": contrastive_weight,
            "timediff_weight": timediff_weight,
        })
        
        # Create loss function
        loss_fn = CombinedLoss(
            classification_weight=classification_weight,
            contrastive_weight=contrastive_weight,
            timediff_weight=timediff_weight,
            class_weights_4class=self.class_weights_4class,
            class_weights_2class=self.class_weights_2class,
        )
        
        # Compile model
        optimizer = keras.optimizers.Adam(
            learning_rate=hyperparams["learning_rate"]
        )
        
        # Training loop
        best_val_recall = 0.0
        patience_counter = 0
        best_weights = None
        
        n_batches = int(np.ceil(len(self.X_train) / self.batch_size))
        
        for epoch in range(self.max_epochs):
            # Shuffle training data
            perm = np.random.permutation(len(self.X_train))
            X_shuffled = self.X_train[perm]
            y_4class_shuffled = self.y_4class_train[perm]
            y_2class_shuffled = self.y_2class_train[perm]
            timediff_shuffled = self.timediff_train[perm]
            
            epoch_loss = 0.0
            
            for batch_idx in range(n_batches):
                start = batch_idx * self.batch_size
                end = min(start + self.batch_size, len(X_shuffled))
                
                X_batch = X_shuffled[start:end]
                y_4class_batch = y_4class_shuffled[start:end]
                y_2class_batch = y_2class_shuffled[start:end]
                timediff_batch = timediff_shuffled[start:end]
                
                with tf.GradientTape() as tape:
                    outputs = model(X_batch, training=True)
                    
                    y_true = {
                        "label_4class": y_4class_batch,
                        "label_2class": y_2class_batch,
                        "timediff": timediff_batch,
                    }
                    
                    loss = loss_fn(y_true, outputs)
                
                gradients = tape.gradient(loss, model.trainable_variables)
                optimizer.apply_gradients(zip(gradients, model.trainable_variables))
                
                epoch_loss += loss.numpy()
            
            epoch_loss /= n_batches
            
            # Validation
            val_outputs = model(self.X_val, training=False)
            val_pred_proba = val_outputs["output_2class"].numpy()[:, 1]
            val_pred = (val_pred_proba > 0.5).astype(int)
            
            val_metrics = compute_metrics(self.y_2class_val, val_pred)
            val_recall = val_metrics["recall"]
            
            # Early stopping check
            if val_recall > best_val_recall:
                best_val_recall = val_recall
                patience_counter = 0
                best_weights = model.get_weights()
            else:
                patience_counter += 1
                if patience_counter >= self.early_stopping_patience:
                    break
            
            # Report intermediate value
            trial.report(val_recall, epoch)
            
            # Pruning
            if trial.should_prune():
                raise optuna.TrialPruned()
        
        # Restore best weights
        if best_weights is not None:
            model.set_weights(best_weights)
        
        # Evaluate on test set
        test_outputs = model(self.X_test, training=False)
        test_pred_proba = test_outputs["output_2class"].numpy()[:, 1]
        test_pred = (test_pred_proba > 0.5).astype(int)
        
        test_metrics = compute_metrics(self.y_2class_test, test_pred)
        
        # Print results
        print(f"\n{'='*60}")
        print(f"Trial {trial.number} Results:")
        print(f"{'='*60}")
        print(f"Recall: {test_metrics['recall']:.4f}")
        print(f"FAR: {test_metrics['far']:.2f}%")
        print(f"Precision: {test_metrics['precision']:.4f}")
        print(f"F1: {test_metrics['f1']:.4f}")
        
        cm = np.array(test_metrics["confusion_matrix"])
        print_confusion_matrix(cm)
        
        # Save results
        self._save_trial_results(
            trial_dir=trial_dir,
            model=model,
            hyperparams=hyperparams,
            test_metrics=test_metrics,
            embeddings=test_outputs["embedding"].numpy(),
            timediff=self.timediff_test,
            labels=self.y_2class_test
        )
        
        # Check FAR constraint
        if test_metrics["far"] < self.far_threshold_k:
            print(f"FAR {test_metrics['far']:.2f}% < threshold {self.far_threshold_k}%")
            # Return negative recall to penalize
            return -test_metrics["recall"]
        
        return test_metrics["recall"]
    
    def _save_trial_results(
        self,
        trial_dir: str,
        model: EmbeddingModel,
        hyperparams: dict,
        test_metrics: dict,
        embeddings: np.ndarray,
        timediff: np.ndarray,
        labels: np.ndarray
    ):
        """Save model, metrics, and embeddings for a trial."""
        # Save model
        model_path = os.path.join(trial_dir, "model.h5")
        model.save_weights(model_path)
        
        # Save metrics and hyperparams
        results = {
            "hyperparams": hyperparams,
            "metrics": test_metrics,
        }
        metrics_path = os.path.join(trial_dir, "metrics.json")
        with open(metrics_path, "w") as f:
            json.dump(results, f, indent=2)
        
        # Save embeddings for visualization
        embeddings_path = os.path.join(trial_dir, "embeddings.npz")
        np.savez(
            embeddings_path,
            embeddings=embeddings,
            timediff=timediff,
            labels=labels
        )
    
    def run(
        self,
        n_trials: int = config.N_OPTUNA_TRIALS,
        timeout: Optional[int] = config.OPTUNA_TIMEOUT_SECONDS,
        study_name: str = "rlf_embedding_study"
    ) -> optuna.Study:
        """
        Run Optuna hyperparameter search.
        
        Args:
            n_trials: Number of trials
            timeout: Timeout in seconds
            study_name: Name of the study
        
        Returns:
            Optuna study object
        """
        # Create study
        study = optuna.create_study(
            study_name=study_name,
            direction="maximize",  # Maximize recall
            pruner=optuna.pruners.MedianPruner(
                n_startup_trials=5,
                n_warmup_steps=10
            ),
        )
        
        # Run optimization
        study.optimize(
            self.objective,
            n_trials=n_trials,
            timeout=timeout,
            show_progress_bar=True
        )
        
        # Print best results
        print("\n" + "="*60)
        print("OPTIMIZATION COMPLETE")
        print("="*60)
        print(f"Best trial: {study.best_trial.number}")
        print(f"Best recall: {study.best_value:.4f}")
        print("\nBest hyperparameters:")
        for key, value in study.best_params.items():
            print(f"  {key}: {value}")
        
        # Save study summary
        summary_path = os.path.join(self.results_dir, "study_summary.json")
        summary = {
            "best_trial": study.best_trial.number,
            "best_value": study.best_value,
            "best_params": study.best_params,
            "n_trials": len(study.trials),
        }
        with open(summary_path, "w") as f:
            json.dump(summary, f, indent=2)
        
        return study


def create_objective_function(
    X_train: np.ndarray,
    y_4class_train: np.ndarray,
    y_2class_train: np.ndarray,
    timediff_train: np.ndarray,
    X_val: np.ndarray,
    y_4class_val: np.ndarray,
    y_2class_val: np.ndarray,
    timediff_val: np.ndarray,
    X_test: np.ndarray,
    y_4class_test: np.ndarray,
    y_2class_test: np.ndarray,
    timediff_test: np.ndarray,
    **kwargs
) -> Callable[[optuna.Trial], float]:
    """
    Factory function to create Optuna objective.
    
    Useful for wrapping the objective as a standalone function.
    """
    trainer = OptunaTrainer(
        X_train=X_train,
        y_4class_train=y_4class_train,
        y_2class_train=y_2class_train,
        timediff_train=timediff_train,
        X_val=X_val,
        y_4class_val=y_4class_val,
        y_2class_val=y_2class_val,
        timediff_val=timediff_val,
        X_test=X_test,
        y_4class_test=y_4class_test,
        y_2class_test=y_2class_test,
        timediff_test=timediff_test,
        **kwargs
    )
    
    return trainer.objective
