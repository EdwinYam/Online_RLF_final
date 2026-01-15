# Online RLF Prediction System

A system for predicting Radio Link Failure (RLF) using Online KNN with streaming data and a TensorFlow embedding model trained via Optuna hyperparameter search.

## Features

- **Online KNN** with streaming data and delayed labeling (0.9 sec constraint)
- **MLP Embedding Model** with dual classification heads (4-class and 2-class)
- **Multi-task Losses**: Classification, Contrastive, and Time-diff Aware
- **Optuna Hyperparameter Search** with FAR constraint optimization
- **Interactive Visualization** of embeddings with time-diff information

## Installation

```bash
pip install -r requirements.txt
```

## Quick Start

### Train with Synthetic Data (Testing)

```bash
python main.py --synthetic --n-trials 5 --epochs 50
```

### Train with Real Data

```bash
python main.py --csv-paths path/to/data1.csv path/to/data2.csv --n-trials 50
```

### Demo Online KNN

```bash
python demo_online_knn.py --n-samples 1000
```

## Project Structure

```
Online_RLF/
├── config.py              # Configuration (all hyperparameters)
├── online_knn.py          # Online KNN with delayed labeling
├── model.py               # TensorFlow MLP embedding model
├── losses.py              # Custom loss functions
├── data_loader.py         # Data loading utilities
├── train_optuna.py        # Optuna training pipeline
├── visualize.py           # Embedding visualization
├── main.py                # Training entry point
├── demo_online_knn.py     # Online KNN demo
├── baseline.py            # Original baseline (reference)
├── requirements.txt       # Dependencies
├── tests/
│   └── test_online_knn.py # Unit tests
└── results/               # Training outputs
    └── trial_N/
        ├── model.h5
        ├── metrics.json
        └── embedding_viz.html
```

## Data Format

- **Input**: CSV with flattened T×C features (35 time steps × 10 channels)
- **Labels**: `rlf_reason` column (0,1,2 = RLF types, 3 = Normal)
- **Timestamp**: `frc_64us_10` column (15625 units = 1 second)
- **Time-diff**: `frc_diff` column (time to nearest future RLF, can be NaN)

## Key Configuration (config.py)

| Parameter | Default | Description |
|-----------|---------|-------------|
| `MAX_KNN_SAMPLES` | 500 | Max samples in KNN storage |
| `DELAY_WINDOW_SEC` | 0.9 | Delay before label is known |
| `FAR_THRESHOLD_K` | 2 | Min FAR percentage constraint |
| `EMBEDDING_DIM_MAX` | 16 | Max embedding dimension |

## Running Tests

```bash
python -m pytest tests/ -v
```
