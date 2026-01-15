# =============================================================================
# Configuration for Online RLF Prediction System
# All hyperparameters as variables - no hardcoded values
# =============================================================================

# =============================================================================
# Data Configuration
# =============================================================================
# Timestamp conversion: 15625 frc units = 1 second
FRC_UNITS_PER_SECOND = 15625

# Column names in the dataset
TIMESTAMP_COLUMN = "frc_64us_10"
TIMEDIFF_COLUMN = "frc_diff"
LABEL_COLUMN = "rlf_reason"

# Label mapping
# Original: 0, 1, 2 = RLF types; 3 = Normal
# Binary: 1 = RLF (original 0,1,2); 0 = Normal (original 3)
NUM_CLASSES_FULL = 4
NUM_CLASSES_BINARY = 2
RLF_CLASSES = [0, 1, 2]  # Classes that represent RLF
NORMAL_CLASS = 3

# Input shape (already flattened in CSV)
# Original: (T=35, C=10) -> flattened: 350
NUM_TIME_STEPS = 35
NUM_CHANNELS = 10
INPUT_DIM = NUM_TIME_STEPS * NUM_CHANNELS  # 350

# =============================================================================
# Online KNN Configuration
# =============================================================================
MAX_KNN_SAMPLES = 500
K_NEIGHBORS = 5
DELAY_WINDOW_SEC = 0.9
DELAY_WINDOW_FRC = int(DELAY_WINDOW_SEC * FRC_UNITS_PER_SECOND)  # ~14062

# Class balance in storage (prioritize RLF since it's minority)
RLF_STORAGE_RATIO = 0.7  # 70% RLF, 30% Normal

# =============================================================================
# Advanced Online KNN Configuration
# =============================================================================
# Hard Negative Mining
HARD_NEGATIVE_THRESHOLD = 0.3  # p_rlf > this = confusing normal sample
EASY_SAMPLE_KEEP_PROB = 0.05  # Small chance to keep easy samples

# Time Decay Weighting
TIME_DECAY_LAMBDA = 0.0001  # Decay rate (higher = faster fade)

# Synthetic Augmentation (SMOTE-like)
SYNTHETIC_NOISE_STD = 0.01  # Noise level for synthetic RLF
NUM_SYNTHETIC_PER_RLF = 2  # Number of synthetic samples per real RLF

# Concept Drift Detection
DRIFT_WINDOW_SIZE = 100  # Recent predictions to track
DRIFT_ACCURACY_THRESHOLD = 0.6  # Accuracy below this triggers drift response

# =============================================================================
# Embedding Model Configuration
# =============================================================================
EMBEDDING_DIM_MAX = 16
EMBEDDING_DIM_DEFAULT = 16

# Hidden layer options for Optuna search
HIDDEN_LAYERS_OPTIONS = [1, 2, 3]
HIDDEN_UNITS_OPTIONS = [64, 128, 256, 512]

# Activation and regularization
DROPOUT_MIN = 0.1
DROPOUT_MAX = 0.5

# =============================================================================
# Training Configuration
# =============================================================================
BATCH_SIZE = 64
MAX_EPOCHS = 200
EARLY_STOPPING_PATIENCE = 5
LEARNING_RATE_MIN = 1e-4
LEARNING_RATE_MAX = 1e-2
LEARNING_RATE_DEFAULT = 0.001

# Train/Val/Test split ratios
TRAIN_RATIO = 0.7
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# =============================================================================
# Loss Weights Configuration
# =============================================================================
CLASSIFICATION_WEIGHT_DEFAULT = 1.0
CONTRASTIVE_WEIGHT_DEFAULT = 0.5
TIMEDIFF_WEIGHT_DEFAULT = 0.3

# Loss weight ranges for Optuna
CLASSIFICATION_WEIGHT_MIN = 0.5
CLASSIFICATION_WEIGHT_MAX = 2.0
CONTRASTIVE_WEIGHT_MIN = 0.1
CONTRASTIVE_WEIGHT_MAX = 1.0
TIMEDIFF_WEIGHT_MIN = 0.1
TIMEDIFF_WEIGHT_MAX = 1.0

# Contrastive loss temperature
CONTRASTIVE_TEMPERATURE = 0.5

# Time-diff loss margin (samples ~1.2 sec apart with distinct labels)
TIMEDIFF_MARGIN_SEC = 1.2
TIMEDIFF_MARGIN_FRC = int(TIMEDIFF_MARGIN_SEC * FRC_UNITS_PER_SECOND)
TIMEDIFF_TAU = 0.5  # Temperature for time-diff weighting

# =============================================================================
# Optuna Configuration
# =============================================================================
N_OPTUNA_TRIALS = 50
OPTUNA_TIMEOUT_SECONDS = None  # No timeout by default

# Constraint: False Alarm Rate must be above k%
FAR_THRESHOLD_K = 2  # Percent

# =============================================================================
# Output Configuration
# =============================================================================
RESULTS_DIR = "results"
TRIAL_DIR_PREFIX = "trial_"

# Visualization settings
TSNE_PERPLEXITY = 30
TSNE_N_ITER = 1000
UMAP_N_NEIGHBORS = 15
UMAP_MIN_DIST = 0.1

# =============================================================================
# Excluded features (from baseline.py)
# =============================================================================
EXCLUDED_FEATURES = [
    "frc_64us_10",
    "frc_64us_1",
    "file_source_10",
    "file_source_1",
    "pci_1", "pci_2", "pci_3", "pci_4", "pci_5",
    "pci_6", "pci_7", "pci_8", "pci_9", "pci_10",
]

# Keywords to filter out from features
FILTER_KEYWORDS = [
    "total_ack", "_rb", "duplex", "is_static",
    "ack_ratio", "bw", "freq", "dl_mcs_idx", "pci",
]

# =============================================================================
# Sampling Configuration (from baseline.py)
# =============================================================================
SAMPLING_METHOD = "v1"  # "v1" or "v3"
V3_WINDOW_SIZE = 60
V3_STEP = 50
V3_RLF_WINDOW_STEP = [30]
V3_MODE = "rlf_keep"
