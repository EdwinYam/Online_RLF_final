# =============================================================================
# MLP Embedding Model for RLF Prediction (TensorFlow)
# =============================================================================

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Model
from typing import List, Tuple, Optional
import config


def create_embedding_model(
    input_dim: int = config.INPUT_DIM,
    embedding_dim: int = config.EMBEDDING_DIM_DEFAULT,
    hidden_units: List[int] = None,
    dropout_rate: float = 0.3,
    num_classes_full: int = config.NUM_CLASSES_FULL,
    num_classes_binary: int = config.NUM_CLASSES_BINARY,
) -> Tuple[Model, Model]:
    """
    Create MLP embedding model with dual classification heads.
    
    Architecture:
        Input (flattened T×C) 
        → Hidden Layers (MLP)
        → Embedding Layer (dim ≤ 16)
        → [4-class head, 2-class head]
    
    Args:
        input_dim: Input dimension (default: 350 for 35×10)
        embedding_dim: Embedding layer dimension
        hidden_units: List of hidden layer units, e.g. [256, 128]
        dropout_rate: Dropout rate for regularization
        num_classes_full: Number of classes for full classification (4)
        num_classes_binary: Number of classes for binary classification (2)
    
    Returns:
        Tuple of (full_model, embedding_model)
        - full_model: Model for training with classification outputs
        - embedding_model: Model for extracting embeddings
    """
    if hidden_units is None:
        hidden_units = [256, 128]
    
    # Input layer
    inputs = layers.Input(shape=(input_dim,), name="input")
    
    # Hidden layers
    x = inputs
    for i, units in enumerate(hidden_units):
        x = layers.Dense(units, name=f"hidden_{i}")(x)
        x = layers.BatchNormalization(name=f"bn_{i}")(x)
        x = layers.ReLU(name=f"relu_{i}")(x)
        x = layers.Dropout(dropout_rate, name=f"dropout_{i}")(x)
    
    # Embedding layer
    embedding = layers.Dense(
        embedding_dim, 
        name="embedding",
        activation=None  # Linear activation for embeddings
    )(x)
    embedding_normalized = layers.Lambda(
        lambda e: tf.math.l2_normalize(e, axis=1),
        name="embedding_normalized"
    )(embedding)
    
    # Classification heads
    # 4-class head (RLF types 0,1,2 + Normal 3)
    output_4class = layers.Dense(
        num_classes_full,
        activation="softmax",
        name="output_4class"
    )(embedding)
    
    # 2-class head (RLF vs Normal)
    output_2class = layers.Dense(
        num_classes_binary,
        activation="softmax", 
        name="output_2class"
    )(embedding)
    
    # Full model for training
    full_model = Model(
        inputs=inputs,
        outputs={
            "output_4class": output_4class,
            "output_2class": output_2class,
            "embedding": embedding_normalized
        },
        name="rlf_embedding_model"
    )
    
    # Embedding model for inference
    embedding_model = Model(
        inputs=inputs,
        outputs=embedding_normalized,
        name="embedding_extractor"
    )
    
    return full_model, embedding_model


class EmbeddingModel(keras.Model):
    """
    Custom Keras model with multiple outputs for multi-task learning.
    
    This allows more flexible training with custom loss functions
    including contrastive and time-diff aware losses.
    """
    
    def __init__(
        self,
        input_dim: int = config.INPUT_DIM,
        embedding_dim: int = config.EMBEDDING_DIM_DEFAULT,
        hidden_units: List[int] = None,
        dropout_rate: float = 0.3,
        num_classes_full: int = config.NUM_CLASSES_FULL,
        num_classes_binary: int = config.NUM_CLASSES_BINARY,
        **kwargs
    ):
        super().__init__(**kwargs)
        
        if hidden_units is None:
            hidden_units = [256, 128]
        
        self.input_dim = input_dim
        self.embedding_dim = embedding_dim
        self.hidden_units_config = hidden_units
        self.dropout_rate = dropout_rate
        self.num_classes_full = num_classes_full
        self.num_classes_binary = num_classes_binary
        
        # Build layers
        self.hidden_layers = []
        for i, units in enumerate(hidden_units):
            self.hidden_layers.append(layers.Dense(units, name=f"hidden_{i}"))
            self.hidden_layers.append(layers.BatchNormalization(name=f"bn_{i}"))
            self.hidden_layers.append(layers.ReLU(name=f"relu_{i}"))
            self.hidden_layers.append(layers.Dropout(dropout_rate, name=f"dropout_{i}"))
        
        self.embedding_layer = layers.Dense(
            embedding_dim, 
            activation=None,
            name="embedding"
        )
        
        self.output_4class = layers.Dense(
            num_classes_full,
            activation="softmax",
            name="output_4class"
        )
        
        self.output_2class = layers.Dense(
            num_classes_binary,
            activation="softmax",
            name="output_2class"
        )
    
    def call(self, inputs, training=False):
        x = inputs
        
        for layer in self.hidden_layers:
            if isinstance(layer, layers.Dropout):
                x = layer(x, training=training)
            elif isinstance(layer, layers.BatchNormalization):
                x = layer(x, training=training)
            else:
                x = layer(x)
        
        # Embedding
        embedding = self.embedding_layer(x)
        embedding_normalized = tf.math.l2_normalize(embedding, axis=1)
        
        # Classification outputs
        out_4class = self.output_4class(embedding)
        out_2class = self.output_2class(embedding)
        
        return {
            "output_4class": out_4class,
            "output_2class": out_2class,
            "embedding": embedding_normalized
        }
    
    def get_embedding(self, inputs):
        """Extract only the embedding for inference."""
        outputs = self(inputs, training=False)
        return outputs["embedding"]
    
    def get_config(self):
        config_dict = super().get_config()
        config_dict.update({
            "input_dim": self.input_dim,
            "embedding_dim": self.embedding_dim,
            "hidden_units": self.hidden_units_config,
            "dropout_rate": self.dropout_rate,
            "num_classes_full": self.num_classes_full,
            "num_classes_binary": self.num_classes_binary,
        })
        return config_dict
    
    @classmethod
    def from_config(cls, config_dict):
        return cls(**config_dict)


def build_model_from_trial(trial) -> Tuple[EmbeddingModel, dict]:
    """
    Build model configuration from Optuna trial.
    
    Args:
        trial: Optuna trial object
    
    Returns:
        Tuple of (model, hyperparams_dict)
    """
    # Sample hyperparameters
    embedding_dim = trial.suggest_categorical(
        "embedding_dim", 
        [4, 8, 12, 16]
    )
    
    n_hidden_layers = trial.suggest_int(
        "n_hidden_layers",
        min(config.HIDDEN_LAYERS_OPTIONS),
        max(config.HIDDEN_LAYERS_OPTIONS)
    )
    
    hidden_units = []
    for i in range(n_hidden_layers):
        units = trial.suggest_categorical(
            f"hidden_units_{i}",
            config.HIDDEN_UNITS_OPTIONS
        )
        hidden_units.append(units)
    
    dropout_rate = trial.suggest_float(
        "dropout_rate",
        config.DROPOUT_MIN,
        config.DROPOUT_MAX
    )
    
    learning_rate = trial.suggest_float(
        "learning_rate",
        config.LEARNING_RATE_MIN,
        config.LEARNING_RATE_MAX,
        log=True
    )
    
    # Build model
    model = EmbeddingModel(
        embedding_dim=embedding_dim,
        hidden_units=hidden_units,
        dropout_rate=dropout_rate
    )
    
    hyperparams = {
        "embedding_dim": embedding_dim,
        "n_hidden_layers": n_hidden_layers,
        "hidden_units": hidden_units,
        "dropout_rate": dropout_rate,
        "learning_rate": learning_rate,
    }
    
    return model, hyperparams
