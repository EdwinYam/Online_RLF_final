# =============================================================================
# Embedding Visualization with Time-diff Information
# =============================================================================

import os
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.manifold import TSNE
from typing import Optional
import config


def reduce_dimensionality(
    embeddings: np.ndarray,
    method: str = "tsne",
    perplexity: int = config.TSNE_PERPLEXITY,
    n_iter: int = config.TSNE_N_ITER,
    n_neighbors: int = config.UMAP_N_NEIGHBORS,
    min_dist: float = config.UMAP_MIN_DIST,
    random_state: int = 42
) -> np.ndarray:
    """
    Reduce embedding dimensionality to 2D for visualization.
    
    Args:
        embeddings: Array of shape (N, embedding_dim)
        method: "tsne" or "umap"
        perplexity: t-SNE perplexity
        n_iter: t-SNE iterations
        n_neighbors: UMAP n_neighbors
        min_dist: UMAP min_dist
        random_state: Random seed
    
    Returns:
        2D embeddings array of shape (N, 2)
    """
    if method == "tsne":
        reducer = TSNE(
            n_components=2,
            perplexity=min(perplexity, len(embeddings) - 1),
            n_iter=n_iter,
            random_state=random_state,
            verbose=1
        )
        return reducer.fit_transform(embeddings)
    
    elif method == "umap":
        try:
            import umap
            reducer = umap.UMAP(
                n_components=2,
                n_neighbors=n_neighbors,
                min_dist=min_dist,
                random_state=random_state
            )
            return reducer.fit_transform(embeddings)
        except ImportError:
            print("UMAP not installed, falling back to t-SNE")
            return reduce_dimensionality(
                embeddings, method="tsne",
                perplexity=perplexity, n_iter=n_iter,
                random_state=random_state
            )
    else:
        raise ValueError(f"Unknown method: {method}")


def normalize_timediff_for_lightness(
    timediff: np.ndarray,
    frc_per_sec: int = config.FRC_UNITS_PER_SECOND
) -> np.ndarray:
    """
    Normalize time-diff to [0, 1] range for lightness mapping.
    
    Closer to RLF (smaller timediff) → lighter color.
    
    Args:
        timediff: Time diff in frc units (can contain NaN)
        frc_per_sec: FRC units per second
    
    Returns:
        Normalized values in [0, 1], NaN replaced with 0 (darkest)
    """
    # Convert to seconds
    timediff_sec = timediff / frc_per_sec
    
    # Handle NaN: set to max value (far from RLF = dark)
    max_val = 10.0  # Max seconds to consider
    timediff_sec = np.where(np.isnan(timediff_sec), max_val, timediff_sec)
    timediff_sec = np.clip(timediff_sec, 0, max_val)
    
    # Invert so that closer = lighter (higher value)
    lightness = 1.0 - (timediff_sec / max_val)
    
    return lightness


def create_embedding_visualization(
    embeddings: np.ndarray,
    labels: np.ndarray,
    timediff: np.ndarray,
    output_path: str,
    title: str = "Embedding Visualization",
    method: str = "tsne",
    sample_indices: Optional[np.ndarray] = None
) -> str:
    """
    Create interactive embedding visualization with Plotly.
    
    Features:
    - 2D projection of embeddings
    - Color by class label
    - Lightness by time-diff (closer to RLF = lighter)
    - Hover info with sample details
    
    Args:
        embeddings: High-dimensional embeddings (N, embedding_dim)
        labels: Binary labels (0=Normal, 1=RLF)
        timediff: Time diff to nearest RLF in frc units
        output_path: Path to save HTML file
        title: Plot title
        method: Dimensionality reduction method
        sample_indices: Optional sample indices for hover info
    
    Returns:
        Path to saved HTML file
    """
    # Reduce to 2D
    print(f"Reducing {embeddings.shape[0]} embeddings to 2D using {method}...")
    embeddings_2d = reduce_dimensionality(embeddings, method=method)
    
    # Normalize timediff for lightness
    lightness = normalize_timediff_for_lightness(timediff)
    
    # Convert timediff to seconds for display
    timediff_sec = timediff / config.FRC_UNITS_PER_SECOND
    timediff_sec = np.where(np.isnan(timediff_sec), -1, timediff_sec)  # -1 for NaN
    
    # Create DataFrame for Plotly
    import pandas as pd
    
    if sample_indices is None:
        sample_indices = np.arange(len(embeddings))
    
    df = pd.DataFrame({
        "x": embeddings_2d[:, 0],
        "y": embeddings_2d[:, 1],
        "label": ["RLF" if l == 1 else "Normal" for l in labels],
        "label_int": labels,
        "timediff_sec": timediff_sec,
        "lightness": lightness,
        "sample_idx": sample_indices,
    })
    
    # Create color with lightness adjustment
    # RLF: Red variants, Normal: Blue variants
    colors_rlf = []
    colors_normal = []
    
    for l in lightness:
        # HSL to RGB-like adjustment
        # Lighter = higher lightness value
        l_val = 0.3 + 0.5 * l  # Lightness from 0.3 to 0.8
        colors_rlf.append(f"hsl(0, 70%, {l_val*100:.0f}%)")  # Red
        colors_normal.append(f"hsl(220, 70%, {l_val*100:.0f}%)")  # Blue
    
    df["color"] = [
        colors_rlf[i] if labels[i] == 1 else colors_normal[i]
        for i in range(len(labels))
    ]
    
    # Create figure
    fig = go.Figure()
    
    # Add traces for each class
    for label_name, label_val, base_color in [("Normal", 0, "blue"), ("RLF", 1, "red")]:
        mask = df["label_int"] == label_val
        subset = df[mask]
        
        fig.add_trace(go.Scatter(
            x=subset["x"],
            y=subset["y"],
            mode="markers",
            name=label_name,
            marker=dict(
                size=8,
                color=subset["color"],
                line=dict(width=0.5, color="white"),
                opacity=0.7
            ),
            text=[
                f"Sample: {idx}<br>"
                f"Label: {label}<br>"
                f"Time to RLF: {td:.2f}s" if td >= 0 else
                f"Sample: {idx}<br>"
                f"Label: {label}<br>"
                f"Time to RLF: N/A (far)"
                for idx, label, td in zip(
                    subset["sample_idx"],
                    subset["label"],
                    subset["timediff_sec"]
                )
            ],
            hoverinfo="text"
        ))
    
    # Add colorbar for time-diff reference
    fig.add_trace(go.Scatter(
        x=[None],
        y=[None],
        mode="markers",
        marker=dict(
            colorscale=[
                [0, "hsl(0, 0%, 30%)"],  # Dark = far from RLF
                [1, "hsl(0, 0%, 80%)"]   # Light = close to RLF
            ],
            showscale=True,
            cmin=0,
            cmax=10,
            colorbar=dict(
                title="Time to RLF (sec)",
                tickvals=[0, 2, 5, 10],
                ticktext=["0 (close)", "2", "5", "10+ (far)"],
                x=1.02
            )
        ),
        showlegend=False
    ))
    
    # Update layout
    fig.update_layout(
        title=dict(
            text=title,
            x=0.5,
            font=dict(size=16)
        ),
        xaxis=dict(
            title=f"{method.upper()} Dimension 1",
            showgrid=True,
            gridcolor="lightgray"
        ),
        yaxis=dict(
            title=f"{method.upper()} Dimension 2",
            showgrid=True,
            gridcolor="lightgray"
        ),
        legend=dict(
            title="Class",
            x=1.15,
            y=1
        ),
        template="plotly_white",
        width=1000,
        height=700,
        hovermode="closest"
    )
    
    # Add annotation explaining lightness
    fig.add_annotation(
        text="Lighter = closer to RLF event",
        xref="paper",
        yref="paper",
        x=0.02,
        y=-0.12,
        showarrow=False,
        font=dict(size=10, color="gray")
    )
    
    # Save
    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else ".", exist_ok=True)
    fig.write_html(output_path)
    print(f"Visualization saved to: {output_path}")
    
    return output_path


def create_trial_visualization(
    trial_dir: str,
    title_prefix: str = "Trial"
) -> str:
    """
    Create visualization for a trial from saved embeddings.
    
    Args:
        trial_dir: Path to trial directory containing embeddings.npz
        title_prefix: Prefix for plot title
    
    Returns:
        Path to saved HTML file
    """
    embeddings_path = os.path.join(trial_dir, "embeddings.npz")
    
    if not os.path.exists(embeddings_path):
        raise FileNotFoundError(f"Embeddings not found at {embeddings_path}")
    
    data = np.load(embeddings_path)
    embeddings = data["embeddings"]
    timediff = data["timediff"]
    labels = data["labels"]
    
    trial_name = os.path.basename(trial_dir)
    output_path = os.path.join(trial_dir, "embedding_viz.html")
    
    return create_embedding_visualization(
        embeddings=embeddings,
        labels=labels,
        timediff=timediff,
        output_path=output_path,
        title=f"{title_prefix} {trial_name} - Embedding Visualization"
    )


def create_all_trial_visualizations(results_dir: str = config.RESULTS_DIR):
    """
    Create visualizations for all trials in results directory.
    
    Args:
        results_dir: Path to results directory
    """
    trial_dirs = [
        d for d in os.listdir(results_dir)
        if d.startswith(config.TRIAL_DIR_PREFIX) and
        os.path.isdir(os.path.join(results_dir, d))
    ]
    
    print(f"Found {len(trial_dirs)} trials")
    
    for trial_dir_name in sorted(trial_dirs):
        trial_dir = os.path.join(results_dir, trial_dir_name)
        try:
            create_trial_visualization(trial_dir)
        except Exception as e:
            print(f"Error creating visualization for {trial_dir_name}: {e}")
