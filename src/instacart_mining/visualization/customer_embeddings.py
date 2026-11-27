"""Compute training-only customer embeddings for visual comparison."""

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from umap import UMAP

from instacart_mining.features.customer_scaling import scale_customer_features

TSNE_PERPLEXITY = 30
TSNE_ITERATIONS = 1_000
UMAP_NEIGHBORS = 30
UMAP_MIN_DIST = 0.1


def prepare_training_sample(
    features: pd.DataFrame,
    splits: pd.Series,
    log_features: list[str],
    sample_size: int,
    seed: int,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Fit scaling on the training profiles and draw a sample without replacement."""
    train = features.loc[splits.index[splits.eq("train")]]
    if not 1 <= sample_size <= len(train):
        raise ValueError("Sample size must be between 1 and the number of training customers.")

    scaled = scale_customer_features(train, train.index, log_features)
    positions = np.random.default_rng(seed).choice(len(train), size=sample_size, replace=False)
    return train.iloc[positions], scaled.iloc[positions].to_numpy()


def embed_customers(
    sample: np.ndarray, seed: int
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Fit PCA, t-SNE, and UMAP to the same standardized training sample."""
    pca = PCA(n_components=2, svd_solver="full")
    tsne = TSNE(
        n_components=2,
        perplexity=TSNE_PERPLEXITY,
        max_iter=TSNE_ITERATIONS,
        init="pca",
        learning_rate="auto",
        random_state=seed,
        n_jobs=1,
    )
    umap = UMAP(
        n_components=2,
        n_neighbors=UMAP_NEIGHBORS,
        min_dist=UMAP_MIN_DIST,
        metric="euclidean",
        compatibility_layout=True,
        random_state=seed,
        n_jobs=1,
    )
    points = {
        "PCA": pca.fit_transform(sample),
        "t-SNE": tsne.fit_transform(sample),
        "UMAP": umap.fit_transform(sample),
    }
    return points, pca.explained_variance_ratio_
