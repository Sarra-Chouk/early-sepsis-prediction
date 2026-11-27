"""Seven-vital graph masks used for the documented topology comparisons."""

from itertools import combinations

import numpy as np
import pandas as pd
import torch

from src.features.model_inputs import VITAL_SIGNS

N_VITALS = len(VITAL_SIGNS)
GRAPH_SEED = 2026
TOPOLOGY_LABELS = {
    "k1": "k=1",
    "k2": "k=2",
    "k3": "k=3",
    "k4": "k=4",
    "full": "Fully connected",
    "random": "Random",
    "self_loop": "Self-loops",
}


def training_correlations(patients, features):
    """Estimate Pearson correlations between the seven raw training vitals.

    Args:
        patients (Sequence[tuple[np.ndarray, np.ndarray]]): Training (feature array,
            label array) pairs with missing measurements left as NaN.
        features (list[str]): Ordered input columns that locate the raw vital sign
            channels.

    Returns:
        pd.DataFrame: Labelled Pearson correlation matrix using at least 100 paired
            observations per entry.
    """
    indices = [features.index(vital) for vital in VITAL_SIGNS]
    raw = np.concatenate([x[:, indices] for x, _ in patients])
    return pd.DataFrame(raw, columns=VITAL_SIGNS).corr(method="pearson", min_periods=100)


def correlation_adjacency(correlations, k):
    """Build a symmetric graph from each vital's strongest absolute correlations.

    Args:
        correlations (pd.DataFrame): Pearson correlation matrix indexed and labelled by
            vital sign.
        k (int): Maximum number of neighbors each vital nominates before symmetrization.

    Returns:
        torch.Tensor: Boolean adjacency tensor in vital-sign order with a self-loop at
            every node.
    """
    adjacency = torch.eye(N_VITALS, dtype=torch.bool)
    for i, vital in enumerate(VITAL_SIGNS):
        neighbors = correlations[vital].drop(vital).dropna().abs().nlargest(k)
        for neighbor in neighbors.index:
            j = VITAL_SIGNS.index(neighbor)
            adjacency[i, j] = True
            adjacency[j, i] = True
    return adjacency


def build_topologies(correlations):
    """Construct all seven controlled V4 topology masks.

    The random graph uses the fixed graph seed and the k=2 undirected edge count.

    Args:
        correlations (pd.DataFrame): Labelled training-set Pearson correlation matrix.

    Returns:
        dict[str, torch.Tensor]: Mapping with k=1 through k=4, full, random, and
            self-loop-only Boolean masks.
    """
    masks = {f"k{k}": correlation_adjacency(correlations, k) for k in range(1, 5)}
    masks["full"] = torch.ones(N_VITALS, N_VITALS, dtype=torch.bool)
    pairs = list(combinations(range(N_VITALS), 2))
    rng = np.random.default_rng(GRAPH_SEED)
    mask = torch.eye(N_VITALS, dtype=torch.bool)
    for index in rng.choice(len(pairs), size=edge_count(masks["k2"]), replace=False):
        i, j = pairs[index]
        mask[i, j] = mask[j, i] = True
    masks["random"] = mask
    masks["self_loop"] = torch.eye(N_VITALS, dtype=torch.bool)
    return masks


def edge_count(mask):
    """Count undirected non-self edges in a symmetric mask.

    Args:
        mask (torch.Tensor): Square Boolean adjacency tensor.

    Returns:
        int: Number of edges in the strict upper triangle.
    """
    return int(torch.triu(mask, diagonal=1).sum())
