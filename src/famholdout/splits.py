"""Train/test splits in which whole malware groups are withheld from training."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


@dataclass
class Split:
    name: str  # the withheld family / category, or "in-distribution"
    train_idx: np.ndarray
    test_idx: np.ndarray


def benign_split(df: pd.DataFrame, test_size: float = 0.2, seed: int = 42):
    """Fixed benign train/test partition shared by every scenario."""
    benign = np.flatnonzero(df["label"].to_numpy() == 0)
    return train_test_split(benign, test_size=test_size, random_state=seed)


def group_holdout_splits(df: pd.DataFrame, group_col: str, seed: int = 42, test_size: float = 0.2):
    """Yield one split per malware group (family or category).

    Training data: benign-train + every malware sample NOT in the group.
    Test data:     benign-test  + every malware sample in the group.
    No sample of the withheld group is ever seen in training.
    """
    b_train, b_test = benign_split(df, test_size, seed)
    malware = df["label"].to_numpy() == 1
    groups = df[group_col].to_numpy()
    for g in sorted(set(groups[malware])):
        held = np.flatnonzero(malware & (groups == g))
        kept = np.flatnonzero(malware & (groups != g))
        yield Split(g, np.concatenate([b_train, kept]), np.concatenate([b_test, held]))


def in_distribution_split(df: pd.DataFrame, seed: int = 42, test_size: float = 0.2) -> Split:
    """Conventional split: every family appears in both train and test."""
    b_train, b_test = benign_split(df, test_size, seed)
    malware = np.flatnonzero(df["label"].to_numpy() == 1)
    m_train, m_test = train_test_split(
        malware, test_size=test_size, random_state=seed, stratify=df["family"].to_numpy()[malware]
    )
    return Split("in-distribution", np.concatenate([b_train, m_train]), np.concatenate([b_test, m_test]))
