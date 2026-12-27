"""Loader for the public CIC-MalMem-2022 memory-forensics dataset."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

# SHA-256 of the 58,596-row CSV used for every result in this repository.
MALMEM_SHA256 = "cc7a637a174ffe797e0af0375bce3c09561f0dc8b8115c0a6292718034f5012a"
META_COLUMNS = ["Class", "Category", "Filename"]


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_malmem(path, drop_duplicates: bool = True, verify: bool = True) -> pd.DataFrame:
    """Load CIC-MalMem-2022 and add ``label``, ``category`` and ``family``.

    ``Category`` in the raw file looks like ``Ransomware-Conti-<hash>...``;
    it is split into the malware category (Ransomware / Spyware / Trojan) and
    the family (Conti, Emotet, ...). Benign rows get family ``Benign``.
    Duplicates are judged on the feature columns and the class label, as in
    the paper's preprocessing.
    """
    path = Path(path)
    if verify and sha256(path) != MALMEM_SHA256:
        raise ValueError(f"{path} does not match the registered CIC-MalMem-2022 checksum")
    df = pd.read_csv(path)
    parts = df["Category"].str.split("-", n=2, expand=True)
    df["category"] = parts[0]
    df["family"] = parts[1].fillna("Benign")
    df["label"] = (df["Class"] == "Malware").astype(int)
    df = df.replace([np.inf, -np.inf], np.nan)
    if drop_duplicates:
        df = df.drop_duplicates(subset=feature_columns(df) + ["Class"]).reset_index(drop=True)
    return df


def feature_columns(df: pd.DataFrame) -> list[str]:
    extra = set(META_COLUMNS) | {"category", "family", "label"}
    return [c for c in df.columns if c not in extra]
