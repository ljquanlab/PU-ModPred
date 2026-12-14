"""Fixed 201 nt dataset and row-aligned structure loading."""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

SEQ_LEN = 201
MOD_TO_ID = {"m6A": 0, "m5C": 1, "A_to_I": 2}
ID_TO_MOD = {value: key for key, value in MOD_TO_ID.items()}
REQUIRED_COLUMNS = {"seqnames", "sequence", "label", "mod_name", "strand", "site_start0", "record_id"}


def normalize_sequence(sequence: str) -> str:
    text = str(sequence).strip().upper().replace("T", "U")
    text = "".join(base if base in "ACGUN" else "N" for base in text)
    if len(text) < SEQ_LEN:
        padding = SEQ_LEN - len(text)
        return "N" * (padding // 2) + text + "N" * (padding - padding // 2)
    start = (len(text) - SEQ_LEN) // 2
    return text[start:start + SEQ_LEN]


def cgr_features(sequence: str) -> np.ndarray:
    vertices = {
        "A": np.array([0.0, 0.0], dtype=np.float32),
        "C": np.array([0.0, 1.0], dtype=np.float32),
        "G": np.array([1.0, 1.0], dtype=np.float32),
        "U": np.array([1.0, 0.0], dtype=np.float32),
        "N": np.array([0.5, 0.5], dtype=np.float32),
    }
    point = np.array([0.5, 0.5], dtype=np.float32)
    coords = []
    for base in sequence:
        point = 0.5 * (point + vertices[base])
        coords.append(point.copy())
    xy = np.stack(coords)
    return (xy[:, 1:2] - xy[:, 0:1]).astype(np.float32)


def sequence_onehot(sequence: str) -> np.ndarray:
    encoded = np.zeros((SEQ_LEN, 4), dtype=np.float32)
    alphabet = {"A": 0, "C": 1, "G": 2, "U": 3}
    for index, base in enumerate(sequence):
        if base in alphabet:
            encoded[index, alphabet[base]] = 1.0
    return encoded


class RNAModDataset(Dataset):
    """Concatenate splits while retaining each split's original cache row."""

    def __init__(self, parquet_paths: Sequence[str | Path], target_mod: str | None = None,
                 struct_root: str | Path | None = None, load_structure: bool = True,
                 verbose: bool = True) -> None:
        frames, structures = [], []
        for path_arg in parquet_paths:
            path = Path(path_arg)
            if not path.is_file():
                raise FileNotFoundError(path)
            mod_name = path.parent.name
            split = path.stem.removesuffix("_501")
            if mod_name not in MOD_TO_ID or split not in {"Train", "Val", "Test"}:
                raise ValueError(f"Unexpected dataset path: {path}")
            frame = pd.read_parquet(path).copy()
            missing = REQUIRED_COLUMNS - set(frame.columns)
            if missing:
                raise ValueError(f"{path}: missing columns {sorted(missing)}")
            if frame["record_id"].isna().any():
                raise ValueError(f"{path}: missing record_id")
            if not frame["mod_name"].eq(mod_name).all():
                raise ValueError(f"{path}: mod_name does not match directory")
            if not frame["sequence"].map(lambda value: isinstance(value, str) and len(value) == 501).all():
                raise ValueError(f"{path}: every sequence must contain 501 nt")
            frame["_cache_source"] = len(structures)
            frame["_cache_row"] = np.arange(len(frame), dtype=np.int64)
            frames.append(frame)
            if load_structure:
                if struct_root is None:
                    raise ValueError("struct_root is required")
                cache_path = Path(struct_root) / mod_name / f"{split}_201.npy"
                if not cache_path.is_file():
                    raise FileNotFoundError(cache_path)
                matrix = np.load(cache_path, mmap_mode="r", allow_pickle=False)
                expected = (len(frame), SEQ_LEN, SEQ_LEN)
                if matrix.shape != expected:
                    raise ValueError(f"{cache_path}: shape {matrix.shape}, expected {expected}")
                if matrix.dtype not in (np.dtype("float16"), np.dtype("float32")):
                    raise TypeError(f"{cache_path}: expected float16/float32, got {matrix.dtype}")
                structures.append(matrix)
            else:
                structures.append(None)
        if not frames:
            raise ValueError("No parquet files supplied")
        frame = pd.concat(frames, ignore_index=True)
        if target_mod is not None and target_mod != "all":
            if target_mod not in MOD_TO_ID:
                raise ValueError(f"Unknown modification: {target_mod}")
            frame = frame[frame["mod_name"].eq(target_mod)].reset_index(drop=True)
        if frame.empty or not frame["label"].isin([0, 1]).all():
            raise ValueError("Dataset is empty or labels are not binary")
        frame["sequence"] = frame["sequence"].map(normalize_sequence)
        frame["mod_id"] = frame["mod_name"].map(MOD_TO_ID).astype(int)
        self.df = frame
        self.structure_arrays = structures
        self.cgr = np.stack([
            np.concatenate((cgr_features(seq), sequence_onehot(seq)), axis=1)
            for seq in frame["sequence"]
        ]).astype(np.float32)
        self.local_feature_dim = 5
        self.seq_len = SEQ_LEN
        if verbose:
            print(f"[DATASET] rows={len(frame)} files={[str(p) for p in parquet_paths]}")

    def __len__(self) -> int:
        return len(self.df)

    def get_stratify_labels(self) -> np.ndarray:
        return self.df["label"].astype(str).to_numpy()

    @staticmethod
    def _record_id(row: pd.Series) -> str:
        return str(row["record_id"])

    def __getitem__(self, index: int) -> dict:
        row = self.df.iloc[index]
        item = {
            "sequence": row["sequence"],
            "cgr": torch.from_numpy(self.cgr[index]),
            "label": torch.tensor(float(row["label"]), dtype=torch.float32),
            "mod_id": torch.tensor(int(row["mod_id"]), dtype=torch.long),
            "record_id": self._record_id(row),
            "seqnames": str(row["seqnames"]),
            "dataset_index": torch.tensor(index, dtype=torch.long),
        }
        matrix = self.structure_arrays[int(row["_cache_source"])]
        if matrix is not None:
            item["structure"] = torch.from_numpy(
                np.array(matrix[int(row["_cache_row"])], dtype=np.float32, copy=True)
            )
        return item


def collate_fn(batch: list[dict]) -> dict:
    output = {
        "sequence": [item["sequence"] for item in batch],
        "cgr": torch.stack([item["cgr"] for item in batch]),
        "label": torch.stack([item["label"] for item in batch]),
        "mod_id": torch.stack([item["mod_id"] for item in batch]),
        "record_id": [item["record_id"] for item in batch],
        "seqnames": [item["seqnames"] for item in batch],
        "dataset_index": torch.stack([item["dataset_index"] for item in batch]),
    }
    if "structure" in batch[0]:
        output["structure"] = torch.stack([item["structure"] for item in batch])
    return output
