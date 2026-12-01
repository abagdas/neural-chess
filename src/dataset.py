from __future__ import annotations

import json
from pathlib import Path
from typing import Iterator

import numpy as np
import torch
from torch.utils.data import Dataset


class ChessDataset(Dataset):
    """Standard PyTorch Dataset interface for single-item indexing and testing."""

    def __init__(
        self, data_dir: str | Path, split: str = "train", in_memory: bool = True
    ):
        root = Path(data_dir)
        mmap_mode = None if in_memory else "r"
        self.pieces = np.load(root / f"{split}_pieces.npy", mmap_mode=mmap_mode)
        self.meta = np.load(root / f"{split}_meta.npy", mmap_mode=mmap_mode)
        self.policy = np.load(root / f"{split}_policy.npy", mmap_mode=mmap_mode)
        self.value = np.load(root / f"{split}_value.npy", mmap_mode=mmap_mode)

    def __len__(self) -> int:
        return int(self.policy.shape[0])

    def __getitem__(
        self, idx: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return (
            torch.from_numpy(np.array(self.pieces[idx], copy=True)),
            torch.from_numpy(np.array(self.meta[idx], copy=True)),
            torch.tensor(int(self.policy[idx]), dtype=torch.long),
            torch.tensor(float(self.value[idx]), dtype=torch.float32),
        )


class FastTensorDataLoader:
    """Zero-bottleneck in-memory batch loader over compact (~70 bytes/position) tensors.

    Holds 3M positions in ~210 MB of RAM and feeds batches without multiprocessing
    or pickle overhead on both Windows and Linux/Colab.
    """

    def __init__(
        self,
        data_dir: str | Path,
        split: str,
        batch_size: int,
        shuffle: bool = True,
        drop_last: bool = False,
        pin_memory: bool = True,
        seed: int = 42,
    ):
        root = Path(data_dir)
        self.pieces = torch.from_numpy(np.load(root / f"{split}_pieces.npy"))
        self.meta = torch.from_numpy(np.load(root / f"{split}_meta.npy"))
        self.policy = torch.from_numpy(
            np.load(root / f"{split}_policy.npy").astype(np.int64)
        )
        self.value = torch.from_numpy(
            np.load(root / f"{split}_value.npy").astype(np.float32)
        )

        self.num_samples = int(self.policy.shape[0])
        self.batch_size = max(1, int(batch_size))
        self.shuffle = shuffle
        # Never drop the only partial batch when the dataset is smaller than batch_size
        self.drop_last = bool(drop_last) and (self.num_samples >= self.batch_size)
        self.pin_memory = pin_memory and torch.cuda.is_available()
        self._generator = torch.Generator()
        self._generator.manual_seed(seed)

    def __len__(self) -> int:
        if self.drop_last:
            return self.num_samples // self.batch_size
        return (self.num_samples + self.batch_size - 1) // self.batch_size

    def __iter__(
        self,
    ) -> Iterator[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
        if self.shuffle:
            perm = torch.randperm(self.num_samples, generator=self._generator)
        else:
            perm = None

        limit = (
            (self.num_samples // self.batch_size) * self.batch_size
            if self.drop_last
            else self.num_samples
        )

        for start in range(0, limit, self.batch_size):
            end = min(start + self.batch_size, self.num_samples)
            if perm is not None:
                idx = perm[start:end]
                b_pieces = self.pieces[idx]
                b_meta = self.meta[idx]
                b_policy = self.policy[idx]
                b_value = self.value[idx]
            else:
                b_pieces = self.pieces[start:end]
                b_meta = self.meta[start:end]
                b_policy = self.policy[start:end]
                b_value = self.value[start:end]

            if self.pin_memory:
                b_pieces = b_pieces.pin_memory()
                b_meta = b_meta.pin_memory()
                b_policy = b_policy.pin_memory()
                b_value = b_value.pin_memory()

            yield b_pieces, b_meta, b_policy, b_value


def create_dataloaders(
    data_dir: str | Path,
    batch_size: int = 1024,
    pin_memory: bool = True,
    seed: int = 42,
) -> dict:
    """Create train and validation loaders along with dataset metadata."""
    root = Path(data_dir)
    train_loader = FastTensorDataLoader(
        data_dir=root,
        split="train",
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        pin_memory=pin_memory,
        seed=seed,
    )
    val_loader = FastTensorDataLoader(
        data_dir=root,
        split="val",
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        pin_memory=pin_memory,
        seed=seed,
    )

    meta_path = root / "metadata.json"
    meta_info = (
        json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    )

    return {
        "train": train_loader,
        "val": val_loader,
        "info": {
            "train_samples": train_loader.num_samples,
            "val_samples": val_loader.num_samples,
            **meta_info,
        },
    }
