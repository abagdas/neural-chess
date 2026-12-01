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
    """High-throughput batch loader over compact (~70 bytes/position) tensors.

    When `preload_device` is a CUDA device, the entire compact dataset (~210 MB for 3M positions)
    stays resident in GPU VRAM so shuffling and batch slicing execute at GPU memory bandwidth
    with zero CPU-to-GPU transfer overhead. When kept on CPU, tensors are pre-pinned once
    instead of calling `pin_memory()` on every batch.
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
        preload_device: torch.device | str | None = None,
    ):
        root = Path(data_dir)
        pieces_np = np.load(root / f"{split}_pieces.npy")
        meta_np = np.load(root / f"{split}_meta.npy")
        # Policy indices are in [0, 4671], fitting cleanly in int16 (2 bytes vs 8 bytes for int64)
        policy_np = np.load(root / f"{split}_policy.npy").astype(np.int16, copy=False)
        value_np = np.load(root / f"{split}_value.npy").astype(np.float16, copy=False)

        target_dev = (
            torch.device(preload_device)
            if preload_device is not None
            else torch.device("cpu")
        )
        self.device = target_dev

        self.pieces = torch.from_numpy(pieces_np)
        self.meta = torch.from_numpy(meta_np)
        self.policy = torch.from_numpy(policy_np)
        self.value = torch.from_numpy(value_np)

        if target_dev.type == "cuda":
            self.pieces = self.pieces.to(target_dev)
            self.meta = self.meta.to(target_dev)
            self.policy = self.policy.to(target_dev)
            self.value = self.value.to(target_dev)
            self.pin_memory = False
        else:
            self.pin_memory = bool(pin_memory) and torch.cuda.is_available()
            if self.pin_memory:
                self.pieces = self.pieces.pin_memory()
                self.meta = self.meta.pin_memory()
                self.policy = self.policy.pin_memory()
                self.value = self.value.pin_memory()

        self.num_samples = int(self.policy.shape[0])
        self.batch_size = max(1, int(batch_size))
        self.shuffle = shuffle
        # Never drop the only partial batch when the dataset is smaller than batch_size
        self.drop_last = bool(drop_last) and (self.num_samples >= self.batch_size)
        self._generator = torch.Generator(device=self.device)
        self._generator.manual_seed(seed)

    @property
    def is_on_gpu(self) -> bool:
        return self.device.type == "cuda"

    def __len__(self) -> int:
        if self.drop_last:
            return self.num_samples // self.batch_size
        return (self.num_samples + self.batch_size - 1) // self.batch_size

    def __iter__(
        self,
    ) -> Iterator[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
        if self.shuffle:
            perm = torch.randperm(
                self.num_samples,
                generator=self._generator,
                device=self.device,
            )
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
                b_policy = self.policy[idx].long()
                b_value = self.value[idx].float()
            else:
                b_pieces = self.pieces[start:end]
                b_meta = self.meta[start:end]
                b_policy = self.policy[start:end].long()
                b_value = self.value[start:end].float()

            yield b_pieces, b_meta, b_policy, b_value


def _can_preload_to_gpu(data_dir: Path, device: torch.device) -> bool:
    """Return True if the compact dataset safely fits in <=25% of currently free GPU VRAM."""
    if device.type != "cuda" or not torch.cuda.is_available():
        return False
    total_bytes = sum(
        p.stat().st_size for p in data_dir.glob("*.npy") if p.is_file()
    )
    free_bytes, _ = torch.cuda.mem_get_info(device)
    return total_bytes > 0 and total_bytes <= int(free_bytes * 0.25)


def create_dataloaders(
    data_dir: str | Path,
    batch_size: int = 1024,
    pin_memory: bool = True,
    seed: int = 42,
    preload_device: torch.device | str | None = None,
) -> dict:
    """Create train and validation loaders along with dataset metadata.

    If `preload_device` is a CUDA device and the compact dataset fits comfortably in VRAM,
    tensors are preloaded directly onto the GPU for zero-transfer training.
    """
    root = Path(data_dir)
    resolved_preload: torch.device | None = None
    if preload_device is not None:
        dev = torch.device(preload_device)
        if _can_preload_to_gpu(root, dev):
            resolved_preload = dev

    train_loader = FastTensorDataLoader(
        data_dir=root,
        split="train",
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        pin_memory=pin_memory,
        seed=seed,
        preload_device=resolved_preload,
    )
    val_loader = FastTensorDataLoader(
        data_dir=root,
        split="val",
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        pin_memory=pin_memory,
        seed=seed,
        preload_device=resolved_preload,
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
            "preloaded_gpu": train_loader.is_on_gpu,
            **meta_info,
        },
    }
