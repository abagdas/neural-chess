from __future__ import annotations

from pathlib import Path
from typing import Any

import chess
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from src.encoding import (
    NUM_INPUT_CHANNELS,
    NUM_POLICY_PLANES,
    boards_to_compact_batch,
    move_to_index,
    unpack_batch_to_tensor,
)


def supports_native_bf16() -> bool:
    """Return True only when the active CUDA GPU has native hardware bfloat16 Tensor Cores (sm_80+).

    Prevents Turing GPUs such as Tesla T4 (sm_75) from falling back to slow software-emulated bf16
    when PyTorch's `is_bf16_supported()` defaults to `including_emulation=True`.
    """
    if not torch.cuda.is_available():
        return False
    major, _ = torch.cuda.get_device_capability(0)
    if major < 8:
        return False
    try:
        return bool(torch.cuda.is_bf16_supported(including_emulation=False))
    except TypeError:
        return bool(torch.cuda.is_bf16_supported())


class SEBlock(nn.Module):
    """Squeeze-and-Excitation block capturing global channel relationships across the 8x8 board."""

    def __init__(self, channels: int, reduction: int = 4):
        super().__init__()
        hidden = max(16, channels // reduction)
        self.fc1 = nn.Linear(channels, hidden)
        self.fc2 = nn.Linear(hidden, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _, _ = x.shape
        # Global average pooling: (B, C, 8, 8) -> (B, C)
        s = x.mean(dim=(2, 3))
        s = F.relu(self.fc1(s), inplace=True)
        w = torch.sigmoid(self.fc2(s)).view(b, c, 1, 1)
        return x * w


class SEResBlock(nn.Module):
    """Residual block with Squeeze-and-Excitation channel recalibration."""

    def __init__(self, channels: int, se_reduction: int = 4):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        self.se = SEBlock(channels, reduction=se_reduction)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.bn2(self.conv2(out))
        out = self.se(out)
        return F.relu(out + x, inplace=True)


class ChessResNet(nn.Module):
    """AlphaZero / Leela Chess Zero style dual-head (Policy + Value) SE-ResNet."""

    def __init__(
        self,
        num_blocks: int = 10,
        channels: int = 128,
        se_reduction: int = 4,
        in_channels: int = NUM_INPUT_CHANNELS,
    ):
        super().__init__()
        self.config: dict[str, int] = {
            "num_blocks": int(num_blocks),
            "channels": int(channels),
            "se_reduction": int(se_reduction),
            "in_channels": int(in_channels),
        }

        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )

        self.tower = nn.Sequential(
            *[SEResBlock(channels, se_reduction=se_reduction) for _ in range(num_blocks)]
        )

        # Convolutional Policy Head -> (B, 73, 8, 8) -> (B, 4672)
        self.policy_head = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, NUM_POLICY_PLANES, kernel_size=1),
        )

        # Scalar Value Head -> (B,) in (-1, +1)
        self.value_conv = nn.Sequential(
            nn.Conv2d(channels, 32, kernel_size=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        self.value_fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 64, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 1),
        )

        self._initialize_weights()

    def _initialize_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode="fan_in", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.tower(self.stem(x))
        policy_logits = self.policy_head(h).flatten(1)  # (B, 4672)
        value = torch.tanh(self.value_fc(self.value_conv(h))).squeeze(-1)  # (B,)
        return policy_logits, value

    @torch.inference_mode()
    def predict_batch(
        self,
        boards: list[chess.Board],
        device: torch.device,
        use_amp: bool = True,
    ) -> tuple[list[dict[chess.Move, float]], list[float]]:
        """Evaluate a batch of boards, returning legal-move prior distributions and values.

        Called directly by MCTS batched leaf evaluation.
        """
        if not boards:
            return [], []

        pieces_np, meta_np = boards_to_compact_batch(boards)
        pieces_t = torch.from_numpy(pieces_np).to(device, non_blocking=True)
        meta_t = torch.from_numpy(meta_np).to(device, non_blocking=True)
        x = unpack_batch_to_tensor(pieces_t, meta_t)

        amp_enabled = use_amp and device.type == "cuda"
        amp_dtype = (
            torch.bfloat16 if (amp_enabled and supports_native_bf16()) else torch.float16
        )

        with torch.amp.autocast(
            device_type=device.type,
            dtype=amp_dtype,
            enabled=amp_enabled,
        ):
            policy_logits, values = self(x)

        logits_np = policy_logits.float().cpu().numpy()
        values_np = values.float().cpu().numpy()

        all_priors: list[dict[chess.Move, float]] = []
        all_values: list[float] = []

        for i, board in enumerate(boards):
            legal_moves = list(board.legal_moves)
            if not legal_moves:
                all_priors.append({})
                all_values.append(float(values_np[i]))
                continue

            turn = board.turn
            indices = [move_to_index(m, turn) for m in legal_moves]
            legal_logits = logits_np[i, indices]
            # Numerically stable softmax masked strictly to legal moves
            shifted = legal_logits - float(np.max(legal_logits))
            exp_vals = np.exp(shifted)
            probs = exp_vals / float(np.sum(exp_vals))

            all_priors.append(
                {move: float(prob) for move, prob in zip(legal_moves, probs)}
            )
            all_values.append(float(values_np[i]))

        return all_priors, all_values

    @torch.inference_mode()
    def predict_board(
        self,
        board: chess.Board,
        device: torch.device,
        use_amp: bool = True,
    ) -> tuple[dict[chess.Move, float], float]:
        """Evaluate a single board and return legal-move priors and a scalar value."""
        priors_list, values_list = self.predict_batch(
            [board], device=device, use_amp=use_amp
        )
        return priors_list[0], values_list[0]


def build_model(
    num_blocks: int = 10,
    channels: int = 128,
    se_reduction: int = 4,
    in_channels: int = NUM_INPUT_CHANNELS,
) -> ChessResNet:
    """Instantiate a ChessResNet model and print a parameter/size summary."""
    model = ChessResNet(
        num_blocks=num_blocks,
        channels=channels,
        se_reduction=se_reduction,
        in_channels=in_channels,
    )
    total_params = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print("\n[MODEL] ChessResNet (SE-ResNet) initialized")
    print(f"  Blocks / Channels : {num_blocks} x {channels} (SE reduction={se_reduction})")
    print(f"  Total parameters  : {total_params:,}")
    print(f"  Trainable params  : {trainable:,}")
    print(f"  FP32 size         : ~{total_params * 4 / (1024**2):.2f} MB")
    return model


def _unwrap_model(model: nn.Module) -> ChessResNet:
    """Unwrap the underlying module when torch.compile is enabled."""
    return getattr(model, "_orig_mod", model)


def save_checkpoint(
    path: str | Path,
    model: nn.Module,
    epoch: int,
    metrics: dict[str, float] | None = None,
    optimizer: torch.optim.Optimizer | None = None,
    extra: dict[str, Any] | None = None,
) -> None:
    """Save model weights, architecture config, and optional training state.

    Note: Omit optimizer/extra for inference checkpoints (e.g., best_model.pt) to keep file size small.
    """
    raw_model = _unwrap_model(model)
    # Save standard contiguous NCHW tensors for universal inference compatibility
    clean_state = {
        k: (v.detach().contiguous() if isinstance(v, torch.Tensor) else v)
        for k, v in raw_model.state_dict().items()
    }
    payload: dict[str, Any] = {
        "model_state_dict": clean_state,
        "config": dict(raw_model.config),
        "epoch": int(epoch),
        "metrics": {k: float(v) for k, v in (metrics or {}).items()},
    }
    if optimizer is not None:
        payload["optimizer_state_dict"] = optimizer.state_dict()
    if extra:
        for key, val in extra.items():
            if key not in payload:
                payload[key] = val

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, out_path)


def load_checkpoint(
    path: str | Path,
    device: torch.device,
) -> tuple[ChessResNet, dict[str, Any]]:
    """Restore a ChessResNet model and its metadata from a saved checkpoint."""
    ckpt = torch.load(path, map_location=device, weights_only=True)
    cfg = ckpt["config"]
    model = ChessResNet(
        num_blocks=int(cfg["num_blocks"]),
        channels=int(cfg["channels"]),
        se_reduction=int(cfg.get("se_reduction", 4)),
        in_channels=int(cfg.get("in_channels", NUM_INPUT_CHANNELS)),
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()
    return model, ckpt
