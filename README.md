# NeuralChess

<p align="center">
  <img src="assets/banner.jpg" alt="NeuralChess — SE-ResNet + MCTS Chess Engine" width="100%" />
</p>

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

An **AlphaZero / Leela Chess Zero**–inspired neural chess engine built in PyTorch. NeuralChess pairs a dual-head **Squeeze-and-Excitation Residual Network (SE-ResNet)** with a **Virtual-Loss Batched PUCT Monte Carlo Tree Search (MCTS)** engine, supervised on millions of Stockfish-evaluated Lichess positions. It ships with both a **UCI protocol engine** (compatible with En Croissant, CuteChess, and Arena) and an **interactive local Web UI** featuring a live evaluation bar and top-5 candidate move analysis.

---

## Key Features

- **Compact Canonical Representation:** Side-to-move canonical `(18, 8, 8)` input planes stored on disk in just **70 bytes per position** (`uint8[64]` pieces + `uint8[2]` flags/en-passant + `uint16` policy target + `float16` value target) and unpacked directly on GPU during training.
- **AlphaZero Action Space:** Full `73 × 8 × 8 = 4,672` canonical move encoding covering queen-like sliding moves, knight jumps, and pawn underpromotions with exact roundtrip symmetry.
- **SE-ResNet Policy + Value Network:** Residual tower with Squeeze-and-Excitation channel attention (default `10 blocks × 128 channels`, ~3.4M parameters, ~13.5 MB FP32 weights), convolutional policy head, and scalar `tanh` value head.
- **High-Throughput Supervised Pipeline:** Streams and deduplicates MultiPV positions from Hugging Face [`Lichess/chess-position-evaluations`](https://huggingface.co/datasets/Lichess/chess-position-evaluations), converts White-perspective Stockfish scores into side-to-move targets, and trains with mixed precision (`bf16`/`fp16`), warmup + cosine LR decay, checkpoint resumption, and **MLflow** tracking.
- **Batched PUCT MCTS:** Virtual-loss batched neural evaluation (`batch_size=16`), LRU position evaluation cache, subtree reuse across consecutive moves, and exact terminal detection (checkmate, stalemate, insufficient material, 50-move rule, threefold repetition).
- **Playable Out of the Box:**
  - **Local Web UI (`FastAPI + HTML/JS`):** Play as White or Black with adjustable MCTS simulations, live win-probability evaluation bar, principal variation (PV), and top-5 candidate moves.
  - **UCI Engine (`src/uci.py` & `run_uci.bat`):** Connect to desktop chess GUIs or benchmark objective Elo against Stockfish using CuteChess-CLI.

---

## Architecture Overview

```mermaid
flowchart LR
    A["Lichess Stockfish Parquet<br/>(Hugging Face)"] --> B["src/prepare_data.py<br/>MultiPV Best-Line + Dedup"]
    B --> C["Compact Binary Arrays<br/>(~70 bytes / position)"]
    C --> D["src/dataset.py + main.py<br/>GPU Unpack -> SE-ResNet"]
    D --> E["checkpoints/best_model.pt<br/>(Policy 4672 + Value [-1, 1])"]
    E --> F["src/mcts.py<br/>Batched PUCT MCTS + LRU Cache"]
    F --> G["src/web_ui.py + web/index.html<br/>Browser Board & Live Eval"]
    F --> H["src/uci.py / run_uci.bat<br/>En Croissant / CuteChess UCI"]
```

### Board & Move Encoding (`src/encoding.py`)

| Component | Details |
| :--- | :--- |
| **Input Tensor** | `(18, 8, 8)` canonicalized to the side to move (board vertically mirrored when Black is to move) |
| **Channels 0–11** | Friendly pieces (P, N, B, R, Q, K) and opponent pieces (P, N, B, R, Q, K) |
| **Channels 12–15** | Castling rights (friendly kingside/queenside, opponent kingside/queenside) |
| **Channel 16** | Legal en passant target square |
| **Channel 17** | Side-to-move currently in check |
| **Policy Output** | `73 × 8 × 8 = 4,672` logits: 56 sliding planes (8 directions × 7 distances) + 8 knight planes + 9 underpromotion planes (3 directions × `{N, B, R}`) |
| **Value Target** | `tanh(stm_cp * 0.00184104)` for centipawn scores; `±(1.0 - 0.001 * min(mate, 20))` for forced mates |

---

## Installation

1. **Clone the repository and create a virtual environment:**

   ```bash
   git clone https://github.com/abagdas/neural-chess.git
   cd neural-chess
   python -m venv .venv
   ```

   Activate the environment:
   - **Windows (PowerShell):** `.\.venv\Scripts\Activate.ps1`
   - **Linux / macOS:** `source .venv/bin/activate`

2. **Install PyTorch** (choose the build matching your hardware from [pytorch.org](https://pytorch.org/get-started/locally/)):

   ```bash
   # Example: CUDA 12.6 GPU
   pip install torch --index-url https://download.pytorch.org/whl/cu126

   # Or CPU-only
   pip install torch
   ```

3. **Install remaining dependencies:**

   ```bash
   pip install -r requirements.txt
   ```

---

## Quickstart

### 1. Prepare Training Data

Positions are fetched automatically from Hugging Face (`Lichess/chess-position-evaluations`) and saved as compact `.npy` files (~210 MB for 3M positions):

```bash
# Fast local smoke-test dataset (20,000 unique positions)
python -m src.prepare_data --num-positions 20000 --output-dir data/smoke

# Full training dataset (3,000,000 unique positions, min Stockfish depth 18)
python -m src.prepare_data --shard-index 0 --num-positions 3000000 --min-depth 18 --output-dir data/processed

# Multi-shard scaling (e.g., 5,000,000 unique positions deduplicated across 2 shards)
python -m src.prepare_data --shard-index 0 --num-shards 2 --num-positions 5000000 --min-depth 18 --output-dir data/processed
```

> You can also pass `--parquet-path /path/to/local.parquet` to process an already-downloaded Parquet shard offline.

### 2. Train the SE-ResNet Model

```bash
# Quick local smoke test (~1-2 min on a consumer GPU)
python main.py \
  --data-dir data/smoke \
  --output-dir checkpoints/smoke \
  --epochs 2 \
  --num-blocks 4 \
  --channels 64 \
  --batch-size 256

# Full training run (recommended on a high-VRAM GPU such as L4 / A100)
python main.py \
  --data-dir data/processed \
  --output-dir checkpoints \
  --epochs 12 \
  --batch-size 1024 \
  --lr 1e-3 \
  --value-weight 1.5 \
  --num-blocks 10 \
  --channels 128 \
  --amp \
  --compile
```

**Useful training & optimization flags:**
- `--preload-gpu` *(default on CUDA)* — keeps compact datasets (~210–420 MB for 3M–6M positions) directly in GPU VRAM when free memory permits, eliminating PCIe transfer overhead.
- `--channels-last` *(default on CUDA)* — uses NHWC memory format + fused AdamW + zero-sync GPU metric accumulation for Tensor Core acceleration.
- `--compile --compile-mode default` — enables `torch.compile` kernel fusion on CUDA GPUs with Triton (Linux / Colab L4, A100, H100).
- `--resume checkpoints/last_model.pt` — resumes an interrupted run while preserving optimizer, LR scheduler, best validation loss, history, and the **same MLflow run ID**.
- `--no-mlflow` — disable MLflow logging if you prefer console-only metrics.
- View tracked experiments locally:
  ```bash
  mlflow ui --backend-store-uri sqlite:///mlflow.db
  ```

### Google Colab GPU Training (from VS Code or Browser)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/abagdas/neural-chess/blob/main/train_colab.ipynb)

For serious multi-million-position training on Colab GPUs (**T4 / L4 / A100 / H100**), click **Open In Colab** above or open [`train_colab.ipynb`](train_colab.ipynb) directly in VS Code with the official **Google Colab** extension:

1. Click **Select Kernel → Colab** and attach a GPU runtime (**L4** or **A100** recommended).
2. *(Recommended)* Run `Ctrl+Shift+P → Colab: Mount Google Drive to Server...` for persistent dataset caching, atomic per-epoch checkpoints, and continuous MLflow tracking across disconnects.
3. Run all cells — the notebook auto-selects an optimal preset for your GPU, plots live training curves, verifies tactical MCTS sanity after training, and exports `best_model.pt`.

Training produces two files inside `--output-dir`:
- `best_model.pt` — lightweight weights-only checkpoint (~14 MB for `10×128`) used for inference.
- `last_model.pt` — full checkpoint including optimizer and scheduler state for `--resume`.

### 3. Play in the Browser (Local Web UI)

```bash
python -m src.web_ui --checkpoint checkpoints/best_model.pt --simulations 400
```

Open `http://127.0.0.1:8000` in your browser to play as White or Black, inspect the live evaluation bar, adjust MCTS simulation count on the fly, and see the engine's top-5 candidate moves and principal variation.

### 4. Use as a UCI Engine & Benchmark Elo

Run directly from the command line:

```bash
python -m src.uci --checkpoint checkpoints/best_model.pt --simulations 400
```

Supported UCI options: `Simulations` (default `400`), `BatchSize` (default `16`), `Cpuct` (default `1.5`).

- **Desktop Chess GUIs (En Croissant / Arena / BanksiaGUI):**
  - On Windows, point the GUI's local engine configuration to `run_uci.bat`.
  - On Linux/macOS, point it to a small wrapper script invoking `.venv/bin/python -u -m src.uci --checkpoint checkpoints/best_model.pt`.
- **Objective Elo Testing with CuteChess-CLI + Stockfish:**

  ```powershell
  cutechess-cli `
    -engine name="NeuralChess" cmd="path/to/neural-chess/run_uci.bat" proto=uci `
    -engine name="Stockfish-1600" cmd="path/to/stockfish" proto=uci option.UCI_LimitStrength=true option.UCI_Elo=1600 `
    -each tc=60+1 `
    -rounds 20 -games 2 -repeat `
    -recover -pgnout results_vs_sf1600.pgn
  ```

---

## Project Structure

```text
neural-chess/
├── assets/
│   └── banner.jpg           # README hero banner image
├── main.py                  # Training CLI entrypoint & MLflow integration
├── train_colab.ipynb        # End-to-end GPU training notebook (VS Code Colab / Web Colab)
├── requirements.txt         # Python dependencies (PyTorch installed separately)
├── run_uci.bat              # Windows UCI launcher for chess GUIs & CuteChess
├── src/
│   ├── encoding.py          # Canonical (18,8,8) board & 4672 AlphaZero move encoding
│   ├── prepare_data.py      # Lichess Parquet streaming, MultiPV filtering & deduplication
│   ├── dataset.py           # FastTensorDataLoader & PyTorch Dataset wrapper
│   ├── model.py             # SE-ResNet (Policy + Value) & checkpoint I/O
│   ├── train.py             # Mixed-precision training loop, cosine warmup & resume
│   ├── mcts.py              # Virtual-Loss Batched PUCT MCTS, LRU cache & tree reuse
│   ├── uci.py               # Universal Chess Interface (UCI) protocol engine
│   └── web_ui.py            # FastAPI backend for the local browser chessboard
├── web/
│   └── index.html           # Interactive chessboard, eval bar & MCTS analysis panel
└── tests/
    ├── test_encoding.py     # Board unpacking, move roundtrip & eval sign tests
    ├── test_model.py        # Forward shapes, legal-move masking & checkpoint tests
    ├── test_mcts.py         # Mate-in-1, PV consistency & tree reuse tests
    ├── test_uci.py          # UCI handshake, option validation & FEN/startpos tests
    ├── test_web_ui.py       # API endpoints, path sanitization & draw-handling tests
    └── test_train_and_data.py # MultiPV prep, small-batch loader & resume tests
```

---

## Running Tests

```bash
pytest -v
```

---

## Future Improvements

- **Soft MultiPV Policy Targets:** Train with KL-divergence over softmax-weighted top-k Stockfish lines rather than hard top-1 labels.
- **WDL Value Head:** Replace the scalar `tanh` head with a 3-class `(Win, Draw, Loss)` probability head following Leela Chess Zero.
- **Multi-Shard Scaling:** Combine multiple Lichess Parquet shards (6M–10M+ positions) for deeper positional coverage.
- **ONNX Runtime / TensorRT Export:** Accelerate local MCTS inference speed by exporting FP16 weights.
- **Self-Play Fine-Tuning:** Iterative AlphaZero-style reinforcement learning over MCTS self-play games.

---

## License

This project is licensed under the [MIT License](LICENSE).
