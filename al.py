#!/usr/bin/env python3
"""
Portable Active Learning benchmark script (final robust run)
- No hardcoded ROOT path
- Works when project is downloaded and run locally
- Handles mislabeled .wav files that are actually WebM containers via ffmpeg fallback

Expected structure:
project_root/
  al.py
  recordings/
    pc/
    MACVibrations/

Usage:
  python al.py
  python al.py --root /path/to/project
"""

import argparse
import os
import random
import subprocess
import tempfile
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.optim as optim
from imageio_ffmpeg import get_ffmpeg_exe
from scipy.stats import sem, t
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset


# -----------------------------
# Configuration
# -----------------------------
SEED = 42
SAMPLE_RATE = 16000
WINDOW_MS = 20
WINDOW_SAMPLES = int(SAMPLE_RATE * WINDOW_MS / 1000)
HOP_SAMPLES = int(0.01 * SAMPLE_RATE)
N_MFCC = 13

BUDGETS = [0.20, 0.30, 0.40]
REPEATS = 15
EPOCHS_BASE = 30
EPOCHS_AL = 15
BATCH_SIZE = 64

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# -----------------------------
# Utilities
# -----------------------------
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Active Learning robust benchmark")
    parser.add_argument(
        "--root",
        type=str,
        default=None,
        help="Project root containing recordings/ (default: folder containing this script)",
    )
    return parser.parse_args()


def build_domains(root: Path):
    pc = root / "recordings" / "pc"
    mac = root / "recordings" / "MACVibrations"

    # class 0: Samsung/Android, class 1: iPhone
    domain_a = {
        0: [pc / "android_ssCache_PC.wav", mac / "samsungScPC.wav"],
        1: [pc / "iphone_ssCache_PC.wav", mac / "IphoneScPC.wav"],
    }

    domain_b_test = {
        0: [pc / "android_ssCache_table.wav", mac / "samsungSctable.wav"],
        1: [pc / "iphone_ssCache_table.wav", mac / "IphoneScTable.wav"],
    }

    domain_b_pool = {
        0: [
            pc / "android_avecCache_PC.wav",
            pc / "android_avecCache_table.wav",
            mac / "samsungavecCachePC.wav",
        ],
        1: [pc / "iphone_avecCache_PC.wav", mac / "iphoneavecCachePC.wav"],
    }

    return domain_a, domain_b_test, domain_b_pool


def assert_files_exist(grouped: dict) -> None:
    missing = []
    for _, files in grouped.items():
        for f in files:
            if not Path(f).exists():
                missing.append(str(f))
    if missing:
        raise FileNotFoundError(
            "Missing required files:\n- " + "\n- ".join(missing)
        )


def _decode_with_ffmpeg(input_path: Path, sr: int) -> np.ndarray:
    """Decode any odd container (e.g., WebM disguised as .wav) into mono wav, then read."""
    try:
        ffmpeg_bin = get_ffmpeg_exe()
    except Exception as exc:
        raise RuntimeError(
            "ffmpeg backend unavailable. Install imageio-ffmpeg and retry: "
            "pip install imageio-ffmpeg"
        ) from exc

    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp_path = Path(tmp.name)

        cmd = [
            ffmpeg_bin,
            "-y",
            "-i",
            str(input_path),
            "-ac",
            "1",
            "-ar",
            str(sr),
            str(tmp_path),
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        y, _sr = sf.read(str(tmp_path), always_2d=False)
        if y.ndim > 1:
            y = y.mean(axis=1)
        return np.asarray(y, dtype=np.float32)
    finally:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def load_signal(path: Path) -> np.ndarray:
    """Load audio robustly across platforms and odd containers."""
    path = Path(path)

    # First: try soundfile
    try:
        y, sr = sf.read(str(path), always_2d=False)
        if y.ndim > 1:
            y = y.mean(axis=1)
        y = np.asarray(y, dtype=np.float32)
    except Exception:
        # Fallback: ffmpeg decode
        y = _decode_with_ffmpeg(path, SAMPLE_RATE)
        sr = SAMPLE_RATE

    if sr != SAMPLE_RATE:
        y = librosa.resample(y, orig_sr=sr, target_sr=SAMPLE_RATE)

    y, _ = librosa.effects.trim(y, top_db=30)
    return np.asarray(y, dtype=np.float32)


def extract_features(sig: np.ndarray) -> np.ndarray:
    feats = []
    for start in range(0, len(sig) - WINDOW_SAMPLES, HOP_SAMPLES):
        w = sig[start : start + WINDOW_SAMPLES]
        mfcc = librosa.feature.mfcc(y=w, sr=SAMPLE_RATE, n_mfcc=N_MFCC)
        f = np.concatenate([mfcc.mean(axis=1), mfcc.std(axis=1)])  # 26 dims
        feats.append(f)
    return np.array(feats, dtype=np.float32)


def load_features(files, label: int):
    x_all, y_all = [], []
    for f in files:
        feats = extract_features(load_signal(Path(f)))
        if len(feats) == 0:
            continue
        x_all.append(feats)
        y_all.append(np.full(len(feats), label, dtype=np.int64))

    if not x_all:
        return np.empty((0, 26), dtype=np.float32), np.empty((0,), dtype=np.int64)

    return np.vstack(x_all), np.concatenate(y_all)


def make_dataset(grouped: dict):
    xs, ys = [], []
    for lbl, files in grouped.items():
        x, y = load_features(files, lbl)
        if len(x) == 0:
            continue
        xs.append(x)
        ys.append(y)

    if not xs:
        raise RuntimeError("No features extracted. Check recordings and audio decode backends.")

    return np.vstack(xs), np.concatenate(ys)


def normalize(train: np.ndarray, *others: np.ndarray):
    m = train.mean(axis=0)
    s = train.std(axis=0) + 1e-8
    return tuple((arr - m) / s for arr in (train,) + others)


# -----------------------------
# Model
# -----------------------------
class VibrationNet(nn.Module):
    def __init__(self, in_dim=26):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, 64)
        self.fc2 = nn.Linear(64, 32)
        self.out = nn.Linear(32, 2)

    def forward(self, x):
        h = torch.relu(self.fc1(x))
        h = torch.relu(self.fc2(h))
        return self.out(h)


def train_model(model: nn.Module, x: np.ndarray, y: np.ndarray, epochs: int) -> None:
    ds = TensorDataset(torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.long))
    dl = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=True)

    opt = optim.Adam(model.parameters(), lr=1e-3)
    ce = nn.CrossEntropyLoss()

    model.train()
    for _ in range(epochs):
        for xb, yb in dl:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad()
            logits = model(xb)
            loss = ce(logits, yb)
            loss.backward()
            opt.step()


def predict_probs(model: nn.Module, x: np.ndarray) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        logits = model(torch.tensor(x, dtype=torch.float32).to(DEVICE))
        return torch.softmax(logits, dim=1).cpu().numpy()


def accuracy(model: nn.Module, x: np.ndarray, y: np.ndarray) -> float:
    p = predict_probs(model, x)
    pred = p.argmax(axis=1)
    return float((pred == y).mean())


def ci95(vals) -> tuple[float, float]:
    vals = np.array(vals, dtype=float)
    if len(vals) < 2:
        return float(vals.mean()), 0.0
    h = sem(vals) * t.ppf((1 + 0.95) / 2.0, len(vals) - 1)
    return float(vals.mean()), float(h)


# -----------------------------
# Sampling strategies
# -----------------------------
def random_sampling(model, x_pool: np.ndarray, k: int) -> np.ndarray:
    idx = np.arange(len(x_pool))
    np.random.shuffle(idx)
    return idx[:k]


def diversity_sampling(model, x_pool: np.ndarray, k: int) -> np.ndarray:
    km = KMeans(n_clusters=min(k, len(x_pool)), random_state=SEED, n_init=10)
    km.fit(x_pool)
    centers = km.cluster_centers_

    sel = []
    for c in centers:
        d = ((x_pool - c) ** 2).sum(axis=1)
        i = int(np.argmin(d))
        if i not in sel:
            sel.append(i)

    if len(sel) < k:
        rem = [i for i in range(len(x_pool)) if i not in sel]
        sel += rem[: k - len(sel)]

    return np.array(sel[:k])


def mixed_sequential_sampling(model, x_pool: np.ndarray, k: int) -> np.ndarray:
    # first uncertainty top 3k, then diversity k
    p = predict_probs(model, x_pool)
    e = -np.sum(p * np.log(p + 1e-12), axis=1)
    pre = np.argsort(e)[-min(3 * k, len(x_pool)) :]
    sub = x_pool[pre]
    rel = diversity_sampling(model, sub, min(k, len(sub)))
    return pre[rel]


# -----------------------------
# Experiment
# -----------------------------
def run_once(seed: int, domain_a: dict, domain_b_pool: dict, domain_b_test: dict) -> dict:
    set_seed(seed)

    assert_files_exist(domain_a)
    assert_files_exist(domain_b_pool)
    assert_files_exist(domain_b_test)

    x_a, y_a = make_dataset(domain_a)
    x_pool, y_pool = make_dataset(domain_b_pool)
    x_test_b, y_test_b = make_dataset(domain_b_test)

    x_train_a, x_test_a, y_train_a, y_test_a = train_test_split(
        x_a, y_a, test_size=0.2, stratify=y_a, random_state=seed
    )

    x_train_a, x_test_a, x_pool, x_test_b = normalize(x_train_a, x_test_a, x_pool, x_test_b)

    base = VibrationNet().to(DEVICE)
    train_model(base, x_train_a, y_train_a, EPOCHS_BASE)
    base_a = accuracy(base, x_test_a, y_test_a)
    base_b = accuracy(base, x_test_b, y_test_b)

    strategies = {
        "Random": random_sampling,
        "Diversity-KMeans": diversity_sampling,
        "Mixed-Sequential": mixed_sequential_sampling,
    }

    out = {"baseline_A": base_a, "baseline_B": base_b, "budgets": {}}

    for b in BUDGETS:
        k = max(1, int(len(x_pool) * b))
        out["budgets"][b] = {}

        for name, fn in strategies.items():
            idx = fn(base, x_pool, k)

            x_new, y_new = x_pool[idx], y_pool[idx]
            x_tr = np.vstack([x_train_a, x_new])
            y_tr = np.concatenate([y_train_a, y_new])

            m = VibrationNet().to(DEVICE)
            m.load_state_dict(base.state_dict())
            train_model(m, x_tr, y_tr, EPOCHS_AL)

            acc_b = accuracy(m, x_test_b, y_test_b)
            out["budgets"][b][name] = float(acc_b)

    return out


def main() -> None:
    args = parse_args()
    root = Path(args.root).resolve() if args.root else Path(__file__).resolve().parent

    domain_a, domain_b_test, domain_b_pool = build_domains(root)

    results_path = root / "results.txt"
    lines: list[str] = []

    def log(msg: str = "") -> None:
        print(msg, flush=True)
        lines.append(msg)

    log(f"Project root: {root}")
    log(f"Device: {DEVICE}")

    all_runs = []
    for i in range(REPEATS):
        log(f"[{i + 1}/{REPEATS}] running...")
        run = run_once(SEED + i, domain_a, domain_b_pool, domain_b_test)
        all_runs.append(run)
        log(f"[{i + 1}/{REPEATS}] done")

    baseline_a_vals = [r["baseline_A"] for r in all_runs]
    baseline_b_vals = [r["baseline_B"] for r in all_runs]

    log(f"Baseline Domain A acc: {baseline_a_vals}")
    log(f"Baseline Domain B acc: {baseline_b_vals}")

    m_a, h_a = ci95(baseline_a_vals)
    m_b, h_b = ci95(baseline_b_vals)
    log(f"Baseline A: {m_a:.4f} ± {h_a:.4f}")
    log(f"Baseline B: {m_b:.4f} ± {h_b:.4f}")

    for b in BUDGETS:
        log(f"\nBudget {int(b * 100)}%")
        names = all_runs[0]["budgets"][b].keys()
        for n in names:
            vals = [r["budgets"][b][n] for r in all_runs]
            m, h = ci95(vals)
            log(f"  {n:17s} {m:.4f} ± {h:.4f}")

    results_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nSaved results to: {results_path}", flush=True)


if __name__ == "__main__":
    main()
