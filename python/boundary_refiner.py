#!/usr/bin/env python3
"""
Silica Lightweight Neural Boundary Refiner v2 (Pure-NumPy 1D-CNN + v1 MLP Backward Compat)
==========================================================================================
Shared between `train_boundary_refiner.py` and `silica_r2_builder.py` so training and
inference features are 100% bit-identical.

v2 architecture (pure NumPy, ~220 KB .npz, <1 ms/unit):
  - 21-frame (+/-50 ms) acoustic window x 21 rich channels/frame:
      1 voiced + 16 Mel bands + 1 mean_e + 1 signed dE + 1 spectral_flux + 1 bap_mid
  - 3-layer shift-equivariant 1D-CNN (Conv1d k=5 -> k=5 -> k=3) conditioned on
    universal (left_class, right_class) embeddings, predicting sub-frame shift in [-8, +8].
  - 2-pass coarse-to-fine snapping at inference time (Pass 1 snaps large .ddi offsets,
    Pass 2 re-centers and locks in sub-frame precision).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

WINDOW_RADIUS = 10               # 21 frames total (+/- 50 ms at 200 Hz)
WINDOW_LEN = 2 * WINDOW_RADIUS + 1
NUM_PHONE_CLASSES = 8            # sil, vowel, stop_vless, stop_voiced, fric_vless, fric_voiced, nasal, liquid_glide
MAX_SHIFT_FRAMES = 8.0           # +/- 40 ms clamp

# v1 constants (backward compatibility)
V1_FRAME_FEAT_DIM = 13
V1_INPUT_DIM = WINDOW_LEN * V1_FRAME_FEAT_DIM + 2 * NUM_PHONE_CLASSES  # 289

# v2 constants (1D-CNN)
V2_FRAME_FEAT_DIM = 21           # 1 voiced + 16 mel + 1 mean_e + 1 dE + 1 flux + 1 bap_mean

_SIL_SET = frozenset({"sil", "pau", "sp", "br", "cl", "Sil", "R", "-"})
_STOP_VLESS = frozenset({"p", "t", "k", "ch", "ts", "tr", "py", "ty", "ky", "kw", "q", "ph", "th", "kh", "tsh", "ts\\", "ts\\h", "ts`", "ts`h"})
_STOP_VOICED = frozenset({"b", "d", "g", "jh", "dr", "dx", "by", "dy", "gy", "gw", "dz", "j"})
_FRIC_VLESS = frozenset({"s", "sh", "f", "h", "hh", "hy", "x", "s\\", "s`", "C"})
_FRIC_VOICED = frozenset({"z", "zh", "v", "dh", "vy", "z`", "B", "D"})
_NASAL = frozenset({"m", "n", "ng", "N", "my", "ny", ":n", "J"})
_LIQUID_GLIDE = frozenset({"l", "r", "rr", "ll", "w", "y", "ry", "r\\`", "j", "I", "U"})


def phone_to_universal_class(ph: str) -> int:
    p = (ph or "").strip()
    if not p or p in _SIL_SET:
        return 0
    if p in _STOP_VLESS:
        return 2
    if p in _STOP_VOICED:
        return 3
    if p in _FRIC_VLESS:
        return 4
    if p in _FRIC_VOICED:
        return 5
    if p in _NASAL:
        return 6
    if p in _LIQUID_GLIDE:
        return 7
    return 1


def build_frame_features_v1(voiced: np.ndarray, spec64: np.ndarray, bap5: np.ndarray) -> np.ndarray:
    n = len(voiced)
    if n == 0:
        return np.zeros((0, V1_FRAME_FEAT_DIM), dtype=np.float32)
    v = (voiced > 0.5).astype(np.float32)[:, None]
    sp = np.asarray(spec64, dtype=np.float32)
    bp = np.asarray(bap5, dtype=np.float32)
    mel8 = sp.reshape(n, 8, 8).mean(axis=2)
    mean_e = sp.mean(axis=1, keepdims=True)
    flux = np.zeros((n, 1), dtype=np.float32)
    if n > 1:
        diff = sp[1:] - sp[:-1]
        flux[1:, 0] = np.sqrt(np.mean(diff * diff, axis=1) + 1e-8)
    bap_lo = bp[:, :2].mean(axis=1, keepdims=True)
    bap_hi = bp[:, 2:].mean(axis=1, keepdims=True)
    return np.concatenate([v, mel8, mean_e, flux, bap_lo, bap_hi], axis=1).astype(np.float32)


def extract_boundary_window_v1(frame_feats: np.ndarray, center_idx: int, left_cls: int, right_cls: int) -> np.ndarray:
    n = len(frame_feats)
    idxs = np.clip(np.arange(center_idx - WINDOW_RADIUS, center_idx + WINDOW_RADIUS + 1), 0, max(0, n - 1))
    win = frame_feats[idxs].copy()
    win[:, 1:10] -= win[:, 1:10].mean(axis=0, keepdims=True)
    f_std = float(np.std(win[:, 10])) + 0.25
    win[:, 10] = (win[:, 10] - float(np.mean(win[:, 10]))) / f_std
    ph_oh = np.zeros(2 * NUM_PHONE_CLASSES, dtype=np.float32)
    ph_oh[max(0, min(NUM_PHONE_CLASSES - 1, int(left_cls)))] = 1.0
    ph_oh[NUM_PHONE_CLASSES + max(0, min(NUM_PHONE_CLASSES - 1, int(right_cls)))] = 1.0
    return np.concatenate([win.reshape(-1), ph_oh]).astype(np.float32)


def build_frame_features_v2(voiced: np.ndarray, spec64: np.ndarray, bap5: np.ndarray) -> np.ndarray:
    """Builds `(N, 21)` rich frame features: voiced + 16 Mel + mean_e + signed dE + flux + bap_mean."""
    n = len(voiced)
    if n == 0:
        return np.zeros((0, V2_FRAME_FEAT_DIM), dtype=np.float32)
    v = (voiced > 0.5).astype(np.float32)[:, None]
    sp = np.asarray(spec64, dtype=np.float32)
    bp = np.asarray(bap5, dtype=np.float32)
    mel16 = sp.reshape(n, 16, 4).mean(axis=2)
    mean_e = sp.mean(axis=1, keepdims=True)
    de = np.zeros((n, 1), dtype=np.float32)
    flux = np.zeros((n, 1), dtype=np.float32)
    if n > 1:
        de[1:, 0] = mean_e[1:, 0] - mean_e[:-1, 0]
        diff = sp[1:] - sp[:-1]
        flux[1:, 0] = np.sqrt(np.mean(diff * diff, axis=1) + 1e-8)
    bap_m = bp[:, :3].mean(axis=1, keepdims=True)
    return np.concatenate([v, mel16, mean_e, de, flux, bap_m], axis=1).astype(np.float32)


def extract_boundary_window_v2(
    frame_feats: np.ndarray,
    center_idx: int,
    left_cls: int,
    right_cls: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Returns `(seq (21, 21), ph_oh (16,))` loudness/mic-EQ normalized around `center_idx`."""
    n = len(frame_feats)
    idxs = np.clip(np.arange(center_idx - WINDOW_RADIUS, center_idx + WINDOW_RADIUS + 1), 0, max(0, n - 1))
    win = frame_feats[idxs].copy()  # (21, 21)
    # Mean-subtract Mel16 (cols 1..17) and mean_e (col 17) across the window
    win[:, 1:18] -= win[:, 1:18].mean(axis=0, keepdims=True)
    # Normalize flux (col 19)
    f_std = float(np.std(win[:, 19])) + 0.25
    win[:, 19] = (win[:, 19] - float(np.mean(win[:, 19]))) / f_std

    ph_oh = np.zeros(2 * NUM_PHONE_CLASSES, dtype=np.float32)
    ph_oh[max(0, min(NUM_PHONE_CLASSES - 1, int(left_cls)))] = 1.0
    ph_oh[NUM_PHONE_CLASSES + max(0, min(NUM_PHONE_CLASSES - 1, int(right_cls)))] = 1.0
    return win.astype(np.float32), ph_oh


def _conv1d_same_relu(x: np.ndarray, w: np.ndarray, b: np.ndarray) -> np.ndarray:
    """
    Pure-NumPy 1D convolution (`same` zero-padding) + ReLU:
      x: (B, T, C_in), w: (C_out, C_in, K), b: (C_out,) -> (B, T, C_out)
    """
    B, T, C_in = x.shape
    C_out, _, K = w.shape
    pad = K // 2
    xp = np.pad(x, ((0, 0), (pad, pad), (0, 0)), mode="constant")
    out = np.broadcast_to(b[None, None, :], (B, T, C_out)).copy()
    for k in range(K):
        # xp[:, k:k+T, :] @ w[:, :, k].T
        out += np.tensordot(xp[:, k : k + T, :], w[:, :, k], axes=([2], [1]))
    return np.maximum(np.float32(0.0), out)


class NeuralBoundaryRefiner:
    """Pure-NumPy inference engine supporting both v1 (MLP) and v2 (1D-CNN + 2-pass)."""

    def __init__(self, weights_path: Path):
        data = np.load(str(weights_path), allow_pickle=False)
        self.meta: Dict[str, object] = {}
        if "meta_json" in data:
            try:
                self.meta = json.loads(str(data["meta_json"]))
            except Exception:
                self.meta = {}
        self.arch = str(self.meta.get("arch", "mlp_v1"))
        if self.arch == "cnn1d_v2":
            self.c1_w = data["c1_w"].astype(np.float32)
            self.c1_b = data["c1_b"].astype(np.float32)
            self.c2_w = data["c2_w"].astype(np.float32)
            self.c2_b = data["c2_b"].astype(np.float32)
            self.c3_w = data["c3_w"].astype(np.float32)
            self.c3_b = data["c3_b"].astype(np.float32)
            self.fc1_w = data["fc1_w"].astype(np.float32)
            self.fc1_b = data["fc1_b"].astype(np.float32)
            self.fc2_w = data["fc2_w"].astype(np.float32)
            self.fc2_b = data["fc2_b"].astype(np.float32)
            self.ch_mean = data["ch_mean"].astype(np.float32)  # (21,)
            self.ch_std = np.maximum(data["ch_std"].astype(np.float32), np.float32(1e-4))
        else:
            self.W1 = data["W1"].astype(np.float32)
            self.b1 = data["b1"].astype(np.float32)
            self.W2 = data["W2"].astype(np.float32)
            self.b2 = data["b2"].astype(np.float32)
            self.W3 = data["W3"].astype(np.float32)
            self.b3 = data["b3"].astype(np.float32)
            self.x_mean = data["x_mean"].astype(np.float32)
            self.x_std = np.maximum(data["x_std"].astype(np.float32), np.float32(1e-4))

    def _predict_v1(self, X: np.ndarray) -> np.ndarray:
        xn = (X.astype(np.float32) - self.x_mean) / self.x_std
        h1 = np.maximum(np.float32(0.0), xn @ self.W1 + self.b1)
        h2 = np.maximum(np.float32(0.0), h1 @ self.W2 + self.b2)
        return np.clip((h2 @ self.W3 + self.b3).reshape(-1), -MAX_SHIFT_FRAMES, MAX_SHIFT_FRAMES)

    def _predict_v2(self, seqs: np.ndarray, phs: np.ndarray) -> np.ndarray:
        # seqs: (B, 21, 21), phs: (B, 16)
        xn = (seqs.astype(np.float32) - self.ch_mean[None, None, :]) / self.ch_std[None, None, :]
        # Broadcast ph_oh across time and concat -> (B, 21, 37)
        ph_t = np.broadcast_to(phs[:, None, :], (seqs.shape[0], seqs.shape[1], phs.shape[1]))
        h = np.concatenate([xn, ph_t], axis=2)
        h = _conv1d_same_relu(h, self.c1_w, self.c1_b)
        h = _conv1d_same_relu(h, self.c2_w, self.c2_b)
        h = _conv1d_same_relu(h, self.c3_w, self.c3_b)
        # Pool center 5 frames (indices 8..12) + global mean -> (B, 6*C3)
        center_flat = h[:, 8:13, :].reshape(seqs.shape[0], -1)
        g_mean = h.mean(axis=1)
        feat = np.concatenate([center_flat, g_mean, phs], axis=1)
        z = np.maximum(np.float32(0.0), feat @ self.fc1_w + self.fc1_b)
        out = (z @ self.fc2_w + self.fc2_b).reshape(-1)
        return np.clip(out, -MAX_SHIFT_FRAMES, MAX_SHIFT_FRAMES)

    def refine_boundaries(
        self,
        phonemes: Sequence[str],
        boundaries: Sequence[float],
        voiced: np.ndarray,
        spec64: np.ndarray,
        bap5: np.ndarray,
        hop_size: float = 220.0 / 44100.0,
        max_shift_sec: float = 0.032,
        min_seg_sec: float = 0.012,
        num_passes: int = 2,
    ) -> List[float]:
        bnds = [float(b) for b in boundaries]
        n_ph = len(phonemes)
        if n_ph < 2 or len(bnds) != n_ph + 1 or len(voiced) < 8:
            return bnds

        ff = build_frame_features_v2(voiced, spec64, bap5) if self.arch == "cnn1d_v2" else build_frame_features_v1(voiced, spec64, bap5)
        cur_bnds = list(bnds)
        passes = max(1, min(2, int(num_passes)))

        for p_idx in range(passes):
            cand_indices: List[int] = []
            xs_v1: List[np.ndarray] = []
            seqs_v2: List[np.ndarray] = []
            phs_v2: List[np.ndarray] = []

            for bi in range(1, n_ph):
                ph_l, ph_r = phonemes[bi - 1], phonemes[bi]
                if ph_l in _SIL_SET and ph_r in _SIL_SET:
                    continue
                c_idx = max(0, min(len(voiced) - 1, int(round(cur_bnds[bi] / hop_size))))
                cl, cr = phone_to_universal_class(ph_l), phone_to_universal_class(ph_r)
                if self.arch == "cnn1d_v2":
                    s_w, p_w = extract_boundary_window_v2(ff, c_idx, cl, cr)
                    seqs_v2.append(s_w)
                    phs_v2.append(p_w)
                else:
                    xs_v1.append(extract_boundary_window_v1(ff, c_idx, cl, cr))
                cand_indices.append(bi)

            if not cand_indices:
                break

            if self.arch == "cnn1d_v2":
                shifts_fr = self._predict_v2(np.stack(seqs_v2, axis=0), np.stack(phs_v2, axis=0))
            else:
                shifts_fr = self._predict_v1(np.stack(xs_v1, axis=0))

            step_cap = max_shift_sec if p_idx == 0 else min(0.015, max_shift_sec * 0.5)
            new_bnds = list(cur_bnds)
            for bi, d_fr in zip(cand_indices, shifts_fr):
                dt = max(-step_cap, min(step_cap, float(d_fr) * hop_size))
                # Clamp total cumulative shift from original boundary to max_shift_sec
                new_bnds[bi] = max(bnds[bi] - max_shift_sec, min(bnds[bi] + max_shift_sec, cur_bnds[bi] + dt))

            total_dur = bnds[-1]
            for bi in range(1, n_ph):
                lo = new_bnds[bi - 1] + min_seg_sec
                hi = bnds[bi + 1] - min_seg_sec if bi + 1 == n_ph else (total_dur - (n_ph - bi) * min_seg_sec)
                if lo < hi:
                    new_bnds[bi] = max(lo, min(hi, new_bnds[bi]))
                else:
                    new_bnds[bi] = cur_bnds[bi]

            if any(new_bnds[k] <= new_bnds[k - 1] + 0.002 for k in range(1, len(new_bnds))):
                break
            cur_bnds = new_bnds

        return cur_bnds


_CACHED_REFINER: Optional[NeuralBoundaryRefiner] = None
_CACHED_PATH: Optional[str] = None


def load_default_refiner(search_dir: Optional[Path] = None) -> Optional[NeuralBoundaryRefiner]:
    global _CACHED_REFINER, _CACHED_PATH
    base = Path(search_dir) if search_dir is not None else Path(__file__).resolve().parent
    cand = base / "boundary_refiner.npz"
    if not cand.is_file():
        return None
    key = str(cand.resolve())
    if _CACHED_REFINER is not None and _CACHED_PATH == key:
        return _CACHED_REFINER
    try:
        _CACHED_REFINER = NeuralBoundaryRefiner(cand)
        _CACHED_PATH = key
        return _CACHED_REFINER
    except Exception:
        return None
