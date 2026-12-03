#!/usr/bin/env python3
"""
Silica Neural Boundary Refiner v2 Trainer (1D-CNN + Dataset Cache)
==================================================================
Trains a compact 3-layer 1D-CNN (~200 KB pure-NumPy .npz) directly from R2 STD `.nofs`
and `.svpk` archives with mixed coarse (+/-40 ms) + fine (+/-15 ms) jitters for 2-pass
coarse-to-fine snapping.

Usage:
    python train_boundary_refiner.py --data "D:\\SilicaTrainBanks" --cache "D:\\SilicaTrainBanks\\cache_v2.npz" --out "addons\\silica-importers\\boundary_refiner.npz"
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import sys
import tempfile
import time
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import boundary_refiner as br
import r1_to_r2_std_converter as r2conv


def _decode_txt_segments(blob: bytes) -> List[Tuple[float, str]]:
    if len(blob) < 8:
        return []
    magic, cnt = struct.unpack_from("<II", blob, 0)
    if magic != 0x0000FCFC or cnt == 0 or cnt > 50000:
        return []
    out: List[Tuple[float, str]] = []
    pos = 8
    for _ in range(cnt):
        if pos + 11 > len(blob):
            break
        ep, _fl, ln = struct.unpack_from("<dBH", blob, pos)
        pos += 11
        if pos + ln > len(blob):
            break
        lb = blob[pos : pos + ln].decode("utf-8", errors="ignore").strip()
        pos += ln
        out.append((float(ep), lb))
    return out


def _decode_lcod_table(reader: r2conv.NOFSReader, entry) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    offsets = getattr(entry, "table_item_offsets", None)
    if not offsets:
        return None
    n = len(offsets)
    voiced = np.zeros(n, dtype=np.float32)
    spec64 = np.zeros((n, 64), dtype=np.float32)
    bap5 = np.ones((n, 5), dtype=np.float32)

    for i, off in enumerate(offsets):
        payload = reader.get_table_item_payload(off)
        if not payload or len(payload) < 17:
            continue
        voiced[i] = 1.0 if payload[0] >= 128 else 0.0
        c3_min, c3_max = struct.unpack_from("<ff", payload, 7)
        if not (math.isfinite(c3_min) and math.isfinite(c3_max)):
            continue
        if len(payload) == 98 and payload[17] == 0x88 and payload[34] == 0x88 and payload[51] == 0x88 and payload[68] == 0x88:
            span = (c3_max - c3_min) / 255.0
            raw_u8 = np.empty(64, dtype=np.uint8)
            for blk in range(4):
                bo = 18 + blk * 17
                raw_u8[blk * 16 : (blk + 1) * 16] = np.frombuffer(payload, dtype=np.uint8, count=16, offset=bo)
            spec64[i] = c3_min + raw_u8.astype(np.float32) * span
            b_min, b_max = struct.unpack_from("<ff", payload, 85)
            b_u8 = np.frombuffer(payload, dtype=np.uint8, count=5, offset=93).astype(np.float32)
            bap5[i] = np.clip(b_min + b_u8 * ((b_max - b_min) / 255.0), 0.001, 1.0)
        else:
            try:
                vals, next_off = r2conv.decode_ar2_u16_vector(payload, 15, 64, c3_min, c3_max)
                spec64[i] = np.asarray(vals, dtype=np.float32)
                if next_off + 13 <= len(payload):
                    b_min, b_max = struct.unpack_from("<ff", payload, next_off)
                    b_u8 = np.frombuffer(payload, dtype=np.uint8, count=5, offset=next_off + 8).astype(np.float32)
                    bap5[i] = np.clip(b_min + b_u8 * ((b_max - b_min) / 255.0), 0.001, 1.0)
            except Exception:
                continue
    return voiced, spec64, bap5


def extract_samples_from_nofs_v2(
    nofs_path: Path,
    rng: np.random.Generator,
    max_units_per_bank: int = 800,
    jitters_per_boundary: int = 5,
    max_jitter_frames: int = 8,
) -> Tuple[List[np.ndarray], List[np.ndarray], List[float], Dict[str, int]]:
    seqs_out: List[np.ndarray] = []
    phs_out: List[np.ndarray] = []
    y_out: List[float] = []
    stats = {"units": 0, "boundaries": 0}

    reader = r2conv.NOFSReader(nofs_path)
    if b"\x91" not in reader.entries_by_name:
        return seqs_out, phs_out, y_out, stats

    cfg = reader.parse_feff_config(b"\x91")
    str_map = cfg.get(0, {})
    flt_map = cfg.get(1, {})
    lang = str(str_map.get("language", ["unknown"])[0])
    ac_thop = flt_map.get("ac_thop", [220.0, 44100.0])
    hop_sec = (float(ac_thop[0]) / float(ac_thop[1])) if (len(ac_thop) >= 2 and float(ac_thop[1]) > 0) else (220.0 / 44100.0)

    groups = list(str_map.get("pt_group", [])) or list(str_map.get("default_group", []))
    if not groups:
        for k in reader.entries_by_name:
            if k.endswith(b"\x82\x93"):
                groups.append(k[:-2].decode("utf-8", errors="ignore"))

    all_unit_pairs: List[Tuple[str, str]] = []
    for g in groups:
        cat_k = g.encode("utf-8") + b"\x82\x93"
        if cat_k not in reader.entries_by_name:
            continue
        cat_cfg = reader.parse_feff_config(cat_k)
        for u in cat_cfg.get(0, {}).get("entries", []):
            all_unit_pairs.append((g, str(u)))

    if not all_unit_pairs:
        return seqs_out, phs_out, y_out, stats

    if len(all_unit_pairs) > max_units_per_bank:
        pick = rng.choice(len(all_unit_pairs), size=max_units_per_bank, replace=False)
        all_unit_pairs = [all_unit_pairs[int(i)] for i in pick]

    for g, u in all_unit_pairs:
        gb, ub = g.encode("utf-8"), u.encode("utf-8")
        k_txt = gb + b"\x82\xa1\x82" + ub + b"\x81txt"
        k_lcod = gb + b"\x82\xa3\x82" + ub + b"\x81lcod"
        if k_txt not in reader.entries_by_name or k_lcod not in reader.entries_by_name:
            continue
        segs = _decode_txt_segments(reader.entries_by_name[k_txt].data)
        if len(segs) < 2:
            continue
        dec = _decode_lcod_table(reader, reader.entries_by_name[k_lcod])
        if dec is None:
            continue
        voiced, spec64, bap5 = dec
        n_fr = len(voiced)
        if n_fr < 16:
            continue

        ff = br.build_frame_features_v2(voiced, spec64, bap5)
        stats["units"] += 1

        for si in range(len(segs) - 1):
            t_bnd, ph_l = segs[si]
            _, ph_r = segs[si + 1]
            c_l = br.phone_to_universal_class(ph_l)
            c_r = br.phone_to_universal_class(ph_r)
            if c_l == 0 and c_r == 0:
                continue
            true_fr = int(round(t_bnd / hop_sec))
            if true_fr < 4 or true_fr >= n_fr - 4:
                continue
            stats["boundaries"] += 1

            # Mix: 1 zero-anchor + 2 fine jitters (+/-3 frames = +/-15 ms) + remaining coarse (+/-8 frames = +/-40 ms)
            n_fine = min(2, max(1, (jitters_per_boundary - 1) // 2))
            n_coarse = max(1, jitters_per_boundary - 1 - n_fine)
            jitters = (
                [0]
                + rng.integers(-3, 4, size=n_fine).tolist()
                + rng.integers(-max_jitter_frames, max_jitter_frames + 1, size=n_coarse).tolist()
            )
            for j in jitters:
                c_jit = true_fr + int(j)
                if 2 <= c_jit < n_fr - 2:
                    sw, pw = br.extract_boundary_window_v2(ff, c_jit, c_l, c_r)
                    seqs_out.append(sw)
                    phs_out.append(pw)
                    y_out.append(float(-j))

    print(f"  [{nofs_path.name}] lang={lang} groups={len(groups)} units={stats['units']} boundaries={stats['boundaries']} samples={len(seqs_out)}")
    return seqs_out, phs_out, y_out, stats


def load_or_extract_dataset(
    data_dir: Path,
    cache_path: Optional[Path],
    rng: np.random.Generator,
    max_units_per_bank: int = 800,
    jitters_per_boundary: int = 5,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str]]:
    if cache_path is not None and cache_path.is_file():
        print(f"[Train] Loading cached v2 dataset from {cache_path} ...")
        d = np.load(str(cache_path), allow_pickle=False)
        return d["seqs"].astype(np.float32), d["phs"].astype(np.float32), d["y"].astype(np.float32), json.loads(str(d["sources_json"]))

    seqs_all: List[np.ndarray] = []
    phs_all: List[np.ndarray] = []
    y_all: List[float] = []
    sources: List[str] = []

    nofs_files = sorted(data_dir.rglob("*.nofs"))
    svpk_files = sorted(data_dir.rglob("*.svpk"))
    print(f"[Train] Found {len(nofs_files)} .nofs file(s) and {len(svpk_files)} .svpk archive(s) in {data_dir}")

    for nf in nofs_files:
        try:
            sq, ph, ys, _ = extract_samples_from_nofs_v2(nf, rng, max_units_per_bank, jitters_per_boundary)
            if sq:
                seqs_all.extend(sq); phs_all.extend(ph); y_all.extend(ys); sources.append(nf.name)
        except Exception as exc:
            print(f"  [WARN] Skipped {nf.name}: {exc}")

    for sf in svpk_files:
        try:
            with zipfile.ZipFile(sf, "r") as zf:
                inner_nofs = [n for n in zf.namelist() if n.lower().endswith(".nofs")]
                if not inner_nofs:
                    print(f"  [INFO] {sf.name} has no .nofs (likely AI-only bank) - skipping.")
                    continue
                with tempfile.TemporaryDirectory(prefix="silica_svpk_") as td:
                    for inner in inner_nofs:
                        tmp_nf = Path(td) / Path(inner).name
                        with zf.open(inner, "r") as src, open(tmp_nf, "wb") as dst:
                            dst.write(src.read())
                        sq, ph, ys, _ = extract_samples_from_nofs_v2(tmp_nf, rng, max_units_per_bank, jitters_per_boundary)
                        if sq:
                            seqs_all.extend(sq); phs_all.extend(ph); y_all.extend(ys); sources.append(f"{sf.name}:{Path(inner).name}")
        except Exception as exc:
            print(f"  [WARN] Skipped {sf.name}: {exc}")

    if not seqs_all:
        raise RuntimeError(f"No valid R2 STD .nofs/.svpk training samples found in {data_dir}")

    seqs_np = np.stack(seqs_all, axis=0).astype(np.float16)  # compact in cache
    phs_np = np.stack(phs_all, axis=0).astype(np.float16)
    y_np = np.asarray(y_all, dtype=np.float32)

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(str(cache_path), seqs=seqs_np, phs=phs_np, y=y_np, sources_json=json.dumps(sources))
        print(f"[Train] Saved feature cache -> {cache_path} ({cache_path.stat().st_size / (1024*1024):.1f} MB)")

    return seqs_np.astype(np.float32), phs_np.astype(np.float32), y_np, sources


def _train_torch_cnn(
    s_tr: np.ndarray,
    p_tr: np.ndarray,
    y_tr: np.ndarray,
    s_va: np.ndarray,
    p_va: np.ndarray,
    y_va: np.ndarray,
    epochs: int = 30,
    batch_size: int = 512,
    lr: float = 2e-3,
    seed: int = 42,
) -> Dict[str, np.ndarray]:
    import torch
    import torch.nn as nn

    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Train] Training v2 1D-CNN with PyTorch on {device} ...")

    class BoundaryCNN(nn.Module):
        def __init__(self):
            super().__init__()
            in_ch = br.V2_FRAME_FEAT_DIM + 2 * br.NUM_PHONE_CLASSES  # 37
            self.c1 = nn.Conv1d(in_ch, 48, kernel_size=5, padding=2)
            self.c2 = nn.Conv1d(48, 48, kernel_size=5, padding=2)
            self.c3 = nn.Conv1d(48, 32, kernel_size=3, padding=1)
            self.fc1 = nn.Linear(32 * 6 + 16, 64)
            self.fc2 = nn.Linear(64, 1)

        def forward(self, seq, ph):
            # seq: (B, 21, 21), ph: (B, 16)
            ph_t = ph.unsqueeze(1).expand(-1, seq.size(1), -1)
            x = torch.cat([seq, ph_t], dim=2).transpose(1, 2)  # (B, 37, 21)
            x = torch.relu(self.c1(x))
            x = torch.relu(self.c2(x))
            x = torch.relu(self.c3(x))  # (B, 32, 21)
            x_t = x.transpose(1, 2)     # (B, 21, 32)
            center = x_t[:, 8:13, :].reshape(seq.size(0), -1)
            gmean = x_t.mean(dim=1)
            feat = torch.cat([center, gmean, ph], dim=1)
            return self.fc2(torch.relu(self.fc1(feat))).squeeze(-1)

    model = BoundaryCNN().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    loss_fn = nn.SmoothL1Loss(beta=1.0)

    n_tr = len(s_tr)
    best_va = 1e9
    best_state = None

    for ep in range(1, epochs + 1):
        model.train()
        perm = np.random.permutation(n_tr)
        for i0 in range(0, n_tr, batch_size):
            idx = perm[i0 : i0 + batch_size]
            xb = torch.from_numpy(s_tr[idx]).to(device)
            pb = torch.from_numpy(p_tr[idx]).to(device)
            yb = torch.from_numpy(y_tr[idx]).to(device)
            opt.zero_grad()
            loss = loss_fn(model(xb, pb), yb)
            loss.backward()
            opt.step()
        sched.step()

        model.eval()
        preds = []
        with torch.no_grad():
            for i0 in range(0, len(s_va), 2048):
                xb = torch.from_numpy(s_va[i0 : i0 + 2048]).to(device)
                pb = torch.from_numpy(p_va[i0 : i0 + 2048]).to(device)
                preds.append(model(xb, pb).cpu().numpy())
        vp = np.clip(np.concatenate(preds), -br.MAX_SHIFT_FRAMES, br.MAX_SHIFT_FRAMES)
        va_mae = float(np.mean(np.abs(vp - y_va))) * 5.0
        w10 = float(np.mean(np.abs(vp - y_va) <= 2.0)) * 100.0
        w5 = float(np.mean(np.abs(vp - y_va) <= 1.0)) * 100.0
        if va_mae < best_va:
            best_va = va_mae
            best_state = {k: v.detach().cpu().numpy().copy() for k, v in model.state_dict().items()}
        if ep == 1 or ep % 5 == 0 or ep == epochs:
            print(f"  [CNN Epoch {ep:2d}/{epochs}] val_MAE={va_mae:.2f} ms | <=10ms: {w10:.1f}% | <=5ms: {w5:.1f}%")

    return {
        "c1_w": best_state["c1.weight"].astype(np.float32),
        "c1_b": best_state["c1.bias"].astype(np.float32),
        "c2_w": best_state["c2.weight"].astype(np.float32),
        "c2_b": best_state["c2.bias"].astype(np.float32),
        "c3_w": best_state["c3.weight"].astype(np.float32),
        "c3_b": best_state["c3.bias"].astype(np.float32),
        "fc1_w": best_state["fc1.weight"].T.astype(np.float32),
        "fc1_b": best_state["fc1.bias"].astype(np.float32),
        "fc2_w": best_state["fc2.weight"].T.astype(np.float32),
        "fc2_b": best_state["fc2.bias"].astype(np.float32),
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Train Silica v2 1D-CNN neural boundary refiner from R2 STD .nofs/.svpk banks.")
    ap.add_argument("--data", required=True, help="Folder containing R2 STD .nofs and/or .svpk files")
    ap.add_argument("--cache", default=None, help="Optional .npz feature cache path so decoding only runs once")
    ap.add_argument("--out", default=str(_THIS_DIR / "boundary_refiner.npz"), help="Output .npz weights path")
    ap.add_argument("--max-units-per-bank", type=int, default=800, help="Max units sampled per bank (default: 800)")
    ap.add_argument("--jitters", type=int, default=5, help="Training samples per boundary (default: 5)")
    ap.add_argument("--epochs", type=int, default=30, help="Training epochs (default: 30)")
    args = ap.parse_args(argv)

    t0 = time.perf_counter()
    rng = np.random.default_rng(42)
    cache_p = Path(args.cache) if args.cache else None
    seqs, phs, y, sources = load_or_extract_dataset(Path(args.data), cache_p, rng, args.max_units_per_bank, args.jitters)
    print(f"[Train] Total dataset: {len(seqs):,} windows across {len(sources)} bank(s).")

    perm = rng.permutation(len(seqs))
    seqs, phs, y = seqs[perm], phs[perm], y[perm]
    n_va = max(64, int(len(seqs) * 0.10))
    s_tr, p_tr, y_tr = seqs[n_va:], phs[n_va:], y[n_va:]
    s_va, p_va, y_va = seqs[:n_va], phs[:n_va], y[:n_va]

    ch_mean = s_tr.reshape(-1, br.V2_FRAME_FEAT_DIM).mean(axis=0).astype(np.float32)
    ch_std = np.maximum(s_tr.reshape(-1, br.V2_FRAME_FEAT_DIM).std(axis=0).astype(np.float32), np.float32(1e-3))
    s_tr_n = (s_tr - ch_mean[None, None, :]) / ch_std[None, None, :]
    s_va_n = (s_va - ch_mean[None, None, :]) / ch_std[None, None, :]

    raw_mae_ms = float(np.mean(np.abs(y_va))) * 5.0
    print(f"[Train] Baseline unrefined jitter MAE: {raw_mae_ms:.2f} ms")

    weights = _train_torch_cnn(s_tr_n, p_tr, y_tr, s_va_n, p_va, y_va, epochs=args.epochs)

    # Save weights & verify pure-NumPy inference matches PyTorch!
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    meta = {
        "version": 2,
        "arch": "cnn1d_v2",
        "num_samples": int(len(seqs)),
        "banks": sources,
        "raw_mae_ms": round(raw_mae_ms, 2),
    }
    np.savez_compressed(
        str(out_path),
        **weights,
        ch_mean=ch_mean,
        ch_std=ch_std,
        meta_json=json.dumps(meta),
    )

    # Verify pure-NumPy val MAE
    ref = br.NeuralBoundaryRefiner(out_path)
    vp_np = ref._predict_v2(s_va[:min(4096, len(s_va))], p_va[:min(4096, len(p_va))])
    yv_sub = y_va[:len(vp_np)]
    val_mae = float(np.mean(np.abs(vp_np - yv_sub))) * 5.0
    w10 = float(np.mean(np.abs(vp_np - yv_sub) <= 2.0)) * 100.0
    w5 = float(np.mean(np.abs(vp_np - yv_sub) <= 1.0)) * 100.0
    meta["val_mae_ms"] = round(val_mae, 2)
    meta["within_10ms_pct"] = round(w10, 1)
    meta["within_5ms_pct"] = round(w5, 1)
    np.savez_compressed(
        str(out_path),
        **weights,
        ch_mean=ch_mean,
        ch_std=ch_std,
        meta_json=json.dumps(meta),
    )
    elapsed = time.perf_counter() - t0
    print(
        f"[Train] DONE in {elapsed:.1f}s -> {out_path} ({out_path.stat().st_size / 1024:.1f} KB)\n"
        f"        Raw jitter MAE: {raw_mae_ms:.2f} ms -> Refined v2 CNN MAE: {val_mae:.2f} ms (<=10ms: {w10:.1f}%, <=5ms: {w5:.1f}%)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
