#!/usr/bin/env python3
"""
generate_attacks.py

Generate synthetic attack classes from cleaned SGCC data and extract features.

Outputs (in --out-dir):
 - sequences.npz : contains arrays:
    ids (n_consumers_selected), dates (seq_len strings),
    X_seq (n_samples, seq_len, float32),
    y (n_samples,) int labels,
    features (n_samples, n_features) float32,
    sample_ids (n_samples) original consumer id,
    consumer_idx (n_samples) index in selected consumers,
    attack_map (dict) label->attack_name
    X_trend (n_samples, seq_len) float32  # NEW: trend series for each sample
    X_seasonal (n_samples, seq_len) float32  # NEW: seasonal (detrended) series
 - features.csv : features + label + sample metadata
 - splits.json : train/val/test consumer lists and counts

Defaults tuned for CPU: n_normals=3000, seq_len=365, stride=365 (one per consumer)
Use --help for options.
"""
import argparse
import os
import json
from typing import List

import numpy as np
import pandas as pd
from scipy import stats
from tqdm import tqdm
from sklearn.model_selection import train_test_split

# -------------------- Attack functions --------------------
# small realistic noise added (noise_scale) to each attack to avoid perfectly deterministic synthetic patterns

def scaling_attack(x: np.ndarray, alpha: float = None, rng=None, noise_scale: float = 0.02) -> np.ndarray:
    """Global or per-day scaling. If alpha None, sample scalar in [0.3, 0.8]. Adds small multiplicative noise."""
    rng = np.random.default_rng() if rng is None else rng
    if alpha is None:
        alpha = float(rng.uniform(0.3, 0.8))
    y = alpha * x.astype(float)
    if noise_scale and noise_scale > 0:
        y = y * (1.0 + rng.normal(0.0, noise_scale, size=y.shape))
    return y

def flat_attack(x: np.ndarray, alpha: float = None, rng=None, noise_scale: float = 0.02) -> np.ndarray:
    """Replace with mean(x) * alpha, alpha in (0.1, 0.6) if None. Add tiny noise to avoid perfectly flat lines."""
    rng = np.random.default_rng() if rng is None else rng
    mu = float(np.nanmean(x))
    if alpha is None:
        alpha = float(rng.uniform(0.1, 0.6))
    y = np.full_like(x, mu * alpha).astype(float)
    if noise_scale and noise_scale > 0:
        y = y * (1.0 + rng.normal(0.0, noise_scale, size=y.shape))
    return y

def zero_span_attack(x: np.ndarray, min_span: int = 3, max_span:int = None, rng=None, noise_scale: float = 0.01) -> np.ndarray:
    """Set a contiguous random span of days to zero. Small noise elsewhere keeps realism."""
    rng = np.random.default_rng() if rng is None else rng
    n = x.shape[0]
    if max_span is None:
        max_span = max(3, n // 5)
    span = int(rng.integers(min_span, max_span+1))
    start = int(rng.integers(0, n - span + 1))
    y = x.copy().astype(float)
    y[start:start+span] = 0.0
    if noise_scale and noise_scale > 0:
        # add very small noise outside the zero span
        mask = np.ones(n, dtype=bool)
        mask[start:start+span] = False
        y[mask] = y[mask] * (1.0 + rng.normal(0.0, noise_scale, size=mask.sum()))
    return y

def cra_d_attack(x: np.ndarray, p: float = 0.05, q: float = 0.05, lam: float = None, rng=None,
                 soft_weights: bool = False, noise_scale: float = 0.02) -> np.ndarray:
    """
    CRA-D: Cross-Day Energy Redistribution (daily) with small stochastic perturbation.
    """
    rng = np.random.default_rng() if rng is None else rng
    n = x.shape[0]
    k_p = max(1, int(round(p * n)))
    k_l = max(1, int(round(q * n)))
    order = np.argsort(x)  # ascending
    lows_idx = order[:k_l]
    peaks_idx = order[-k_p:]
    if lam is None:
        lam = float(rng.uniform(0.3, 0.9))
    y = x.copy().astype(float)
    clipped = (1.0 - lam) * y[peaks_idx]
    y[peaks_idx] = lam * y[peaks_idx]
    E_clip = clipped.sum()
    if k_l > 0:
        if soft_weights:
            w = rng.random(k_l)
            w = w / w.sum()
            y[lows_idx] = y[lows_idx] + E_clip * w
        else:
            y[lows_idx] = y[lows_idx] + (E_clip / float(k_l))
    # small multiplicative noise
    if noise_scale and noise_scale > 0:
        y = y * (1.0 + rng.normal(0.0, noise_scale, size=y.shape))
    return y

def ptsd_attack(x: np.ndarray, q: float = 0.1, gamma: float = None, rng=None, smooth_w: int = 3, noise_scale: float = 0.02) -> np.ndarray:
    """
    PTSD: Probabilistic Temporal Suppression with smoothing and small noise.
    """
    rng = np.random.default_rng() if rng is None else rng
    n = x.shape[0]
    if gamma is None:
        gamma = float(rng.uniform(0.3, 0.9))
    m = rng.random(n) > q  # if True -> keep, False -> suppressed
    y = x.copy().astype(float)
    y[~m] = gamma * y[~m]
    # smooth
    if smooth_w and smooth_w > 1:
        kernel = np.ones(smooth_w) / float(smooth_w)
        y = np.convolve(y, kernel, mode='same')
    # small multiplicative noise
    if noise_scale and noise_scale > 0:
        y = y * (1.0 + rng.normal(0.0, noise_scale, size=y.shape))
    return y

# -------------------- Utilities --------------------

def sliding_windows(seq: np.ndarray, seq_len: int, stride: int) -> List[np.ndarray]:
    """Return list of windows (views copied) from 1D seq."""
    n = seq.shape[0]
    if seq_len >= n:
        return [seq.copy()]
    windows = []
    for start in range(0, n - seq_len + 1, stride):
        windows.append(seq[start:start+seq_len].copy())
    return windows

def ensure_finite(x: np.ndarray) -> np.ndarray:
    """Replace inf/nan with zeros or reasonable finite replacement."""
    x = x.copy()
    if np.isnan(x).any() or np.isinf(x).any():
        finite_mask = np.isfinite(x)
        if np.any(finite_mask):
            max_finite = float(np.nanmax(x[finite_mask]))
            x = np.nan_to_num(x, nan=0.0, posinf=max_finite, neginf=0.0)
        else:
            x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    return x

# -------------------- Feature extraction --------------------

def compute_features(seq: np.ndarray) -> np.ndarray:
    """
    Compute a compact set of features from a 1D sequence (raw values)
    Returns a 14-d vector (same as before).
    """
    x = seq.astype(float)
    n = x.size
    # basic stats
    total_energy = np.nansum(x)
    mean = np.nanmean(x)
    std = np.nanstd(x)
    skew = float(stats.skew(x, bias=False)) if n > 2 else 0.0
    kurt = float(stats.kurtosis(x, bias=False)) if n > 3 else 0.0
    maxv = float(np.nanmax(x))
    minv = float(np.nanmin(x))
    zero_days = int(np.sum(x <= 0.0))
    med_abs_dev = float(np.nanmedian(np.abs(x - np.nanmedian(x))))
    # peak related
    peak_count = int(np.sum(x > (mean + std))) if std > 0 else 0
    peak_to_avg = (maxv / (mean + 1e-9)) if mean != 0 else 0.0
    # autocorr lag1
    if n >= 2:
        xm = x - mean
        denom = np.nansum(xm**2)
        num = np.nansum(xm[:-1] * xm[1:])
        autocorr1 = float(num / (denom + 1e-9))
    else:
        autocorr1 = 0.0
    # FFT energy
    try:
        freqs = np.fft.rfft(x - mean)
        power = np.abs(freqs)**2
        total_power = power.sum() + 1e-9
        # exclude DC (index 0)
        if power.size > 1:
            topk = np.sort(power[1:])[-3:] if power.size-1 >= 3 else power[1:]
            top_power = np.sum(topk)
            top_power_ratio = float(top_power / total_power)
        else:
            top_power_ratio = 0.0
    except Exception:
        top_power_ratio = 0.0
    # entropy
    try:
        hist, _ = np.histogram(x, bins=20, density=True)
        hist = hist + 1e-12
        probs = hist / hist.sum()
        entropy = float(-np.sum(probs * np.log(probs)))
    except Exception:
        entropy = 0.0
    feats = np.array([
        total_energy, mean, std, skew, kurt, maxv, minv, zero_days,
        med_abs_dev, peak_count, peak_to_avg, autocorr1, top_power_ratio, entropy
    ], dtype=np.float32)
    return feats

# -------------------- Orchestration --------------------

def generate_dataset(npz_path: str,
                     out_dir: str,
                     n_normals: int = 3000,
                     seq_len: int = 365,
                     stride: int = None,
                     random_seed: int = 42,
                     train_frac: float = 0.7,
                     val_frac: float = 0.15,
                     attack_list: List[str] = None):
    """
    Main pipeline:
     - Load cleaned_consumers.npz (ids, flags, imputed, normalized, dates)
     - Sample n_normals consumers (with flags==0)
     - For each consumer, produce windows (seq_len, stride)
     - For each window produce: normal + each attack variant => sample
     - Compute features for each sample and save arrays and CSV
    """
    rng = np.random.default_rng(random_seed)
    os.makedirs(out_dir, exist_ok=True)
    if attack_list is None:
        attack_list = ['normal', 'scaling', 'flat', 'zero', 'cra_d', 'ptsd']
    attack_map = {i: name for i, name in enumerate(attack_list)}
    # load
    data = np.load(npz_path, allow_pickle=True)
    ids_all = data['ids'].astype(str)
    flags_all = data['flags'].astype(int)
    imputed = data['imputed'].astype(float)  # shape (n_consumers_total, n_days)
    normalized = data['normalized'].astype(float)
    dates = data['dates'].astype(str)
    n_consumers_total, n_days = imputed.shape
    print(f"Loaded cleaned npz: {npz_path} -> consumers {n_consumers_total}, days {n_days}")

    # choose consumers with flag==0
    normal_idx = np.where(flags_all == 0)[0]
    if normal_idx.size == 0:
        raise RuntimeError("No normal consumers found (flags==0). Use cleaned file with normal examples.")
    n_normals = min(n_normals, normal_idx.size)
    chosen_consumers = rng.choice(normal_idx, size=n_normals, replace=False)
    chosen_ids = ids_all[chosen_consumers].tolist()
    print(f"Selected {n_normals} normal consumers (indices sample).")

    if stride is None:
        stride = seq_len

    # split consumers into train/val/test (consumer-level split)
    train_cons, temp_cons = train_test_split(chosen_consumers, train_size=train_frac, random_state=random_seed, shuffle=True)
    val_cons, test_cons = train_test_split(temp_cons, train_size=val_frac/(1-train_frac), random_state=random_seed, shuffle=True)
    print(f"Consumer splits -> train: {len(train_cons)}, val: {len(val_cons)}, test: {len(test_cons)}")

    samples_seq = []
    samples_y = []
    samples_feat = []
    samples_cons_id = []
    samples_cons_idx = []
    samples_split = []  # 'train'/'val'/'test'
    samples_date_start = []
    samples_trend = []     # NEW: store per-sample trend series
    samples_seasonal = []  # NEW: store per-sample seasonal series

    # function to create one sample from a window (raw values)
    def create_sample_from_window(cons_idx: int, start:int, seq: np.ndarray, label_idx:int):
        # ensure finite
        seq = ensure_finite(seq.astype(float))
        # compute trend (7-day centered rolling mean) and seasonal(component)
        # use pandas rolling for convenience; min_periods=1 to avoid NaNs
        ser = pd.Series(seq)
        trend = ser.rolling(window=7, center=True, min_periods=1).mean().to_numpy().astype(float)
        seasonal = seq - trend
        # compute base features on raw seq (original behaviour)
        feats_raw = compute_features(seq)  # 14 dims
        # compute seasonal stats (use compute_features and pick a few informative entries)
        feats_seasonal = compute_features(seasonal)
        # pull selected seasonal/trend stats to augment features:
        # trend_mean, trend_std, seasonal_mean, seasonal_std, seasonal_autocorr1, seasonal_top_power_ratio, seasonal_entropy
        trend_mean = float(np.nanmean(trend))
        trend_std = float(np.nanstd(trend))
        seasonal_mean = float(feats_seasonal[1])  # mean
        seasonal_std = float(feats_seasonal[2])   # std
        seasonal_autocorr1 = float(feats_seasonal[11]) if feats_seasonal.size > 11 else 0.0
        seasonal_top_pow = float(feats_seasonal[12]) if feats_seasonal.size > 12 else 0.0
        seasonal_entropy = float(feats_seasonal[13]) if feats_seasonal.size > 13 else 0.0
        # concatenate to form augmented feature vector
        aug_feats = np.concatenate([
            feats_raw,
            np.array([trend_mean, trend_std, seasonal_mean, seasonal_std, seasonal_autocorr1, seasonal_top_pow, seasonal_entropy], dtype=np.float32)
        ]).astype(np.float32)
        samples_seq.append(seq.astype(np.float32))
        samples_feat.append(aug_feats)
        samples_y.append(label_idx)
        samples_cons_id.append(str(ids_all[cons_idx]))
        samples_cons_idx.append(int(cons_idx))
        samples_date_start.append(int(start))
        samples_trend.append(trend.astype(np.float32))
        samples_seasonal.append(seasonal.astype(np.float32))
        return

    # iterate consumers and windows
    all_consumer_list = [('train', train_cons), ('val', val_cons), ('test', test_cons)]
    pbar = tqdm(all_consumer_list, desc="Splitting")
    for split_name, cons_list in pbar:
        for c in tqdm(cons_list, desc=f"Consumers-{split_name}", leave=False):
            raw_series = imputed[c, :]  # use raw imputed values for attacks (preserves scale)
            norm_series = normalized[c, :]  # optional use (kept for compatibility)
            windows = sliding_windows(raw_series, seq_len=seq_len, stride=stride)
            for w_i, win in enumerate(windows):
                # For each window generate samples for each attack
                #  label 0 => normal (keep original)
                create_sample_from_window(c, w_i*stride, win, 0)
                # scaling
                create_sample_from_window(c, w_i*stride, scaling_attack(win, rng=rng, noise_scale=0.02), 1)
                # flat
                create_sample_from_window(c, w_i*stride, flat_attack(win, rng=rng, noise_scale=0.02), 2)
                # zero-span
                create_sample_from_window(c, w_i*stride, zero_span_attack(win, rng=rng, noise_scale=0.01), 3)
                # CRA-D
                create_sample_from_window(c, w_i*stride, cra_d_attack(win, p=0.05, q=0.05, rng=rng, noise_scale=0.02), 4)
                # PTSD
                create_sample_from_window(c, w_i*stride, ptsd_attack(win, q=0.12, rng=rng, smooth_w=3, noise_scale=0.02), 5)
            # end windows
    # end consumer loops

    # convert lists to arrays
    X_seq = np.stack(samples_seq, axis=0).astype(np.float32)  # (n_samples, seq_len)
    y = np.array(samples_y, dtype=np.int32)
    feats = np.stack(samples_feat, axis=0).astype(np.float32)  # now augmented features (14 + 7 = 21)
    sample_ids = np.array(samples_cons_id, dtype='str')
    cons_idx_arr = np.array(samples_cons_idx, dtype=np.int32)
    date_starts = np.array(samples_date_start, dtype=np.int32)
    X_trend = np.stack(samples_trend, axis=0).astype(np.float32)    # (n_samples, seq_len)
    X_seasonal = np.stack(samples_seasonal, axis=0).astype(np.float32)  # (n_samples, seq_len)
    n_samples = X_seq.shape[0]
    print(f"Generated samples: {n_samples} (seq_len={seq_len})")

    # Save arrays (npz). Keep original arrays plus new trend/seasonal arrays.
    out_npz = os.path.join(out_dir, 'sequences.npz')
    np.savez_compressed(out_npz,
                        X_seq=X_seq,
                        y=y,
                        features=feats,
                        sample_ids=sample_ids,
                        consumer_idx=cons_idx_arr,
                        date_start=date_starts,
                        attack_map=json.dumps(attack_map),
                        dates=dates,
                        X_trend=X_trend,
                        X_seasonal=X_seasonal)
    print("Saved dataset arrays to:", out_npz)

    # prepare feature CSV (update columns to reflect augmented features)
    feature_columns = [
        "total_energy", "mean", "std", "skew", "kurtosis", "max", "min", "zero_days",
        "median_abs_dev", "peak_count", "peak_to_avg", "autocorr1", "top_power_ratio", "entropy"
    ]
    # appended trend/seasonal stats:
    feature_columns += [
        "trend_mean", "trend_std", "seasonal_mean", "seasonal_std",
        "seasonal_autocorr1", "seasonal_top_power_ratio", "seasonal_entropy"
    ]
    df_feat = pd.DataFrame(feats, columns=feature_columns)
    df_feat['label'] = y
    df_feat['label_name'] = df_feat['label'].map(lambda t: attack_map.get(int(t), 'unk'))
    df_feat['sample_id'] = sample_ids
    df_feat['consumer_idx'] = cons_idx_arr
    df_feat['date_start_idx'] = date_starts
    csv_out = os.path.join(out_dir, 'features.csv')
    df_feat.to_csv(csv_out, index=False)
    print("Saved features CSV to:", csv_out)

    # save split metadata (consumer-level)
    splits = {
        'train_consumers': [int(c) for c in train_cons.tolist()],
        'val_consumers': [int(c) for c in val_cons.tolist()],
        'test_consumers': [int(c) for c in test_cons.tolist()],
        'n_samples': int(n_samples),
        'attack_map': attack_map
    }
    with open(os.path.join(out_dir, 'splits.json'), 'w') as f:
        json.dump(splits, f, indent=2)
    print("Saved splits metadata.")

    return out_npz, csv_out, splits

# -------------------- CLI --------------------

# -------------------- CLI --------------------

def cli():
    p = argparse.ArgumentParser()

    p.add_argument(
        '--npz',
        required=True,
        help='Path to cleaned_consumers.npz'
    )

    p.add_argument(
        '--out-dir',
        default='dataset_attacks',
        help='Output directory'
    )

    # CHANGED FOR LONDON DATASET
    p.add_argument(
        '--n-normals',
        default=2000,
        type=int,
        help='Number of normal consumers to sample'
    )

    p.add_argument(
        '--seq-len',
        default=90,
        type=int,
        help='Sequence length (days)'
    )

    p.add_argument(
        '--stride',
        default=30,
        type=int,
        help='Stride for sliding windows'
    )

    p.add_argument(
        '--seed',
        default=42,
        type=int,
        help='Random seed'
    )

    p.add_argument(
        '--train-frac',
        default=0.7,
        type=float,
        help='Training fraction'
    )

    p.add_argument(
        '--val-frac',
        default=0.15,
        type=float,
        help='Validation fraction'
    )

    args = p.parse_args()

    out_npz, csv_out, splits = generate_dataset(
        npz_path=args.npz,
        out_dir=args.out_dir,
        n_normals=args.n_normals,
        seq_len=args.seq_len,
        stride=args.stride,
        random_seed=args.seed,
        train_frac=args.train_frac,
        val_frac=args.val_frac
    )

    print("\n===================================")
    print("Dataset generation completed")
    print("===================================")
    print("Sequences :", out_npz)
    print("Features  :", csv_out)
    print("Splits    :", os.path.join(args.out_dir, "splits.json"))


if __name__ == '__main__':
    cli()