#!/usr/bin/env python3
"""
clean.py - SGCC dataset cleaner (fast, vectorized)

Usage:
    python clean.py --input data.csv --out-dir cleaned --min-non-missing-fraction 0.7

This script:
- detects ID and FLAG columns
- detects date columns (headers like '2014/1/1' or '01/01/2014')
- drops consumers with too many missing days
- performs vectorized interpolation + ffill/bfill + row-median fallback
- optional outlier clipping (per-row quantile clipping)
- per-row normalization (zscore or minmax) or none
- writes cleaned_wide.csv, cleaned_wide_normalized.csv, cleaned_long.csv
- writes cleaned_consumers.npz (ids, flags, imputed, normalized, dates)
"""
import argparse
import os
import re
from typing import List, Tuple, Optional

import numpy as np
import pandas as pd

# ---------- config helpers ----------
DATE_RE = re.compile(r'^\d{1,4}[/-]\d{1,2}[/-]\d{1,4}$')  # loose header pattern like 2014/1/1 or 01-01-2014


def find_id_and_flag_columns(df: pd.DataFrame) -> Tuple[str, Optional[str]]:
    """Find ID and FLAG columns. Returns (id_col, flag_col_or_None)."""
    cols = list(df.columns)
    id_candidates = ['cons_no', 'consno', 'cons', 'id', 'consumer', 'cons_no']
    flag_candidates = ['flag', 'label', 'theft', 'target', 'y']

    found_id = None
    for c in cols:
        cn = c.lower()
        if any(tok == cn or tok in cn for tok in id_candidates):
            found_id = c
            break
    if found_id is None:
        found_id = cols[0]

    found_flag = None
    for c in reversed(cols):
        cn = c.lower()
        if cn in flag_candidates or any(tok == cn or tok in cn for tok in flag_candidates):
            found_flag = c
            break

    # fallback: if last column looks like 0/1 integers and is not ID, use it
    if found_flag is None and cols[-1] != found_id:
        try:
            sample = pd.to_numeric(df[cols[-1]], errors='coerce').dropna().unique()
            # treat as flag if values subset of {0,1}
            if sample.size > 0 and set(np.unique(sample)).issubset({0, 1}):
                found_flag = cols[-1]
        except Exception:
            found_flag = None

    return found_id, found_flag


def try_parse_column_name_to_date(name: str) -> Optional[pd.Timestamp]:
    """Try to parse a header string into a pd.Timestamp using likely formats."""
    if name is None:
        return None
    # try common formats
    for fmt in ("%Y/%m/%d", "%Y-%m-%d", "%m/%d/%Y", "%d/%m/%Y", "%Y/%d/%m"):
        try:
            return pd.to_datetime(name, format=fmt, errors='raise')
        except Exception:
            pass
    # fallback to pandas parser (slower)
    try:
        return pd.to_datetime(name, errors='coerce')
    except Exception:
        return None


def detect_date_columns(df: pd.DataFrame, ignore_cols: List[str]) -> List[str]:
    """Detect which column headers are date-like (returns list of column names)."""
    date_cols = []
    for c in df.columns:
        if c in ignore_cols:
            continue
        name = str(c).strip()
        # quick regex on header
        if DATE_RE.match(name):
            # further validate by parsing
            dt = try_parse_column_name_to_date(name)
            if dt is not None and not pd.isna(dt):
                date_cols.append(c)
            else:
                # still accept if looks like numeric column header but values numeric
                # skip for now, let fallback handle
                pass
    # fallback: if none or very few found, assume numeric columns (except id/flag) are dates
    if len(date_cols) == 0:
        possible = [c for c in df.columns if c not in ignore_cols]
        numeric = [c for c in possible if pd.api.types.is_numeric_dtype(df[c])]
        if len(numeric) >= 10:
            return numeric
    return date_cols


# ---------- core fast cleaning pipeline ----------

def load_csv_robust(path: str, nrows_preview: int = None) -> pd.DataFrame:
    kwargs = {'low_memory': False}
    if nrows_preview:
        kwargs['nrows'] = nrows_preview
    try:
        df = pd.read_csv(path, **kwargs)
    except UnicodeDecodeError:
        df = pd.read_csv(path, encoding='latin1', **kwargs)
    return df


def drop_high_missing_rows(df_wide: pd.DataFrame, date_cols: List[str], min_non_missing_fraction: float):
    n_dates = len(date_cols)
    non_missing_counts = df_wide[date_cols].notna().sum(axis=1)
    keep_mask = non_missing_counts >= (min_non_missing_fraction * n_dates)
    n_drop = (~keep_mask).sum()
    print(f"Dropping {n_drop} consumers with less than {min_non_missing_fraction*100:.1f}% non-missing days.")
    return df_wide.loc[keep_mask].reset_index(drop=True)


def clip_outliers_vectorized(arr: np.ndarray, lower_q=0.01, upper_q=0.99):
    """Clip each row using its quantiles (vectorized)."""
    # arr shape: (n_rows, n_cols)
    lows = np.nanquantile(arr, lower_q, axis=1)  # shape (n_rows,)
    highs = np.nanquantile(arr, upper_q, axis=1)  # shape (n_rows,)
    # expand dims
    lows_exp = lows[:, None]
    highs_exp = highs[:, None]
    # where highs <= lows, avoid clipping
    mask_valid = (highs_exp > lows_exp)
    # perform clipping where valid; keep NaNs as NaN
    res = arr.copy()
    # vectorized clip for all rows
    res = np.where(mask_valid, np.minimum(np.maximum(res, lows_exp), highs_exp), res)
    return res


def normalize_per_row_vectorized(arr: np.ndarray, method: str = 'zscore'):
    """Normalize each row (consumer) separately (vectorized)."""
    if method == 'minmax':
        minv = np.nanmin(arr, axis=1, keepdims=True)
        maxv = np.nanmax(arr, axis=1, keepdims=True)
        denom = (maxv - minv)
        denom[denom == 0] = 1.0
        return (arr - minv) / denom
    else:  # zscore
        mean = np.nanmean(arr, axis=1, keepdims=True)
        std = np.nanstd(arr, axis=1, keepdims=True)
        std[std == 0] = 1.0
        return (arr - mean) / std


def clean_sgcc_csv(
    input_path: str,
    out_dir: str,
    min_non_missing_fraction: float = 0.7,
    roll_window: int = 30,
    clip_outliers: bool = True,
    normalize: str = 'zscore',
    save_npz: bool = True
):
    os.makedirs(out_dir, exist_ok=True)
    print("Loading CSV:", input_path)
    df = load_csv_robust(input_path)
    print("Loaded dataframe shape:", df.shape)
    print("Columns sample:", df.columns[:6].tolist(), "...", df.columns[-6:].tolist())
    print("Dtypes sample:\n", df.dtypes.head(10))

    # detect id and flag
    id_col, flag_col = find_id_and_flag_columns(df)
    print("Detected ID column:", id_col, " FLAG column:", flag_col)

    ignore_cols = [id_col]
    if flag_col is not None:
        ignore_cols.append(flag_col)

    # detect date columns
    date_cols = detect_date_columns(df, ignore_cols)
    if len(date_cols) == 0:
        raise ValueError("No date-like columns detected. Make sure columns are date headers.")
    # parse/standardize date ordering
    parsed = [(c, try_parse_column_name_to_date(str(c))) for c in date_cols]
    parsed_sorted = sorted(parsed, key=lambda x: (x[1] is None, x[1]))
    date_cols_sorted = [p[0] for p in parsed_sorted]
    print(f"Detected {len(date_cols_sorted)} date columns (first 5): {date_cols_sorted[:5]}")

    # ensure FLAG numeric 0/1 if present
    if flag_col is not None:
        df[flag_col] = pd.to_numeric(df[flag_col], errors='coerce').fillna(0).astype(int)
    else:
        # If no flag column, create zeros
        df['_FLAG_PLACEHOLDER_'] = 0
        flag_col = '_FLAG_PLACEHOLDER_'

    # drop rows with huge missing fraction
    df_clean = drop_high_missing_rows(df, date_cols_sorted, min_non_missing_fraction)

    # vectorized numeric matrix for date columns
    data_df = df_clean[date_cols_sorted].replace([np.inf, -np.inf], np.nan).astype(float)
    print("Numeric matrix shape (rows=consumers, cols=days):", data_df.shape)

    # vectorized interpolation across columns (time axis)
    # use pandas interpolate across axis=1 (columns)
    data_df = data_df.interpolate(axis=1, method='linear', limit_direction='both')

    # forward/backward fill remaining gaps along time axis
    data_df = data_df.ffill(axis=1).bfill(axis=1)

    # remaining NaNs -> fill with row median (vectorized)
    arr = data_df.values  # shape (n_rows, n_days)
    row_medians = np.nanmedian(arr, axis=1)
    # replace NaN medians (rows entirely NaN) with 0
    row_medians = np.where(np.isnan(row_medians), 0.0, row_medians)
    # fill NaNs with row medians
    nan_mask = np.isnan(arr)
    if nan_mask.any():
        arr[nan_mask] = np.repeat(row_medians[:, None], arr.shape[1], axis=1)[nan_mask]

    # optional outlier clipping (vectorized)
    if clip_outliers:
        print("Clipping outliers per consumer by 1%/99% quantiles (vectorized)")
        arr = clip_outliers_vectorized(arr, lower_q=0.01, upper_q=0.99)

    # normalization per row
    if normalize:
        print("Normalizing per consumer with method:", normalize)
        arr_norm = normalize_per_row_vectorized(arr, method=normalize)
    else:
        arr_norm = arr.copy()

    # prepare outputs
    cons_ids = df_clean[id_col].astype(str).tolist()
    flags = df_clean[flag_col].astype(int).values if flag_col in df_clean.columns else np.zeros(len(cons_ids), dtype=int)

    # save cleaned wide CSV (raw imputed)
    cleaned_wide = pd.DataFrame(arr, columns=date_cols_sorted)
    cleaned_wide.insert(0, id_col, cons_ids)
    cleaned_wide[flag_col] = flags
    wide_out = os.path.join(out_dir, 'cleaned_wide.csv')
    cleaned_wide.to_csv(wide_out, index=False)
    print("Saved cleaned wide CSV:", wide_out)

    # save normalized wide CSV
    norm_wide = pd.DataFrame(arr_norm, columns=date_cols_sorted)
    norm_wide.insert(0, id_col, cons_ids)
    norm_wide[flag_col] = flags
    norm_out = os.path.join(out_dir, 'cleaned_wide_normalized.csv')
    norm_wide.to_csv(norm_out, index=False)
    print("Saved normalized wide CSV:", norm_out)

    # produce long format using melt (fast)
    long_df = pd.melt(
        norm_wide,
        id_vars=[id_col, flag_col],
        value_vars=date_cols_sorted,
        var_name='date',
        value_name='consumption'
    )
    # optional: try to parse 'date' column to datetime (best-effort)
    long_df['date_parsed'] = pd.to_datetime(long_df['date'].astype(str), errors='coerce')
    long_out = os.path.join(out_dir, 'cleaned_long.csv')
    long_df.to_csv(long_out, index=False)
    print("Saved cleaned long CSV:", long_out)

    # save npz arrays
    if save_npz:
        dates_parsed = [try_parse_column_name_to_date(str(c)) or str(c) for c in date_cols_sorted]
        npz_path = os.path.join(out_dir, 'cleaned_consumers.npz')
        np.savez_compressed(
            npz_path,
            ids=np.array(cons_ids, dtype='str'),
            flags=np.array(flags, dtype=int),
            imputed=arr,
            normalized=arr_norm,
            dates=np.array([str(d) for d in dates_parsed], dtype='str')
        )
        print("Saved per-consumer arrays to:", npz_path)

    # summary
    print("--- Summary ---")
    print("n_consumers:", len(cons_ids))
    print("n_days:", len(date_cols_sorted))
    unique, counts = np.unique(flags, return_counts=True)
    print("Label distribution:", dict(zip(unique.tolist(), counts.tolist())))
    print("Finished cleaning.")


# ---------- CLI ----------
if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument('--input', required=True, help='Input CSV path')
    p.add_argument('--out-dir', default='cleaned', help='Output directory')
    p.add_argument('--min-non-missing-fraction', default=0.7, type=float,
                   help='Minimum fraction of days that must be non-missing to keep a consumer (0-1)')
    p.add_argument('--roll-window', default=30, type=int, help='Rolling window (days) for seasonal imputation - not used in vectorized flow but kept for compatibility')
    p.add_argument('--no-clip', dest='clip', action='store_false', help='Disable outlier clipping')
    p.add_argument('--normalize', default='zscore', choices=['zscore', 'minmax', 'none'],
                   help='Per-row normalization method')
    p.add_argument('--no-npz', dest='save_npz', action='store_false', help='Do not save npz per-consumer')
    args = p.parse_args()

    clean_sgcc_csv(
        input_path=args.input,
        out_dir=args.out_dir,
        min_non_missing_fraction=args.min_non_missing_fraction,
        roll_window=args.roll_window,
        clip_outliers=args.clip,
        normalize=(None if args.normalize == 'none' else args.normalize),
        save_npz=args.save_npz
    )
