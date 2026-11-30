#!/usr/bin/env python3
"""
clean_london.py

Convert London Smart Meter daily_dataset.csv
to SGCC-compatible cleaned_consumers.npz

Output:
    cleaned_consumers.npz
        ids
        flags
        imputed
        normalized
        dates
"""

import argparse
import os
import numpy as np
import pandas as pd


def normalize_per_row(arr):
    mean = np.mean(arr, axis=1, keepdims=True)
    std = np.std(arr, axis=1, keepdims=True)

    std[std < 1e-8] = 1.0

    return (arr - mean) / std


def clip_outliers(arr, q_low=0.01, q_high=0.99):
    lows = np.quantile(arr, q_low, axis=1)
    highs = np.quantile(arr, q_high, axis=1)

    arr = np.maximum(arr, lows[:, None])
    arr = np.minimum(arr, highs[:, None])

    return arr


def main(args):

    os.makedirs(args.out_dir, exist_ok=True)

    print("\nLoading London dataset...")
    df = pd.read_csv(args.input)

    print("Rows:", len(df))

    # Keep only required columns
    df = df[['LCLid', 'day', 'energy_sum']]

    # Convert dates
    df['day'] = pd.to_datetime(
        df['day'],
        dayfirst=True,
        errors='coerce'
    )

    df = df.dropna()

    print("Pivoting dataset...")

    pivot = df.pivot(
        index='LCLid',
        columns='day',
        values='energy_sum'
    )

    pivot = pivot.sort_index(axis=1)

    print("Original shape:", pivot.shape)

    # Remove consumers with too much missing data
    keep = pivot.isna().mean(axis=1) < args.max_missing

    pivot = pivot[keep]

    print("After filtering:", pivot.shape)

    # Interpolation
    print("Interpolating missing values...")

    pivot = pivot.interpolate(
        axis=1,
        limit_direction='both'
    )

    pivot = pivot.ffill(axis=1)
    pivot = pivot.bfill(axis=1)

    arr = pivot.values.astype(np.float32)

    # Remaining NaNs -> row median
    med = np.nanmedian(arr, axis=1)

    inds = np.where(np.isnan(arr))

    arr[inds] = med[inds[0]]

    arr = np.nan_to_num(arr)

    # Optional clipping
    if args.clip:
        print("Clipping outliers...")
        arr = clip_outliers(arr)

    # Normalization
    print("Normalizing...")

    arr_norm = normalize_per_row(arr)

    arr_norm = np.clip(
        arr_norm,
        -50,
        50
    )

    ids = pivot.index.astype(str).values

    # London has no attack labels
    flags = np.zeros(
        len(ids),
        dtype=np.int32
    )

    dates = np.array(
        [str(x.date()) for x in pivot.columns]
    )

    print("\nSummary")
    print("Consumers:", len(ids))
    print("Days:", len(dates))

    outfile = os.path.join(
        args.out_dir,
        "cleaned_consumers.npz"
    )

    np.savez_compressed(
        outfile,
        ids=ids,
        flags=flags,
        imputed=arr.astype(np.float32),
        normalized=arr_norm.astype(np.float32),
        dates=dates
    )

    print("\nSaved:", outfile)


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input",
        required=True
    )

    parser.add_argument(
        "--out-dir",
        default="cleaned_london"
    )

    parser.add_argument(
        "--max-missing",
        type=float,
        default=0.2
    )

    parser.add_argument(
        "--clip",
        action="store_true"
    )

    args = parser.parse_args()

    main(args)