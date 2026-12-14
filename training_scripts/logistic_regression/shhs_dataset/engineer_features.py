"""Build causal minute-level heart-rate features from the two Level 1 exports."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from numba import njit

from level1.schema import SCHEMA as MINUTE_SCHEMA

KEYS = ["source", "participant_id", "session_id", "minute_index"]
METADATA = [*KEYS, "split"]
INPUT_COLUMNS = [*METADATA, "hr_valid", "heart_rate"]
LAGS = (1, 5, 10)
DEFAULT_WINDOWS = (5, 10, 15, 30)
RELATIVE_WINDOWS = (10, 30, 60)
STATISTICS = ("mean", "std", "range", "slope")


def feature_schema(windows):
    if (not windows or len(set(windows)) != len(windows)
            or any(type(w) is not int or w <= 0 for w in windows)):
        raise ValueError("Window lengths must be distinct positive integers")
    names = ["hr_current"]
    names.extend(f"hr_{field}_{lag}" for field in ("lag", "delta") for lag in LAGS)
    names.extend(f"hr_{field}_{w}" for w in windows for field in STATISTICS)
    names.extend(f"hr_relative_mean_{w}" for w in RELATIVE_WINDOWS)
    return pa.schema([MINUTE_SCHEMA.field(key) for key in METADATA]
                     + [pa.field(name, pa.float64()) for name in names])


@njit
def window_statistics(minutes, bpm, width, end):
    """Return centered statistics for the elapsed-time window ending at one row."""
    count = 0
    mean_x = mean_y = sum_xx = sum_yy = sum_xy = 0.0
    low, high = np.inf, -np.inf
    for j in range(end, -1, -1):
        x = minutes[j] - minutes[end]
        if x <= -width:
            break
        y = bpm[j]
        if np.isnan(y):
            continue
        count += 1
        # Welford updates keep variance and the OLS numerator centered.
        dx, dy = x - mean_x, y - mean_y
        mean_x += dx / count
        mean_y += dy / count
        sum_xx += dx * (x - mean_x)
        sum_yy += dy * (y - mean_y)
        sum_xy += dx * (y - mean_y)
        low, high = min(low, y), max(high, y)
    if not count:
        return np.nan, np.nan, np.nan, np.nan
    slope = sum_xy / sum_xx if count >= 2 else np.nan
    return mean_y, np.sqrt(max(0.0, sum_yy) / count), high - low, slope


@njit
def trailing_statistics(minutes, bpm, width):
    result = np.empty((len(bpm), 4))
    for end in range(len(bpm)):
        result[end, :] = window_statistics(minutes, bpm, width, end)
    return result


def session_features(session, windows, schema, gpu_statistics=None):
    minutes = session.minute_index.to_numpy(dtype=np.int64)
    if minutes[0] < 0 or np.any(np.diff(minutes) <= 0):
        raise ValueError("Minute indices must be nonnegative and unique within a session")
    bpm = session.heart_rate.to_numpy(dtype=float, na_value=np.nan)
    valid = session.hr_valid.to_numpy(dtype=bool)
    if not np.array_equal(valid, np.isfinite(bpm)) or np.any(bpm[valid] <= 0):
        raise ValueError("Level 1 HR validity disagrees with BPM")

    columns = {name: session[name] for name in METADATA}
    columns["hr_current"] = bpm
    for lag in LAGS:
        target = minutes - lag
        pos = np.searchsorted(minutes, target)
        # Positive lags guarantee pos never exceeds the current row.
        lagged = np.where(minutes[pos] == target, bpm[pos], np.nan)
        columns[f"hr_lag_{lag}"] = lagged
        columns[f"hr_delta_{lag}"] = bpm - lagged
    widths = sorted(set(windows).union(RELATIVE_WINDOWS))
    if gpu_statistics is None:
        statistics = (trailing_statistics(minutes, bpm, width) for width in widths)
    else:
        statistics = gpu_statistics(minutes, bpm, widths)
    for width, stats in zip(widths, statistics):
        if width in windows:
            for i, name in enumerate(STATISTICS):
                columns[f"hr_{name}_{width}"] = stats[:, i]
        if width in RELATIVE_WINDOWS:
            columns[f"hr_relative_mean_{width}"] = bpm - stats[:, 0]
    return pa.Table.from_arrays(
        [pa.array(columns[f.name], type=f.type, from_pandas=True) for f in schema], schema=schema
    )


def export_source(source, input_dir, destination, windows, schema, gpu_statistics=None):
    path = input_dir / f"{source}_minutes.parquet"
    frame = pd.read_parquet(path, columns=INPUT_COLUMNS)
    if frame[METADATA + ["hr_valid"]].isna().any().any() or not frame.source.eq(source).all():
        raise ValueError(f"Invalid source, minute key, split or validity flag in {path}")
    allowed = {"external_test"} if source == "wearable" else {"train", "validation", "holdout"}
    if not frame.split.isin(allowed).all() or frame.groupby("participant_id").split.nunique().gt(1).any():
        raise ValueError(f"Unexpected or inconsistent participant split in {path}")
    frame = frame.sort_values(KEYS)
    with pq.ParquetWriter(destination, schema, compression="zstd") as writer:
        for _, session in frame.groupby(KEYS[:-1], sort=False):
            writer.write_table(session_features(session, windows, schema, gpu_statistics))
    if pq.read_metadata(destination).num_rows != len(frame):
        raise ValueError(f"Export lost minute rows for {source}")
    return len(frame)


def run(input_dir, out, windows, device="cpu"):
    schema = feature_schema(windows)
    gpu_statistics = None
    if device == "cuda":
        from cuda_features import cuda_backend

        gpu_statistics = cuda_backend(window_statistics.py_func)
    elif device != "cpu":
        raise ValueError(f"Unsupported device: {device}")
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out) as staging:
        paths = []
        for source in ("shhs", "wearable"):
            path = Path(staging) / f"{source}_features.parquet"
            count = export_source(source, input_dir, path, windows, schema, gpu_statistics)
            paths.append(path)
            print(f"{source}: {count:,} minutes, {len(schema) - len(METADATA)} HR features", flush=True)
        for path in paths:
            path.replace(out / path.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=Path("outputs/level1"))
    parser.add_argument("--out", type=Path, default=Path("outputs/level2"))
    parser.add_argument("--windows", type=int, nargs="+", default=DEFAULT_WINDOWS, metavar="MINUTES")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu",
                        help="Processor for trailing HR statistics (default: cpu)")
    args = parser.parse_args()
    run(args.input_dir, args.out, args.windows, args.device)
