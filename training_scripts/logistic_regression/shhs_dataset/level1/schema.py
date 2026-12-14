"""Shared minute schema and invariants for both data sources."""

import numpy as np
import pandas as pd
import pyarrow as pa

STAGES = ["Awake", "Light", "Deep", "REM"]
STRING = pa.string()
UTC = pa.timestamp("us", tz="UTC")
SCHEMA = pa.schema(
    [
        ("source", STRING),
        ("participant_id", STRING),
        ("session_id", STRING),
        ("minute_index", pa.int32()),
        ("elapsed_seconds", pa.int32()),
        ("timestamp", UTC),
        ("heart_rate", pa.float64()),
        ("sleep_stage", pa.int8()),
        ("stage_name", STRING),
        ("hr_valid", pa.bool_()),
        ("stage_valid", pa.bool_()),
        ("stage_transition", pa.bool_()),
        ("split", STRING),
        ("ecg_valid_seconds", pa.float64()),
        ("hr_reading_count", pa.int32()),
        ("original_hr_timestamp", UTC),
        ("original_stage", STRING),
        ("quality_flags", STRING),
        ("session_type", STRING),
        ("recording_id", STRING),
        ("raw_stage_epoch_1", STRING),
        ("raw_stage_epoch_2", STRING),
        ("raw_code_epoch_1", STRING),
        ("raw_code_epoch_2", STRING),
        ("clinical_stage", STRING),
    ]
)


def minute_table(columns):
    n = len(columns["heart_rate"])
    columns["minute_index"] = np.arange(n, dtype=np.int32)
    columns["elapsed_seconds"] = columns["minute_index"] * 60
    columns["hr_valid"] = pd.notna(columns["heart_rate"])
    columns["stage_valid"] = pd.notna(columns["stage_name"])
    columns["sleep_stage"] = [STAGES.index(x) if pd.notna(x) else None for x in columns["stage_name"]]
    arrays = []
    for field in SCHEMA:
        values = columns.get(field.name)
        if values is None:
            arr = pa.nulls(n, field.type)
        else:
            if isinstance(values, str):
                values = [values] * n
            arr = pa.array(values, type=field.type, from_pandas=True)
        arrays.append(arr)
    return pa.Table.from_arrays(arrays, schema=SCHEMA)


def validate_file(path, source):
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(path)
    if pf.schema_arrow != SCHEMA:
        raise ValueError(f"Unexpected schema in {path}")
    keys, splits = set(), {}
    for i in range(pf.num_row_groups):
        df = pf.read_row_group(i).to_pandas()
        if df.empty:
            continue
        ids = df[["source", "participant_id", "session_id", "split"]].drop_duplicates()
        if len(ids) != 1:
            raise ValueError("Expected one recording per row group")
        origin, pid, session, split = ids.iloc[0]
        key = origin, pid, session
        if origin != source or key in keys or splits.setdefault(pid, split) != split:
            raise ValueError("Invalid source, duplicate session or split leakage")
        keys.add(key)
        valid_splits = {"external_test"} if source == "wearable" else {"train", "validation", "holdout"}
        if split not in valid_splits or not pid.startswith("BAND_" if source == "wearable" else "SHHS_"):
            raise ValueError("Invalid partition or participant namespace")
        np.testing.assert_array_equal(df.minute_index, np.arange(len(df)))
        np.testing.assert_array_equal(df.elapsed_seconds, df.minute_index * 60)
        np.testing.assert_array_equal(df.hr_valid, df.heart_rate.notna())
        np.testing.assert_array_equal(df.stage_valid, df.stage_transition.notna())
        np.testing.assert_array_equal(df.stage_valid, df.sleep_stage.notna())
        np.testing.assert_array_equal(df.stage_valid, df.stage_name.notna())
        mapped = df.loc[df.stage_valid]
        np.testing.assert_array_equal(mapped.stage_name, [STAGES[int(x)] for x in mapped.sleep_stage])
        if not np.isfinite(df.heart_rate.dropna()).all() or (df.heart_rate.dropna() <= 0).any():
            raise ValueError("Invalid BPM")
        if source == "shhs":
            if (
                df.timestamp.notna().any()
                or not df.ecg_valid_seconds.between(0, 60).all()
                or not (df.hr_valid == (df.ecg_valid_seconds >= 45)).all()
            ):
                raise ValueError("Invalid SHHS clock or ECG coverage")
        elif (
            df.timestamp.isna().any()
            or not df.timestamp.diff().iloc[1:].eq(pd.Timedelta(minutes=1)).all()
            or not (df.hr_valid == df.hr_reading_count.gt(0)).all()
            or df.clinical_stage.notna().any()
        ):
            raise ValueError("Invalid wearable grid, count or clinical stage")
    return len(keys)
