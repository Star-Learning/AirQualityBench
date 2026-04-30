from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, DefaultDict, Dict, Iterable, List, Optional
import warnings
warnings.filterwarnings("ignore")


import pandas as pd

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover
    tqdm = None

EXPECTED_COLUMNS = {
    "location_id",
    "sensors_id",
    "location",
    "datetime",
    "lat",
    "lon",
    "parameter",
    "units",
    "value",
}

READ_COLUMNS = [
    "location_id",
    "sensors_id",
    "location",
    "datetime",
    "lat",
    "lon",
    "parameter",
    "units",
    "value",
]

NS_PER_HOUR = 3_600_000_000_000


@dataclass
class LocationState:
    location_id: int
    lat: Optional[float] = None
    lon: Optional[float] = None
    location_name: Optional[str] = None
    observed_hours: int = 0
    first_hour_ordinal: Optional[int] = None
    last_hour_ordinal: Optional[int] = None
    last_seen_hour_ordinal: Optional[int] = None
    current_streak: int = 0
    longest_consecutive_hours: int = 0
    n_segments: int = 0
    parameters: set[str] = field(default_factory=set)
    train_hours: int = 0
    val_hours: int = 0
    test_hours: int = 0


@dataclass
class ParameterState:
    parameter: str
    n_location_hours: int = 0
    locations: set[int] = field(default_factory=set)
    hours: set[int] = field(default_factory=set)


@dataclass
class DayLocationRecord:
    location_id: int
    lat: Optional[float] = None
    lon: Optional[float] = None
    location_name: Optional[str] = None
    hours: set[int] = field(default_factory=set)
    parameters: set[str] = field(default_factory=set)
    parameter_hours: DefaultDict[str, set[int]] = field(default_factory=lambda: defaultdict(set))


def parse_date_yyyymmdd(value: str) -> pd.Timestamp:
    return pd.to_datetime(value, format="%Y%m%d", errors="raise")


def floor_to_hour_ordinal(dt_series: pd.Series) -> pd.Series:
    # datetime64[ns] -> integer ordinal of hours since epoch.
    return dt_series.view("int64") // NS_PER_HOUR


def ordinal_to_timestamp(hour_ordinal: Optional[int]) -> pd.Timestamp | pd.NaT:
    if hour_ordinal is None:
        return pd.NaT
    return pd.to_datetime(hour_ordinal * NS_PER_HOUR)


def build_hour_iterable(items: Iterable[Any], *, desc: str, unit: str, disable: bool, leave: bool = True):
    if disable or tqdm is None:
        return items
    return tqdm(items, desc=desc, unit=unit, leave=leave)


def list_day_dirs(root_dir: str | Path, start_date: str, end_date: str) -> List[Path]:
    root = Path(root_dir)
    if not root.exists():
        raise FileNotFoundError(f"Root directory not found: {root}")

    start_ts = parse_date_yyyymmdd(start_date)
    end_ts = parse_date_yyyymmdd(end_date)
    if start_ts > end_ts:
        raise ValueError(f"start_date {start_date} must be <= end_date {end_date}")

    day_dirs: List[Path] = []
    for path in root.iterdir():
        if not (path.is_dir() and len(path.name) == 8 and path.name.isdigit()):
            continue
        try:
            day_ts = parse_date_yyyymmdd(path.name)
        except Exception:
            continue
        if start_ts <= day_ts <= end_ts:
            day_dirs.append(path)

    day_dirs.sort(key=lambda x: x.name)
    return day_dirs


def list_csv_files(day_dir: str | Path) -> List[Path]:
    return sorted(Path(day_dir).glob("*.csv"))


def read_single_csv(csv_path: str | Path) -> pd.DataFrame:
    usecols = [
        "location_id",
        "sensors_id",
        "location",
        "datetime",
        "lat",
        "lon",
        "parameter",
        "units",
        "value",
    ]

    df = pd.read_csv(
        csv_path,
        usecols=lambda c: c in usecols,
        engine="pyarrow",
    )

    df.columns = [str(c).strip() for c in df.columns]

    if "value" in df.columns:
        df["value"] = pd.to_numeric(df["value"], errors="coerce")
    if "location_id" in df.columns:
        df["location_id"] = pd.to_numeric(df["location_id"], errors="coerce")
    if "sensors_id" in df.columns:
        df["sensors_id"] = pd.to_numeric(df["sensors_id"], errors="coerce")
    if "lat" in df.columns:
        df["lat"] = pd.to_numeric(df["lat"], errors="coerce")
    if "lon" in df.columns:
        df["lon"] = pd.to_numeric(df["lon"], errors="coerce")
    if "datetime" in df.columns:
        df["datetime"] = pd.to_datetime(df["datetime"], errors="coerce", utc=True)

    return df


def classify_split(dt: pd.Timestamp, train_end: pd.Timestamp, val_end: pd.Timestamp, test_end: pd.Timestamp) -> str:
    if dt <= train_end:
        return "train"
    if dt <= val_end:
        return "val"
    if dt <= test_end:
        return "test"
    return "out_of_range"


def summarize_single_csv(csv_path: str | Path) -> Dict[str, Any]:
    csv_path = Path(csv_path)

    try:
        df = read_single_csv(csv_path)
        missing_cols = sorted(EXPECTED_COLUMNS - set(df.columns))

        if "datetime" not in df.columns or "location_id" not in df.columns:
            return {
                "file_summary": {
                    "file_name": csv_path.name,
                    "read_ok": False,
                    "error": "Required columns missing: datetime or location_id",
                },
                "location_records": [],
            }

        df = df[df["datetime"].notna() & df["location_id"].notna()].copy()
        if df.empty:
            return {
                "file_summary": {
                    "file_name": csv_path.name,
                    "read_ok": True,
                    "error": None,
                    "missing_columns": "|".join(missing_cols),
                    "n_rows": 0,
                    "n_parameters": 0,
                    "parameters": "",
                    "n_location_ids": 0,
                    "location_ids": "",
                    "n_sensor_ids": 0,
                    "sensor_ids": "",
                    "location_name": "",
                    "units": "",
                    "min_datetime": pd.NaT,
                    "max_datetime": pd.NaT,
                    "min_hour": pd.NaT,
                    "max_hour": pd.NaT,
                    "n_unique_hours": 0,
                    "lat": None,
                    "lon": None,
                },
                "location_records": [],
            }

        df["location_id"] = df["location_id"].astype("Int64")
        df["hour_ordinal"] = floor_to_hour_ordinal(df["datetime"].dt.floor("H"))

        location_ids = sorted([int(x) for x in df["location_id"].dropna().unique().tolist()])
        sensor_ids = sorted([int(x) for x in df["sensors_id"].dropna().unique().tolist()]) if "sensors_id" in df.columns else []
        parameters = sorted([str(x) for x in df["parameter"].dropna().unique().tolist()]) if "parameter" in df.columns else []
        units = sorted([str(x) for x in df["units"].dropna().unique().tolist()]) if "units" in df.columns else []
        locations = sorted([str(x) for x in df["location"].dropna().unique().tolist()]) if "location" in df.columns else []

        file_summary = {
            "file_name": csv_path.name,
            "read_ok": True,
            "error": None,
            "missing_columns": "|".join(missing_cols),
            "n_rows": int(len(df)),
            "n_parameters": int(len(parameters)),
            "parameters": "|".join(parameters),
            "n_location_ids": int(len(location_ids)),
            "location_ids": "|".join(map(str, location_ids)),
            "n_sensor_ids": int(len(sensor_ids)),
            "sensor_ids": "|".join(map(str, sensor_ids)),
            "location_name": "|".join(locations),
            "units": "|".join(units),
            "min_datetime": df["datetime"].min(),
            "max_datetime": df["datetime"].max(),
            "min_hour": pd.to_datetime(df["hour_ordinal"].min() * NS_PER_HOUR, utc=True),
            "max_hour": pd.to_datetime(df["hour_ordinal"].max() * NS_PER_HOUR, utc=True),
            "n_unique_hours": int(df["hour_ordinal"].nunique()),
            "lat": df["lat"].dropna().iloc[0] if "lat" in df.columns and df["lat"].notna().any() else None,
            "lon": df["lon"].dropna().iloc[0] if "lon" in df.columns and df["lon"].notna().any() else None,
        }

        grouped = df.groupby(["location_id", "parameter"], dropna=True)["hour_ordinal"].unique().reset_index()
        meta = df.groupby("location_id", dropna=True).agg(
            lat=("lat", "first"),
            lon=("lon", "first"),
            location_name=("location", "first"),
        )

        by_location: Dict[int, DayLocationRecord] = {}
        for _, row in grouped.iterrows():
            loc_id = int(row["location_id"])
            parameter = str(row["parameter"])
            rec = by_location.get(loc_id)
            if rec is None:
                rec = DayLocationRecord(location_id=loc_id)
                if loc_id in meta.index:
                    rec.lat = None if pd.isna(meta.at[loc_id, "lat"]) else float(meta.at[loc_id, "lat"])
                    rec.lon = None if pd.isna(meta.at[loc_id, "lon"]) else float(meta.at[loc_id, "lon"])
                    rec.location_name = None if pd.isna(meta.at[loc_id, "location_name"]) else str(meta.at[loc_id, "location_name"])
                by_location[loc_id] = rec

            hours = {int(x) for x in row["hour_ordinal"] if pd.notna(x)}
            rec.hours.update(hours)
            rec.parameters.add(parameter)
            rec.parameter_hours[parameter].update(hours)

        return {
            "file_summary": file_summary,
            "location_records": list(by_location.values()),
        }
    except Exception as exc:
        return {
            "file_summary": {
                "file_name": csv_path.name,
                "read_ok": False,
                "error": str(exc),
            },
            "location_records": [],
        }


def merge_day_location_records(records: List[DayLocationRecord]) -> Dict[int, DayLocationRecord]:
    merged: Dict[int, DayLocationRecord] = {}
    for rec in records:
        tgt = merged.get(rec.location_id)
        if tgt is None:
            tgt = DayLocationRecord(location_id=rec.location_id)
            merged[rec.location_id] = tgt

        if tgt.lat is None and rec.lat is not None:
            tgt.lat = rec.lat
        if tgt.lon is None and rec.lon is not None:
            tgt.lon = rec.lon
        if tgt.location_name is None and rec.location_name is not None:
            tgt.location_name = rec.location_name

        tgt.hours.update(rec.hours)
        tgt.parameters.update(rec.parameters)
        for parameter, hours in rec.parameter_hours.items():
            tgt.parameter_hours[parameter].update(hours)
    return merged


def update_location_state(state: LocationState, hours_sorted: List[int], split_lookup: Dict[int, str]) -> None:
    for hour_ordinal in hours_sorted:
        if state.first_hour_ordinal is None or hour_ordinal < state.first_hour_ordinal:
            state.first_hour_ordinal = hour_ordinal
        if state.last_hour_ordinal is None or hour_ordinal > state.last_hour_ordinal:
            state.last_hour_ordinal = hour_ordinal

        if state.last_seen_hour_ordinal is None:
            state.n_segments = 1
            state.current_streak = 1
            state.longest_consecutive_hours = max(state.longest_consecutive_hours, 1)
            state.observed_hours += 1
            state.last_seen_hour_ordinal = hour_ordinal
        elif hour_ordinal == state.last_seen_hour_ordinal:
            continue
        else:
            if hour_ordinal == state.last_seen_hour_ordinal + 1:
                state.current_streak += 1
            else:
                state.n_segments += 1
                state.current_streak = 1
            state.longest_consecutive_hours = max(state.longest_consecutive_hours, state.current_streak)
            state.observed_hours += 1
            state.last_seen_hour_ordinal = hour_ordinal

        split_name = split_lookup.get(hour_ordinal, "out_of_range")
        if split_name == "train":
            state.train_hours += 1
        elif split_name == "val":
            state.val_hours += 1
        elif split_name == "test":
            state.test_hours += 1


def scan_dataset_hourly(
    root_dir: str | Path,
    start_date: str,
    end_date: str,
    max_days: Optional[int] = None,
    verbose: bool = True,
    num_workers: int = 8,
    train_end_date: str = "20231231",
    val_end_date: str = "20241231",
    test_end_date: str = "20251231",
) -> Dict[str, Any]:
    day_dirs = list_day_dirs(root_dir, start_date, end_date)
    if max_days is not None:
        day_dirs = day_dirs[:max_days]

    file_summary_rows: List[Dict[str, Any]] = []
    hourly_active_counter: Counter[int] = Counter()
    location_states: Dict[int, LocationState] = {}
    parameter_states: Dict[str, ParameterState] = {}
    split_counts = {
        "train": {"n_location_hours": 0, "locations": set(), "hours": set()},
        "val": {"n_location_hours": 0, "locations": set(), "hours": set()},
        "test": {"n_location_hours": 0, "locations": set(), "hours": set()},
    }

    train_end = parse_date_yyyymmdd(train_end_date) + pd.Timedelta(hours=23, minutes=59, seconds=59)
    val_end = parse_date_yyyymmdd(val_end_date) + pd.Timedelta(hours=23, minutes=59, seconds=59)
    test_end = parse_date_yyyymmdd(test_end_date) + pd.Timedelta(hours=23, minutes=59, seconds=59)

    split_lookup: Dict[int, str] = {}
    hour_range = pd.date_range(
        start=parse_date_yyyymmdd(start_date),
        end=parse_date_yyyymmdd(end_date) + pd.Timedelta(hours=23),
        freq="H",
        tz="UTC",
    )
    for hour_ts in hour_range:
        split_lookup[int(hour_ts.value // NS_PER_HOUR)] = classify_split(hour_ts.tz_convert(None), train_end, val_end, test_end)

    day_iter = build_hour_iterable(day_dirs, desc="Days", unit="day", disable=not verbose)

    for day_dir in day_iter:
        csv_files = list_csv_files(day_dir)
        if not csv_files:
            continue

        location_records: List[DayLocationRecord] = []
        futures = []
        with ProcessPoolExecutor(max_workers=max(1, num_workers)) as executor:
            for csv_path in csv_files:
                futures.append(executor.submit(summarize_single_csv, csv_path))

            future_iter = as_completed(futures)
            future_iter = build_hour_iterable(
                future_iter,
                desc=f"Files {day_dir.name}",
                unit="file",
                disable=not verbose,
                leave=False,
            )
            for future in future_iter:
                result = future.result()
                file_row = result["file_summary"]
                file_row["day"] = parse_date_yyyymmdd(day_dir.name)
                file_row["day_dir"] = day_dir.name
                file_summary_rows.append(file_row)
                location_records.extend(result["location_records"])

        merged_day = merge_day_location_records(location_records)
        for loc_id, rec in merged_day.items():
            hours_sorted = sorted(rec.hours)
            if not hours_sorted:
                continue

            state = location_states.get(loc_id)
            if state is None:
                state = LocationState(location_id=loc_id)
                location_states[loc_id] = state

            if state.lat is None and rec.lat is not None:
                state.lat = rec.lat
            if state.lon is None and rec.lon is not None:
                state.lon = rec.lon
            if state.location_name is None and rec.location_name is not None:
                state.location_name = rec.location_name
            state.parameters.update(rec.parameters)

            update_location_state(state, hours_sorted, split_lookup)

            for hour_ordinal in hours_sorted:
                hourly_active_counter[hour_ordinal] += 1
                split_name = split_lookup.get(hour_ordinal, "out_of_range")
                if split_name in split_counts:
                    split_counts[split_name]["n_location_hours"] += 1
                    split_counts[split_name]["locations"].add(loc_id)
                    split_counts[split_name]["hours"].add(hour_ordinal)

            for parameter, hours in rec.parameter_hours.items():
                p_state = parameter_states.get(parameter)
                if p_state is None:
                    p_state = ParameterState(parameter=parameter)
                    parameter_states[parameter] = p_state
                p_state.n_location_hours += len(hours)
                p_state.locations.add(loc_id)
                p_state.hours.update(hours)

    file_summary_df = pd.DataFrame(file_summary_rows)
    if not file_summary_df.empty:
        for col in ["day", "min_datetime", "max_datetime", "min_hour", "max_hour"]:
            if col in file_summary_df.columns:
                file_summary_df[col] = pd.to_datetime(file_summary_df[col], utc=True, errors="coerce")

    hourly_active_rows = []
    for hour_ordinal, count in sorted(hourly_active_counter.items()):
        hour_ts = pd.to_datetime(hour_ordinal * NS_PER_HOUR, utc=True)
        hourly_active_rows.append(
            {
                "hour": hour_ts,
                "day": hour_ts.floor("D"),
                "split": split_lookup.get(hour_ordinal, "out_of_range"),
                "n_active_locations": int(count),
            }
        )
    hourly_active_df = pd.DataFrame(hourly_active_rows)

    location_rows = []
    total_hours = len(hour_range)
    train_total_hours = sum(1 for v in split_lookup.values() if v == "train")
    val_total_hours = sum(1 for v in split_lookup.values() if v == "val")
    test_total_hours = sum(1 for v in split_lookup.values() if v == "test")

    for loc_id, state in location_states.items():
        coverage_ratio = state.observed_hours / total_hours if total_hours > 0 else 0.0
        location_rows.append(
            {
                "location_id": loc_id,
                "location_name": state.location_name,
                "lat": state.lat,
                "lon": state.lon,
                "parameters": "|".join(sorted(state.parameters)),
                "n_observed_hours": int(state.observed_hours),
                "first_hour": ordinal_to_timestamp(state.first_hour_ordinal),
                "last_hour": ordinal_to_timestamp(state.last_hour_ordinal),
                "coverage_ratio": coverage_ratio,
                "coverage_percent": coverage_ratio * 100.0,
                "longest_consecutive_hours": int(state.longest_consecutive_hours),
                "n_segments": int(state.n_segments),
                "train_hours": int(state.train_hours),
                "val_hours": int(state.val_hours),
                "test_hours": int(state.test_hours),
                "train_coverage_ratio": (state.train_hours / train_total_hours) if train_total_hours > 0 else 0.0,
                "val_coverage_ratio": (state.val_hours / val_total_hours) if val_total_hours > 0 else 0.0,
                "test_coverage_ratio": (state.test_hours / test_total_hours) if test_total_hours > 0 else 0.0,
            }
        )
    location_hourly_coverage_df = pd.DataFrame(location_rows).sort_values(
        ["coverage_ratio", "n_observed_hours"], ascending=[False, False]
    ) if location_rows else pd.DataFrame(columns=[
        "location_id", "location_name", "lat", "lon", "parameters", "n_observed_hours", "first_hour", "last_hour",
        "coverage_ratio", "coverage_percent", "longest_consecutive_hours", "n_segments", "train_hours", "val_hours",
        "test_hours", "train_coverage_ratio", "val_coverage_ratio", "test_coverage_ratio"
    ])

    parameter_rows = []
    for parameter, state in sorted(parameter_states.items()):
        parameter_rows.append(
            {
                "parameter": parameter,
                "n_location_hours": int(state.n_location_hours),
                "n_locations": int(len(state.locations)),
                "n_hours": int(len(state.hours)),
            }
        )
    parameter_presence_df = pd.DataFrame(parameter_rows).sort_values(
        "n_location_hours", ascending=False
    ) if parameter_rows else pd.DataFrame(columns=["parameter", "n_location_hours", "n_locations", "n_hours"])

    split_rows = []
    for split_name in ["train", "val", "test"]:
        split_rows.append(
            {
                "split": split_name,
                "n_location_hours": int(split_counts[split_name]["n_location_hours"]),
                "n_locations": int(len(split_counts[split_name]["locations"])),
                "n_hours": int(len(split_counts[split_name]["hours"])),
            }
        )
    split_overview_df = pd.DataFrame(split_rows)

    overview = {
        "start_date": parse_date_yyyymmdd(start_date),
        "end_date": parse_date_yyyymmdd(end_date),
        "train_end_date": parse_date_yyyymmdd(train_end_date),
        "val_end_date": parse_date_yyyymmdd(val_end_date),
        "test_end_date": parse_date_yyyymmdd(test_end_date),
        "n_days_scanned": int(len(day_dirs)),
        "n_files": int((file_summary_df["read_ok"] == True).sum()) if not file_summary_df.empty and "read_ok" in file_summary_df.columns else 0,
        "n_failed_files": int((file_summary_df["read_ok"] == False).sum()) if not file_summary_df.empty and "read_ok" in file_summary_df.columns else 0,
        "n_unique_locations": int(len(location_states)),
        "n_unique_hours": int(len(hourly_active_counter)),
        "train_total_hours": int(train_total_hours),
        "val_total_hours": int(val_total_hours),
        "test_total_hours": int(test_total_hours),
    }

    return {
        "overview": overview,
        "file_summary": file_summary_df,
        "hourly_active": hourly_active_df,
        "location_hourly_coverage": location_hourly_coverage_df,
        "parameter_presence": parameter_presence_df,
        "split_overview": split_overview_df,
    }


def build_benchmark_candidate_table(
    location_hourly_coverage_df: pd.DataFrame,
    min_coverage_ratio: float = 0.7,
    min_longest_streak_hours: int = 24 * 30,
    min_train_coverage_ratio: float = 0.6,
    min_val_coverage_ratio: float = 0.8,
    min_test_coverage_ratio: float = 0.8,
) -> pd.DataFrame:
    if location_hourly_coverage_df.empty:
        return location_hourly_coverage_df.copy()

    out = location_hourly_coverage_df.copy()
    out["is_candidate"] = (
        (out["coverage_ratio"] >= float(min_coverage_ratio))
        & (out["longest_consecutive_hours"] >= int(min_longest_streak_hours))
        & (out["train_coverage_ratio"] >= float(min_train_coverage_ratio))
        & (out["val_coverage_ratio"] >= float(min_val_coverage_ratio))
        & (out["test_coverage_ratio"] >= float(min_test_coverage_ratio))
    )
    return out.sort_values(
        ["is_candidate", "coverage_ratio", "longest_consecutive_hours"],
        ascending=[False, False, False],
    ).reset_index(drop=True)


def save_results(results: Dict[str, Any], output_dir: str | Path) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    overview_df = pd.DataFrame([results["overview"]])
    overview_df.to_csv(output_dir / "overview.csv", index=False)

    for key, value in results.items():
        if key == "overview":
            continue
        if isinstance(value, pd.DataFrame):
            value.to_csv(output_dir / f"{key}.csv", index=False)


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Compute hourly statistics for OpenAQ folder dataset.")
    parser.add_argument("--root_dir", type=str, required=True, help="Root directory, e.g. /workspace/xuxing/data/openaq/openaq_daily_2017_2025")
    parser.add_argument("--start_date", type=str, default="20210101", help="Start date in YYYYMMDD")
    parser.add_argument("--end_date", type=str, default="20251231", help="End date in YYYYMMDD")
    parser.add_argument("--output_dir", type=str, default="./openaq_hourly_stats_output", help="Directory to save CSV outputs")
    parser.add_argument("--max_days", type=int, default=None, help="Only scan the first N days after filtering by date")
    parser.add_argument("--num_workers", type=int, default=8, help="Number of threads for reading CSV files")
    parser.add_argument("--train_end_date", type=str, default="20231231", help="Train split end date in YYYYMMDD")
    parser.add_argument("--val_end_date", type=str, default="20241231", help="Validation split end date in YYYYMMDD")
    parser.add_argument("--test_end_date", type=str, default="20251231", help="Test split end date in YYYYMMDD")
    parser.add_argument("--min_coverage_ratio", type=float, default=0.7, help="Minimum overall hourly coverage ratio for benchmark candidate flag")
    parser.add_argument("--min_longest_streak_hours", type=int, default=24 * 30, help="Minimum longest consecutive observed hours for benchmark candidate flag")
    parser.add_argument("--min_train_coverage_ratio", type=float, default=0.6, help="Minimum train split hourly coverage ratio for benchmark candidate flag")
    parser.add_argument("--min_val_coverage_ratio", type=float, default=0.8, help="Minimum validation split hourly coverage ratio for benchmark candidate flag")
    parser.add_argument("--min_test_coverage_ratio", type=float, default=0.8, help="Minimum test split hourly coverage ratio for benchmark candidate flag")
    parser.add_argument("--quiet", action="store_true", help="Disable progress bars")
    return parser


def main() -> None:
    args = build_argparser().parse_args()

    results = scan_dataset_hourly(
        root_dir=args.root_dir,
        start_date=args.start_date,
        end_date=args.end_date,
        max_days=args.max_days,
        verbose=not args.quiet,
        num_workers=args.num_workers,
        train_end_date=args.train_end_date,
        val_end_date=args.val_end_date,
        test_end_date=args.test_end_date,
    )
    results["benchmark_candidates"] = build_benchmark_candidate_table(
        results["location_hourly_coverage"],
        min_coverage_ratio=args.min_coverage_ratio,
        min_longest_streak_hours=args.min_longest_streak_hours,
        min_train_coverage_ratio=args.min_train_coverage_ratio,
        min_val_coverage_ratio=args.min_val_coverage_ratio,
        min_test_coverage_ratio=args.min_test_coverage_ratio,
    )
    save_results(results, args.output_dir)

    print("\n[done] overview:")
    for key, value in results["overview"].items():
        print(f"  {key}: {value}")
    print(f"\n[done] tables saved to: {Path(args.output_dir).resolve()}")


if __name__ == "__main__":
    main()
