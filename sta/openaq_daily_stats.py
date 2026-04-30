from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed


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


def parse_date_yyyymmdd(value: str) -> pd.Timestamp:
    """Parse YYYYMMDD string to pandas Timestamp."""
    return pd.to_datetime(value, format="%Y%m%d", errors="raise")



def list_day_dirs(root_dir: str | Path, start_date: str, end_date: str) -> List[Path]:
    """
    List date folders under root_dir whose folder name is YYYYMMDD and falls within [start_date, end_date].
    """
    root = Path(root_dir)
    if not root.exists():
        raise FileNotFoundError(f"Root directory not found: {root}")

    start_ts = parse_date_yyyymmdd(start_date)
    end_ts = parse_date_yyyymmdd(end_date)
    if start_ts > end_ts:
        raise ValueError(f"start_date {start_date} must be <= end_date {end_date}")

    day_dirs: List[Path] = []
    for p in root.iterdir():
        if not (p.is_dir() and len(p.name) == 8 and p.name.isdigit()):
            continue
        try:
            day_ts = parse_date_yyyymmdd(p.name)
        except Exception:
            continue
        if start_ts <= day_ts <= end_ts:
            day_dirs.append(p)

    day_dirs.sort(key=lambda x: x.name)
    return day_dirs



def list_csv_files(day_dir: str | Path) -> List[Path]:
    """List all CSV files under a single day folder."""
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
    df = pd.read_csv(csv_path, usecols=lambda c: c in usecols)
    df.columns = [str(c).strip() for c in df.columns]

    if "datetime" in df.columns:
        df["datetime"] = pd.to_datetime(df["datetime"], errors="coerce")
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

    return df



def summarize_single_csv(csv_path: str | Path, day_ts: pd.Timestamp, day_dir_name: str) -> Dict:
    csv_path = Path(csv_path)

    try:
        df = read_single_csv(csv_path)
        missing_cols = sorted(EXPECTED_COLUMNS - set(df.columns))

        location_ids = sorted([int(x) for x in df["location_id"].dropna().unique().tolist()]) if "location_id" in df.columns else []
        sensor_ids = sorted([int(x) for x in df["sensors_id"].dropna().unique().tolist()]) if "sensors_id" in df.columns else []
        parameters = sorted([str(x) for x in df["parameter"].dropna().unique().tolist()]) if "parameter" in df.columns else []
        units = sorted([str(x) for x in df["units"].dropna().unique().tolist()]) if "units" in df.columns else []
        locations = sorted([str(x) for x in df["location"].dropna().unique().tolist()]) if "location" in df.columns else []

        return {
            "day": day_ts,
            "day_dir": day_dir_name,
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
            "min_datetime": df["datetime"].min() if "datetime" in df.columns else pd.NaT,
            "max_datetime": df["datetime"].max() if "datetime" in df.columns else pd.NaT,
            "lat": df["lat"].dropna().iloc[0] if "lat" in df.columns and df["lat"].notna().any() else None,
            "lon": df["lon"].dropna().iloc[0] if "lon" in df.columns and df["lon"].notna().any() else None,
        }
    except Exception as e:
        return {
            "day": day_ts,
            "day_dir": day_dir_name,
            "file_name": csv_path.name,
            "read_ok": False,
            "error": str(e),
        }



def scan_dataset_file_level(
    root_dir: str | Path,
    start_date: str,
    end_date: str,
    max_days: Optional[int] = None,
    verbose: bool = True,
    num_workers: int = 8,
) -> pd.DataFrame:
    rows: List[Dict] = []

    day_dirs = list_day_dirs(root_dir, start_date, end_date)
    if max_days is not None:
        day_dirs = day_dirs[:max_days]

    if len(day_dirs) == 0:
        return pd.DataFrame(rows)

    day_iter = day_dirs
    if verbose:
        day_iter = tqdm(day_dirs, desc="Days", unit="day")

    for day_dir in day_iter:
        csv_files = list_csv_files(day_dir)
        day_ts = parse_date_yyyymmdd(day_dir.name)

        if len(csv_files) == 0:
            continue

        with ThreadPoolExecutor(max_workers=num_workers) as executor:
            futures = [
                executor.submit(summarize_single_csv, csv_path, day_ts, day_dir.name)
                for csv_path in csv_files
            ]

            future_iter = as_completed(futures)
            if verbose:
                future_iter = tqdm(
                    future_iter,
                    total=len(futures),
                    desc=f"Files {day_dir.name}",
                    unit="file",
                    leave=False,
                )

            for future in future_iter:
                rows.append(future.result())

    return pd.DataFrame(rows)




def explode_file_summary_to_location_day(file_summary_df: pd.DataFrame) -> pd.DataFrame:
    """
    Expand file-level summary to location-day summary.
    If one CSV contains multiple location_ids, they are split into multiple rows.
    """
    rows: List[Dict] = []

    if file_summary_df.empty:
        return pd.DataFrame(rows)

    ok_df = file_summary_df[file_summary_df["read_ok"] == True].copy()

    for _, r in ok_df.iterrows():
        location_ids = []
        if pd.notna(r.get("location_ids")) and str(r.get("location_ids")) != "":
            location_ids = str(r.get("location_ids")).split("|")

        parameters = []
        if pd.notna(r.get("parameters")) and str(r.get("parameters")) != "":
            parameters = str(r.get("parameters")).split("|")

        units = []
        if pd.notna(r.get("units")) and str(r.get("units")) != "":
            units = str(r.get("units")).split("|")

        for loc in location_ids:
            if not loc:
                continue
            rows.append(
                {
                    "day": r["day"],
                    "day_dir": r["day_dir"],
                    "file_name": r["file_name"],
                    "location_id": int(loc),
                    "parameters": "|".join(parameters),
                    "units": "|".join(units),
                    "lat": r.get("lat"),
                    "lon": r.get("lon"),
                    "location_name": r.get("location_name"),
                    "n_rows": r.get("n_rows"),
                }
            )

    return pd.DataFrame(rows)



def summarize_global_overview(file_summary_df: pd.DataFrame) -> Dict:
    """Compute global overview statistics from file_summary_df."""
    if file_summary_df.empty:
        return {
            "n_days": 0,
            "n_files": 0,
            "n_unique_locations": 0,
            "parameter_file_counts": {},
            "date_min": None,
            "date_max": None,
            "n_failed_files": 0,
        }

    ok_df = file_summary_df[file_summary_df["read_ok"] == True].copy()
    failed_df = file_summary_df[file_summary_df["read_ok"] == False].copy()

    unique_location_ids = set()
    parameter_counter: Dict[str, int] = {}

    for _, r in ok_df.iterrows():
        locs = str(r.get("location_ids", "")).split("|") if pd.notna(r.get("location_ids")) else []
        params = str(r.get("parameters", "")).split("|") if pd.notna(r.get("parameters")) else []

        for loc in locs:
            if loc:
                unique_location_ids.add(int(loc))
        for p in params:
            if p:
                parameter_counter[p] = parameter_counter.get(p, 0) + 1

    return {
        "n_days": int(ok_df["day"].nunique()) if "day" in ok_df.columns else 0,
        "n_files": int(len(ok_df)),
        "n_unique_locations": int(len(unique_location_ids)),
        "parameter_file_counts": dict(sorted(parameter_counter.items(), key=lambda x: (-x[1], x[0]))),
        "date_min": ok_df["day"].min() if len(ok_df) else None,
        "date_max": ok_df["day"].max() if len(ok_df) else None,
        "n_failed_files": int(len(failed_df)),
    }



def compute_daily_active_locations(location_day_df: pd.DataFrame) -> pd.DataFrame:
    """Count active locations per day."""
    if location_day_df.empty:
        return pd.DataFrame(columns=["day", "n_active_locations"])
    return (
        location_day_df.groupby("day")["location_id"]
        .nunique()
        .reset_index(name="n_active_locations")
        .sort_values("day")
        .reset_index(drop=True)
    )



def compute_location_coverage(
    location_day_df: pd.DataFrame,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
) -> pd.DataFrame:
    """
    Coverage per location over a date range.
    coverage_ratio = observed_days / total_days_in_range
    """
    if location_day_df.empty:
        return pd.DataFrame(
            columns=[
                "location_id", "n_observed_days", "first_day", "last_day",
                "lat", "lon", "coverage_ratio", "coverage_percent",
                "start_date", "end_date", "total_days_in_range"
            ]
        )

    df = location_day_df.copy()
    start = parse_date_yyyymmdd(start_date) if start_date is not None else pd.to_datetime(df["day"].min())
    end = parse_date_yyyymmdd(end_date) if end_date is not None else pd.to_datetime(df["day"].max())

    if start > end:
        raise ValueError("start_date must be <= end_date")

    total_days = (end - start).days + 1

    grp = df.groupby("location_id").agg(
        n_observed_days=("day", "nunique"),
        first_day=("day", "min"),
        last_day=("day", "max"),
        lat=("lat", "first"),
        lon=("lon", "first"),
        location_name=("location_name", "first"),
    ).reset_index()

    grp["coverage_ratio"] = grp["n_observed_days"] / total_days
    grp["coverage_percent"] = grp["coverage_ratio"] * 100.0
    grp["start_date"] = start
    grp["end_date"] = end
    grp["total_days_in_range"] = total_days

    return grp.sort_values(["coverage_ratio", "n_observed_days"], ascending=[False, False]).reset_index(drop=True)



def compute_parameter_presence(location_day_df: pd.DataFrame) -> pd.DataFrame:
    """Count how often each parameter appears across location-days."""
    rows: List[Dict] = []

    if location_day_df.empty:
        return pd.DataFrame(columns=["parameter", "n_location_days", "n_locations", "n_days"])

    for _, r in location_day_df.iterrows():
        params = str(r.get("parameters", "")).split("|") if pd.notna(r.get("parameters")) else []
        for p in params:
            if p:
                rows.append({"day": r["day"], "location_id": r["location_id"], "parameter": p})

    param_df = pd.DataFrame(rows)
    if param_df.empty:
        return pd.DataFrame(columns=["parameter", "n_location_days", "n_locations", "n_days"])

    return (
        param_df.groupby("parameter").agg(
            n_location_days=("location_id", "size"),
            n_locations=("location_id", "nunique"),
            n_days=("day", "nunique"),
        )
        .reset_index()
        .sort_values("n_location_days", ascending=False)
        .reset_index(drop=True)
    )



def compute_location_continuity(location_day_df: pd.DataFrame) -> pd.DataFrame:
    """
    For each location, compute:
    - longest consecutive observed days
    - number of observed segments
    """
    rows: List[Dict] = []

    if location_day_df.empty:
        return pd.DataFrame(
            columns=["location_id", "n_observed_days", "longest_consecutive_days", "n_segments", "first_day", "last_day"]
        )

    for location_id, sub in location_day_df.groupby("location_id"):
        days = sorted(pd.to_datetime(sub["day"].dropna().unique()))
        if not days:
            continue

        longest_streak = 1
        current_streak = 1
        n_segments = 1

        for i in range(1, len(days)):
            gap = (days[i] - days[i - 1]).days
            if gap == 1:
                current_streak += 1
            else:
                n_segments += 1
                current_streak = 1
            longest_streak = max(longest_streak, current_streak)

        rows.append(
            {
                "location_id": int(location_id),
                "n_observed_days": int(len(days)),
                "longest_consecutive_days": int(longest_streak),
                "n_segments": int(n_segments),
                "first_day": days[0],
                "last_day": days[-1],
            }
        )

    return pd.DataFrame(rows).sort_values(
        ["longest_consecutive_days", "n_observed_days"], ascending=[False, False]
    ).reset_index(drop=True)



def build_benchmark_candidate_table(
    location_day_df: pd.DataFrame,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    min_coverage_ratio: float = 0.8,
    min_longest_streak: int = 180,
) -> pd.DataFrame:
    """
    Merge coverage and continuity stats and mark candidate locations for benchmark construction.
    """
    coverage_df = compute_location_coverage(location_day_df, start_date=start_date, end_date=end_date)
    continuity_df = compute_location_continuity(location_day_df)

    if coverage_df.empty:
        return coverage_df

    merged = coverage_df.merge(continuity_df, on="location_id", how="left", suffixes=("", "_cont"))
    merged["is_candidate"] = (
        (merged["coverage_ratio"] >= float(min_coverage_ratio))
        & (merged["longest_consecutive_days"] >= int(min_longest_streak))
    )

    return merged.sort_values(
        ["is_candidate", "coverage_ratio", "longest_consecutive_days"], ascending=[False, False, False]
    ).reset_index(drop=True)



def run_full_stats(
    root_dir: str | Path,
    start_date: str,
    end_date: str,
    max_days: Optional[int] = None,
    min_coverage_ratio: float = 0.8,
    min_longest_streak: int = 180,
    verbose: bool = True,
    num_workers: int = 8,
) -> Dict[str, object]:

    """Run the full statistics pipeline."""
    file_summary_df = scan_dataset_file_level(
        root_dir=root_dir,
        start_date=start_date,
        end_date=end_date,
        max_days=max_days,
        verbose=verbose,
        num_workers=num_workers,
    )
    location_day_df = explode_file_summary_to_location_day(file_summary_df)

    results: Dict[str, object] = {
        "overview": summarize_global_overview(file_summary_df),
        "file_summary": file_summary_df,
        "location_day": location_day_df,
        "daily_active": compute_daily_active_locations(location_day_df),
        "location_coverage": compute_location_coverage(location_day_df, start_date=start_date, end_date=end_date),
        "parameter_presence": compute_parameter_presence(location_day_df),
        "location_continuity": compute_location_continuity(location_day_df),
        "benchmark_candidates": build_benchmark_candidate_table(
            location_day_df,
            start_date=start_date,
            end_date=end_date,
            min_coverage_ratio=min_coverage_ratio,
            min_longest_streak=min_longest_streak,
        ),
    }
    return results



def save_results(results: Dict[str, object], output_dir: str | Path) -> None:
    """Save result tables to CSV files."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    overview = results.get("overview", {})
    overview_df = pd.DataFrame([overview])
    overview_df.to_csv(output_dir / "overview.csv", index=False)

    for key, value in results.items():
        if key == "overview":
            continue
        if isinstance(value, pd.DataFrame):
            value.to_csv(output_dir / f"{key}.csv", index=False)



def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Compute statistics for OpenAQ daily folder dataset.")
    parser.add_argument("--root_dir", type=str, required=True, help="Root directory, e.g. /workspace/xuxing/data/openaq/openaq_daily_2017_2025")
    parser.add_argument("--start_date", type=str, required=True, help="Start date in YYYYMMDD")
    parser.add_argument("--end_date", type=str, required=True, help="End date in YYYYMMDD")
    parser.add_argument("--output_dir", type=str, default="./openaq_stats_output", help="Directory to save CSV outputs")
    parser.add_argument("--max_days", type=int, default=None, help="Only scan the first N days after filtering by date")
    parser.add_argument("--min_coverage_ratio", type=float, default=0.8, help="Minimum coverage ratio for benchmark candidate flag")
    parser.add_argument("--min_longest_streak", type=int, default=180, help="Minimum longest consecutive observed days for benchmark candidate flag")
    parser.add_argument("--quiet", action="store_true", help="Disable progress printing")
    parser.add_argument("--num_workers", type=int, default=8, help="Number of threads for reading CSV files")

    return parser



def main() -> None:
    parser = build_argparser()
    args = parser.parse_args()

    results = run_full_stats(
        root_dir=args.root_dir,
        start_date=args.start_date,
        end_date=args.end_date,
        max_days=args.max_days,
        min_coverage_ratio=args.min_coverage_ratio,
        min_longest_streak=args.min_longest_streak,
        verbose=not args.quiet,
        num_workers=args.num_workers,
    )
    save_results(results, args.output_dir)

    print("\n[done] overview:")
    for k, v in results["overview"].items():
        print(f"  {k}: {v}")
    print(f"\n[done] tables saved to: {Path(args.output_dir).resolve()}")


if __name__ == "__main__":
    main()
