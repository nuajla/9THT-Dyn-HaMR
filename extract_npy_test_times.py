"""Extract recording/test durations from timestamp ``.npy`` files.

The timestamp arrays in ``Cas izvajanja testa novo`` contain uint64
nanosecond timestamps. Duration is calculated from the timestamp span rather
than from the number of samples and an assumed FPS, so dropped frames do not
bias the result.

By default the script writes ``outputs/test_times_from_npy.csv``. The exported
CSV contains only non-empty, readable timestamp arrays and two columns: the
source filename and the time span between its first and last timestamp.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_INPUT_DIR = PROJECT_DIR / "Cas izvajanja testa novo"
DEFAULT_OUTPUT_CSV = PROJECT_DIR / "outputs" / "test_times_from_npy.csv"

NANOSECONDS_TO_SECONDS = 1e-9
LARGE_GAP_FACTOR = 1.5

FILENAME_PATTERN = re.compile(
    r"^examtest-video-ts-"
    r"(?P<subject_id>\d+)-"
    r"(?P<measurement_index>\d+)-"
    r"(?P<stream_index>\d+)-"
    r"(?P<recording_id>\d+)\.npy$"
)


def parse_filename(path: Path) -> dict[str, object]:
    """Parse identifiers without assigning an unverified hand label."""
    match = FILENAME_PATTERN.fullmatch(path.name)
    if match is None:
        return {
            "subject_id": pd.NA,
            "measurement_index": pd.NA,
            "stream_index": pd.NA,
            "recording_id": pd.NA,
            "matching_feature_file": pd.NA,
            "filename_status": "unrecognised_filename",
        }

    identifiers = {key: int(value) for key, value in match.groupdict().items()}
    identifiers["matching_feature_file"] = (
        path.stem.replace("examtest-video-ts-", "examtest-video-", 1)
        + "_000300_world_results"
    )
    identifiers["filename_status"] = "ok"
    return identifiers


def empty_result(path: Path, status: str, message: str = "") -> dict[str, object]:
    """Return a complete diagnostic row for a file that cannot be analysed."""
    return {
        "n_timestamps": 0,
        "start_timestamp_ns": pd.NA,
        "end_timestamp_ns": pd.NA,
        "npy_time_span_s": np.nan,
        "estimated_fps": np.nan,
        "median_frame_interval_ms": np.nan,
        "largest_gap_ms": np.nan,
        "estimated_missing_frames": pd.NA,
        "non_monotonic_steps": pd.NA,
        "status": status,
        "message": message,
    }


def analyse_timestamp_file(path: Path) -> dict[str, object]:
    """Read one NPY timestamp array and calculate duration and QC metrics."""
    result: dict[str, object] = {
        "source_file": path.name,
        "source_path": str(path.resolve()),
        "file_size_bytes": path.stat().st_size,
        **parse_filename(path),
    }

    if path.stat().st_size == 0:
        return {**result, **empty_result(path, "empty_file")}

    try:
        timestamps = np.load(path, allow_pickle=False)
    except Exception as exc:  # keep corrupt files visible in the audit CSV
        return {**result, **empty_result(path, "read_error", str(exc))}

    if not np.issubdtype(timestamps.dtype, np.number):
        return {
            **result,
            **empty_result(path, "non_numeric_array", f"dtype={timestamps.dtype}"),
        }

    timestamps = np.asarray(timestamps).reshape(-1)
    if timestamps.size < 2:
        return {
            **result,
            **empty_result(path, "insufficient_timestamps", f"n={timestamps.size}"),
        }

    # Differences are calculated after conversion to float64. The timestamp
    # magnitudes in this dataset are far below the exact-integer limit of
    # float64, so nanosecond differences remain reliable.
    timestamps_float = timestamps.astype(np.float64)
    intervals_ns = np.diff(timestamps_float)
    non_monotonic_steps = int(np.count_nonzero(intervals_ns <= 0))
    positive_intervals = intervals_ns[intervals_ns > 0]

    if positive_intervals.size == 0:
        return {
            **result,
            **empty_result(path, "no_positive_time_intervals"),
            "n_timestamps": int(timestamps.size),
            "non_monotonic_steps": non_monotonic_steps,
        }

    median_interval_ns = float(np.median(positive_intervals))
    largest_gap_ns = float(np.max(positive_intervals))
    duration_s = float(
        (timestamps_float[-1] - timestamps_float[0]) * NANOSECONDS_TO_SECONDS
    )
    estimated_fps = float(1.0 / (median_interval_ns * NANOSECONDS_TO_SECONDS))

    frame_multiples = np.maximum(
        1,
        np.rint(positive_intervals / median_interval_ns).astype(np.int64),
    )
    estimated_missing_frames = int(np.sum(frame_multiples - 1))

    if non_monotonic_steps:
        status = "non_monotonic_timestamps"
    elif largest_gap_ns > LARGE_GAP_FACTOR * median_interval_ns:
        status = "ok_with_frame_gaps"
    else:
        status = "ok"

    return {
        **result,
        "n_timestamps": int(timestamps.size),
        "start_timestamp_ns": int(timestamps[0]),
        "end_timestamp_ns": int(timestamps[-1]),
        "npy_time_span_s": duration_s,
        "estimated_fps": estimated_fps,
        "median_frame_interval_ms": median_interval_ns / 1e6,
        "largest_gap_ms": largest_gap_ns / 1e6,
        "estimated_missing_frames": estimated_missing_frames,
        "non_monotonic_steps": non_monotonic_steps,
        "status": status,
        "message": "",
    }


def extract_times(input_dir: Path, output_csv: Path) -> pd.DataFrame:
    """Save filename and timestamp span for every valid, non-empty NPY file."""
    if not input_dir.is_dir():
        raise FileNotFoundError(f"Input directory does not exist: {input_dir}")

    npy_files = sorted(input_dir.glob("*.npy"))
    if not npy_files:
        raise FileNotFoundError(f"No .npy files found in: {input_dir}")

    rows = [analyse_timestamp_file(path) for path in npy_files]
    audit_dataframe = pd.DataFrame(rows)

    sort_columns = [
        "subject_id",
        "measurement_index",
        "stream_index",
        "recording_id",
        "source_file",
    ]
    audit_dataframe = audit_dataframe.sort_values(sort_columns, na_position="last")

    valid = audit_dataframe["status"].isin(["ok", "ok_with_frame_gaps"])
    dataframe = audit_dataframe.loc[
        valid,
        ["source_file", "npy_time_span_s"],
    ].reset_index(drop=True)
    dataframe["npy_time_span_s"] = dataframe["npy_time_span_s"].round(6)

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    dataframe.to_csv(output_csv, index=False, encoding="utf-8-sig")
    return dataframe


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Extract durations and timestamp quality metrics from NPY files."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=DEFAULT_INPUT_DIR,
        help=f"Directory containing NPY files (default: {DEFAULT_INPUT_DIR})",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=DEFAULT_OUTPUT_CSV,
        help=f"Destination CSV (default: {DEFAULT_OUTPUT_CSV})",
    )
    return parser


def main() -> None:
    args = build_argument_parser().parse_args()
    dataframe = extract_times(args.input_dir, args.output_csv)

    print(f"Exported non-empty timestamp files: {len(dataframe)}")
    print(f"CSV saved to: {args.output_csv.resolve()}")


if __name__ == "__main__":
    main()
