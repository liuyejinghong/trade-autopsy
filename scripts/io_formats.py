"""Zero-dependency tabular I/O (CSV, JSON, JSONL, optional lazy Parquet) and UTC timestamp parsing."""

from __future__ import annotations

import csv
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class LoaderError(ValueError):
    """Raised when an input dataset is missing, malformed, or violates schema/causality."""


def resolve_data_path(raw_path: str, base_dir: Path) -> Path:
    path = Path(raw_path)
    if not path.is_absolute():
        path = (base_dir / path).resolve()
    if not path.is_file():
        raise LoaderError(f"Data file not found: {path}")
    return path


def _load_parquet_rows(path: Path, columns: list[str] | None = None) -> list[dict[str, Any]]:
    try:
        import pyarrow.parquet as pq  # type: ignore[import-not-found]
    except ImportError as exc:
        raise LoaderError(
            f"Parquet file {path.name!r} requested, but optional dependency "
            "'pyarrow' is not installed. Convert to CSV/JSON/JSONL or install pyarrow."
        ) from exc
    table = pq.read_table(path, columns=columns)
    return list(table.to_pylist())


def read_records(path: Path, columns: list[str] | None = None) -> list[dict[str, Any]]:
    """Read a tabular dataset from .csv, .json, .jsonl/.ndjson, or .parquet."""
    suffix = path.suffix.lower()
    if suffix == ".csv":
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            if not reader.fieldnames:
                raise LoaderError(f"CSV file has no header row: {path}")
            if columns is None:
                return [dict(row) for row in reader]
            keep = set(columns)
            return [{k: v for k, v in row.items() if k in keep} for row in reader]
    if suffix == ".json":
        raw = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(raw, list):
            if not all(isinstance(item, dict) for item in raw):
                raise LoaderError(f"JSON list in {path} must contain objects")
            return raw
        if isinstance(raw, dict):
            for key in ("rows", "records", "data"):
                if isinstance(raw.get(key), list):
                    return raw[key]
            if raw and all(isinstance(v, list) for v in raw.values()):
                lengths = {len(v) for v in raw.values()}
                if len(lengths) != 1:
                    raise LoaderError(f"Column-oriented JSON in {path} has mismatched lengths")
                n = next(iter(lengths))
                keys = list(raw.keys())
                return [{k: raw[k][i] for k in keys} for i in range(n)]
        raise LoaderError(f"Unsupported JSON table structure in {path}")
    if suffix in (".jsonl", ".ndjson"):
        rows: list[dict[str, Any]] = []
        with path.open("r", encoding="utf-8") as handle:
            for lineno, line in enumerate(handle, start=1):
                text = line.strip()
                if not text:
                    continue
                obj = json.loads(text)
                if not isinstance(obj, dict):
                    raise LoaderError(f"JSONL line {lineno} in {path} is not an object")
                rows.append(obj)
        return rows
    if suffix == ".parquet":
        return _load_parquet_rows(path, columns=columns)
    raise LoaderError(
        f"Unsupported data format {suffix!r} for {path}; expected .csv, .json, .jsonl, or .parquet"
    )


def to_float(value: Any, field: str, row_idx: int) -> float:
    if value is None or value == "":
        raise LoaderError(f"Missing numeric value for {field!r} at row {row_idx}")
    if isinstance(value, bool):
        raise LoaderError(f"Boolean not allowed for float field {field!r} at row {row_idx}")
    try:
        num = float(value)
    except (TypeError, ValueError) as exc:
        raise LoaderError(f"Invalid float {value!r} for {field!r} at row {row_idx}") from exc
    if not math.isfinite(num):
        raise LoaderError(f"Non-finite float {value!r} for {field!r} at row {row_idx}")
    return num


def to_optional_float(value: Any, field: str, row_idx: int) -> float | None:
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        raise LoaderError(f"Boolean not allowed for float field {field!r} at row {row_idx}")
    if isinstance(value, str) and value.strip().lower() in ("", "nan", "none", "null", "na"):
        return None
    try:
        num = float(value)
    except (TypeError, ValueError) as exc:
        raise LoaderError(f"Invalid float {value!r} for {field!r} at row {row_idx}") from exc
    if math.isnan(num):
        return None
    if not math.isfinite(num):
        raise LoaderError(f"Non-finite float {value!r} for {field!r} at row {row_idx}")
    return num


def to_bool(value: Any, default: bool = False) -> bool:
    if value is None or value == "":
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    text = str(value).strip().lower()
    if text in ("1", "true", "yes", "y"):
        return True
    if text in ("0", "false", "no", "n"):
        return False
    raise LoaderError(f"Invalid boolean value: {value!r}")


def parse_side(value: Any, row_idx: int) -> int:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if value > 0:
            return 1
        if value < 0:
            return -1
    text = str(value or "").strip().lower()
    if text in ("long", "buy", "b", "1", "+1", "up"):
        return 1
    if text in ("short", "sell", "s", "-1", "down"):
        return -1
    raise LoaderError(f"Invalid trade side {value!r} at row {row_idx}; expected long/short/buy/sell/+1/-1")


def parse_timestamp_sec(value: Any, field: str, row_idx: int) -> float:
    """Parse ISO-8601 UTC string, datetime object, or Unix s/ms/us/ns epoch into UTC epoch seconds."""
    if value is None or value == "":
        raise LoaderError(f"Missing timestamp for {field!r} at row {row_idx}")
    if isinstance(value, datetime):
        dt = value if value.tzinfo is not None else value.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc).timestamp()
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        num = float(value)
        if not math.isfinite(num):
            raise LoaderError(f"Non-finite timestamp {value!r} for {field!r} at row {row_idx}")
        abs_n = abs(num)
        if abs_n >= 1e17:
            return num / 1e9  # ns
        if abs_n >= 1e14:
            return num / 1e6  # us
        if abs_n >= 1e11:
            return num / 1e3  # ms
        return num  # s
    text = str(value).strip()
    # Try numeric string first
    try:
        return parse_timestamp_sec(float(text), field, row_idx)
    except ValueError:
        pass
    # Normalize trailing Z or space separator
    norm = text.replace(" ", "T")
    if norm.endswith("Z") or norm.endswith("z"):
        norm = norm[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(norm)
    except ValueError as exc:
        raise LoaderError(f"Invalid timestamp {value!r} for {field!r} at row {row_idx}") from exc
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).timestamp()


def format_utc_iso(ts_sec: float) -> str:
    return datetime.fromtimestamp(ts_sec, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
