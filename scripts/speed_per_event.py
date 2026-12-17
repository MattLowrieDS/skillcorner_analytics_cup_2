#!/usr/bin/env python3
"""Compute mean and median player speed by dynamic event type.

Streams the 10 fps ``<match_id>_tracking_extrapolated.jsonl`` files for matches
``1925299`` and ``1996435`` and aligns them on the shared 10 fps timeline with
``<match_id>_dynamic_events.csv``.

For each ``event_type`` (both combined across matches and per match), reports
exact ``mean`` and ``median`` instantaneous speed (in m/s and km/h) derived from
each active player's ``(x, y)`` coordinate displacement across frames in
``[frame_start, frame_end]``.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from array import array
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np
import polars as pl
from tabulate import tabulate

_REPO_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_MATCH_IDS: Tuple[str, ...] = ("1925299", "1996435")
DEFAULT_MATCHES_DIR = _REPO_ROOT / "opendata" / "data" / "matches"

# Tracking jsonl is 10 fps -> 0.1 s per frame.
DT_SECONDS = 0.1
DEFAULT_MAX_GAP_FRAMES = 20
DEFAULT_MAX_SPEED_MPS = 12.0  # anti-teleportation threshold (43.2 km/h)
MPS_TO_KMH = 3.6

CSV_FIELDNAMES = (
    "match_id",
    "event_type",
    "num_events",
    "n_player_frames",
    "mean_speed_mps",
    "median_speed_mps",
    "mean_speed_kmh",
    "median_speed_kmh",
)


def build_frame_event_index(
    events_path: Path,
) -> Tuple[Dict[int, Dict[int, Set[str]]], Dict[str, int]]:
    """Map each 10 fps tracking frame to ``{player_id: set_of_active_event_types}``
    and count total events per ``event_type``.
    """
    events = pl.read_csv(
        events_path,
        columns=["event_type", "frame_start", "frame_end", "player_id"],
    )
    frame_map: Dict[int, Dict[int, Set[str]]] = defaultdict(lambda: defaultdict(set))
    event_counts: Dict[str, int] = defaultdict(int)

    for event_type, frame_start, frame_end, player_id in events.iter_rows():
        if event_type is None or player_id is None or frame_start is None or frame_end is None:
            continue
        et = str(event_type).strip()
        if not et:
            continue
        event_counts[et] += 1
        pid = int(player_id)
        for frame_idx in range(int(frame_start), int(frame_end) + 1):
            frame_map[frame_idx][pid].add(et)

    return frame_map, event_counts


def collect_match_speeds(
    tracking_path: Path,
    frame_map: Mapping[int, Mapping[int, Set[str]]],
    max_gap_frames: int = DEFAULT_MAX_GAP_FRAMES,
    max_speed_mps: float = DEFAULT_MAX_SPEED_MPS,
) -> Dict[str, array]:
    """Stream a 10 fps tracking ``.jsonl`` file and collect player speeds (m/s) per ``event_type``."""
    speeds_by_event: Dict[str, array] = defaultdict(lambda: array("d"))
    if not frame_map:
        return speeds_by_event

    # player_id -> (prev_frame, prev_period, prev_x, prev_y)
    prev_state: Dict[int, Tuple[int, int, float, float]] = {}

    with tracking_path.open("r", encoding="utf-8") as fh:
        for raw_line in fh:
            if not raw_line.strip():
                continue
            record = json.loads(raw_line)
            frame_raw = record.get("frame")
            period = record.get("period")
            if frame_raw is None or period not in (1, 2):
                prev_state.clear()
                continue

            frame_idx = int(frame_raw)
            player_events = frame_map.get(frame_idx)

            for player in record.get("player_data") or ():
                pid = player.get("player_id")
                x = player.get("x")
                y = player.get("y")
                if pid is None or x is None or y is None:
                    continue

                pid_int = int(pid)
                x_f = float(x)
                y_f = float(y)

                prev = prev_state.get(pid_int)
                prev_state[pid_int] = (frame_idx, int(period), x_f, y_f)

                if prev is None or player_events is None:
                    continue

                event_types = player_events.get(pid_int)
                if not event_types:
                    continue

                prev_frame, prev_period, prev_x, prev_y = prev
                d_frames = frame_idx - prev_frame
                if prev_period != period or d_frames <= 0 or d_frames > max_gap_frames:
                    continue

                speed_mps = math.hypot(x_f - prev_x, y_f - prev_y) / (d_frames * DT_SECONDS)
                if not math.isfinite(speed_mps) or speed_mps > max_speed_mps:
                    continue

                for et in event_types:
                    speeds_by_event[et].append(speed_mps)

    return speeds_by_event


def summarize_speed_arrays(
    arrays: Sequence[array],
    num_events: int,
    match_id: str,
    event_type: str,
) -> Dict[str, Any]:
    """Compute exact mean and median speed (m/s and km/h) from ``array('d')`` buffers."""
    non_empty = [np.frombuffer(buf, dtype=np.float64) for buf in arrays if len(buf) > 0]
    if not non_empty:
        return {
            "match_id": match_id,
            "event_type": event_type,
            "num_events": int(num_events),
            "n_player_frames": 0,
            "mean_speed_mps": float("nan"),
            "median_speed_mps": float("nan"),
            "mean_speed_kmh": float("nan"),
            "median_speed_kmh": float("nan"),
        }

    values = non_empty[0] if len(non_empty) == 1 else np.concatenate(non_empty)
    mean_mps = float(np.mean(values))
    median_mps = float(np.median(values))
    return {
        "match_id": match_id,
        "event_type": event_type,
        "num_events": int(num_events),
        "n_player_frames": int(values.size),
        "mean_speed_mps": mean_mps,
        "median_speed_mps": median_mps,
        "mean_speed_kmh": mean_mps * MPS_TO_KMH,
        "median_speed_kmh": median_mps * MPS_TO_KMH,
    }


def compute_speed_by_event(
    match_ids: Sequence[str],
    matches_dir: Path,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Run extraction and aggregation across ``match_ids``.

    Returns ``(combined_rows, per_match_rows)``.
    """
    combined_buffers: Dict[str, List[array]] = defaultdict(list)
    combined_event_counts: Dict[str, int] = defaultdict(int)
    per_match_rows: List[Dict[str, Any]] = []

    for match_id in match_ids:
        tracking_path = matches_dir / match_id / f"{match_id}_tracking_extrapolated.jsonl"
        events_path = matches_dir / match_id / f"{match_id}_dynamic_events.csv"
        if not tracking_path.exists():
            raise FileNotFoundError(f"Tracking file not found: {tracking_path}")
        if not events_path.exists():
            raise FileNotFoundError(f"Dynamic events CSV not found: {events_path}")

        frame_map, event_counts = build_frame_event_index(events_path)
        speeds_by_event = collect_match_speeds(tracking_path, frame_map)

        for event_type in sorted(speeds_by_event):
            buf = speeds_by_event[event_type]
            ev_count = event_counts.get(event_type, 0)
            per_match_rows.append(
                summarize_speed_arrays(
                    [buf],
                    num_events=ev_count,
                    match_id=match_id,
                    event_type=event_type,
                )
            )
            combined_buffers[event_type].append(buf)
            combined_event_counts[event_type] += ev_count

    combined_rows = [
        summarize_speed_arrays(
            combined_buffers[event_type],
            num_events=combined_event_counts[event_type],
            match_id="ALL",
            event_type=event_type,
        )
        for event_type in sorted(combined_buffers)
    ]

    return combined_rows, per_match_rows


def _fmt_float(val: float, decimals: int = 2) -> str:
    if not math.isfinite(val):
        return "NaN"
    return f"{val:,.{decimals}f}"


def format_table(rows: Iterable[Mapping[str, Any]], include_match_id: bool) -> str:
    """Format summary rows as a readable ASCII table.

    Prefixes the highest finite value(s) in each numeric column with ``"* "``.
    """
    row_list = list(rows)
    headers = [
        "event_type",
        "num_events",
        "player_frames",
        "mean_mps",
        "median_mps",
        "mean_kmh",
        "median_kmh",
    ]
    if include_match_id:
        headers = ["match_id", *headers]

    numeric_specs: Tuple[Tuple[str, Optional[int]], ...] = (
        ("num_events", None),
        ("n_player_frames", None),
        ("mean_speed_mps", 3),
        ("median_speed_mps", 3),
        ("mean_speed_kmh", 2),
        ("median_speed_kmh", 2),
    )

    max_by_key: Dict[str, float] = {}
    for key, _decimals in numeric_specs:
        finite_vals = [
            float(r[key])
            for r in row_list
            if r.get(key) is not None and math.isfinite(float(r[key]))
        ]
        if finite_vals:
            max_by_key[key] = max(finite_vals)

    table_data: List[List[str]] = []
    for row in row_list:
        cells = [str(row["event_type"])]
        for key, decimals in numeric_specs:
            raw_val = row.get(key)
            val_f = float(raw_val) if raw_val is not None else float("nan")
            if decimals is None:
                formatted = f"{int(raw_val):,}" if math.isfinite(val_f) else "NaN"
            else:
                formatted = _fmt_float(val_f, decimals=decimals)

            max_val = max_by_key.get(key)
            if (
                max_val is not None
                and math.isfinite(val_f)
                and math.isclose(val_f, max_val, rel_tol=1e-12, abs_tol=1e-12)
            ):
                formatted = f"* {formatted}"
            cells.append(formatted)

        if include_match_id:
            cells = [str(row["match_id"]), *cells]
        table_data.append(cells)

    colalign = (["left", "left"] if include_match_id else ["left"]) + ["right"] * 6
    return tabulate(
        table_data,
        headers=headers,
        tablefmt="simple",
        colalign=colalign,
        disable_numparse=True,
    )


def write_csv(
    output_path: Path,
    combined_rows: Sequence[Mapping[str, Any]],
    per_match_rows: Sequence[Mapping[str, Any]],
) -> None:
    """Write combined (``match_id='ALL'``) and per-match summary rows to CSV."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_FIELDNAMES)
        writer.writeheader()
        for row in combined_rows:
            writer.writerow({k: row[k] for k in CSV_FIELDNAMES})
        for row in per_match_rows:
            writer.writerow({k: row[k] for k in CSV_FIELDNAMES})


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Calculate mean and median active-player speed (m/s and km/h) "
            "segmented by dynamic event_type."
        )
    )
    parser.add_argument(
        "--match-ids",
        nargs="+",
        default=list(DEFAULT_MATCH_IDS),
        help=f"Match IDs to process (default: {' '.join(DEFAULT_MATCH_IDS)}).",
    )
    parser.add_argument(
        "--matches-dir",
        type=Path,
        default=DEFAULT_MATCHES_DIR,
        help=f"Directory containing <match_id>/<match_id>_tracking_extrapolated.jsonl (default: {DEFAULT_MATCHES_DIR}).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional path to write full-precision combined and per-match results as CSV.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    combined_rows, per_match_rows = compute_speed_by_event(
        match_ids=args.match_ids,
        matches_dir=args.matches_dir,
    )

    print(f"Combined speed by event_type (matches: {', '.join(args.match_ids)}):")
    print(format_table(combined_rows, include_match_id=False))
    print()
    print("Per-match speed by event_type:")
    print(format_table(per_match_rows, include_match_id=True))

    if args.output is not None:
        write_csv(args.output, combined_rows, per_match_rows)
        print(f"\nWrote CSV summary -> {args.output}")


if __name__ == "__main__":
    main()
