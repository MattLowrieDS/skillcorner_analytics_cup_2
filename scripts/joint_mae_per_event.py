#!/usr/bin/env python3
"""Compute p90_mae_cm summary statistics for body pose joints by dynamic event type.

Streams the 25 fps raw SkillCorner body pose ``.jsonl`` files for the pose-enabled
matches (``1925299`` and ``1996435``) and aligns them with the 10 fps dynamic events
CSVs in ``opendata/data/matches/<match_id>/<match_id>_dynamic_events.csv``.

For each ``event_type`` (both combined across matches and per match), reports exact
``sum``, ``mean``, ``median``, and ``max`` of ``p90_mae_cm`` across all valid finite
joint observations belonging to the event's actor (``player_id``) during the event's
``[frame_start, frame_end]`` window.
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
DEFAULT_RAW_DIR = _REPO_ROOT / "raw"
DEFAULT_MATCHES_DIR = _REPO_ROOT / "opendata" / "data" / "matches"

# Pose jsonl is 25 fps; SkillCorner opendata dynamic events are 10 fps.
# Matches feature_eng.py's timeline conversion (pose_frame = 2.5 * tracking_frame).
POSE_PER_TRACKING = 2.5

CSV_FIELDNAMES = (
    "match_id",
    "event_type",
    "num_events",
    "n_player_frames",
    "n_joint_obs",
    "sum_p90_mae_cm",
    "mean_p90_mae_cm",
    "median_p90_mae_cm",
    "max_p90_mae_cm",
    "mean_per_frame_p90_mae_cm",
)


def tracking_window_to_pose_range(frame_start: int, frame_end: int) -> range:
    """Convert an inclusive 10 fps tracking frame window to 25 fps pose frame indices."""
    num_frames = frame_end - frame_start + 1
    pose_start = int(round(frame_start * POSE_PER_TRACKING))
    pose_num_frames = int(round(num_frames * POSE_PER_TRACKING))
    return range(pose_start, pose_start + pose_num_frames)


def build_frame_event_index(
    events_path: Path,
) -> Tuple[Dict[int, Dict[int, Set[str]]], Dict[str, int]]:
    """Map each 25 fps pose frame to ``{player_id: set_of_active_event_types}``
    and count total events per ``event_type``.

    Using a set per ``(pose_frame, player_id)``:
    - Deduplicates rare overlaps where two events of the *same* ``event_type``
      cover the same player on the same pose frame.
    - Preserves attribution to *each* distinct ``event_type`` when a player
      simultaneously participates in multiple event types (e.g., ``off_ball_run``
      and ``passing_option``).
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
        for pose_frame in tracking_window_to_pose_range(int(frame_start), int(frame_end)):
            frame_map[pose_frame][pid].add(et)

    return frame_map, event_counts


def collect_match_mae(
    jsonl_path: Path,
    frame_map: Mapping[int, Mapping[int, Set[str]]],
) -> Tuple[Dict[str, array], Dict[str, int]]:
    """Stream a pose ``.jsonl`` file and collect ``p90_mae_cm`` per ``event_type``.

    Skips ``json.loads`` on frames that have no active dynamic events, keeping
    memory usage low and runtime fast on multi-gigabyte ``.jsonl`` files.
    """
    mae_by_event: Dict[str, array] = defaultdict(lambda: array("d"))
    player_frame_counts: Dict[str, int] = defaultdict(int)

    if not frame_map:
        return mae_by_event, player_frame_counts

    with jsonl_path.open("rb") as fh:
        for line_idx, raw_line in enumerate(fh):
            player_events = frame_map.get(line_idx)
            if player_events is None:
                continue

            record = json.loads(raw_line)
            frame_num = record.get("frame")
            if frame_num != line_idx:
                raise ValueError(
                    f"Frame index mismatch in {jsonl_path}: line {line_idx} has frame={frame_num!r}"
                )

            player_data = record.get("player_data")
            if not player_data:
                continue

            for player in player_data:
                pid = player.get("player_id")
                event_types = player_events.get(pid)
                if not event_types:
                    continue
                if not player.get("is_detected"):
                    continue
                joints = player.get("joints")
                if not joints:
                    continue

                joint_maes: List[float] = []
                for joint in joints.values():
                    if not isinstance(joint, dict):
                        continue
                    mae = joint.get("p90_mae_cm")
                    if mae is None:
                        continue
                    mae_f = float(mae)
                    if math.isfinite(mae_f):
                        joint_maes.append(mae_f)

                if not joint_maes:
                    continue

                for et in event_types:
                    mae_by_event[et].extend(joint_maes)
                    player_frame_counts[et] += 1

    return mae_by_event, player_frame_counts


def summarize_mae_arrays(
    arrays: Sequence[array],
    player_frames: int,
    num_events: int,
    match_id: str,
    event_type: str,
) -> Dict[str, Any]:
    """Compute exact sum, mean, median, and max from one or more ``array('d')`` buffers."""
    non_empty = [np.frombuffer(buf, dtype=np.float64) for buf in arrays if len(buf) > 0]
    if not non_empty:
        return {
            "match_id": match_id,
            "event_type": event_type,
            "num_events": int(num_events),
            "n_player_frames": int(player_frames),
            "n_joint_obs": 0,
            "sum_p90_mae_cm": float("nan"),
            "mean_p90_mae_cm": float("nan"),
            "mean_per_frame_p90_mae_cm": float("nan"),
            "median_p90_mae_cm": float("nan"),
            "max_p90_mae_cm": float("nan"),
        }

    values = non_empty[0] if len(non_empty) == 1 else np.concatenate(non_empty)
    total_sum = float(np.sum(values))
    mean_per_frame = float(total_sum / player_frames) if player_frames > 0 else float("nan")
    return {
        "match_id": match_id,
        "event_type": event_type,
        "num_events": int(num_events),
        "n_player_frames": int(player_frames),
        "n_joint_obs": int(values.size),
        "sum_p90_mae_cm": total_sum,
        "mean_p90_mae_cm": float(np.mean(values)),
        "mean_per_frame_p90_mae_cm": mean_per_frame,
        "median_p90_mae_cm": float(np.median(values)),
        "max_p90_mae_cm": float(np.max(values)),
    }


def compute_mae_by_event(
    match_ids: Sequence[str],
    raw_dir: Path,
    matches_dir: Path,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Run the full extraction and aggregation pipeline across ``match_ids``.

    Returns ``(combined_rows, per_match_rows)``.
    """
    combined_buffers: Dict[str, List[array]] = defaultdict(list)
    combined_pf_counts: Dict[str, int] = defaultdict(int)
    combined_event_counts: Dict[str, int] = defaultdict(int)
    per_match_rows: List[Dict[str, Any]] = []

    for match_id in match_ids:
        jsonl_path = raw_dir / f"{match_id}.jsonl"
        events_path = matches_dir / match_id / f"{match_id}_dynamic_events.csv"
        if not jsonl_path.exists():
            raise FileNotFoundError(f"Pose file not found: {jsonl_path}")
        if not events_path.exists():
            raise FileNotFoundError(f"Dynamic events CSV not found: {events_path}")

        frame_map, event_counts = build_frame_event_index(events_path)
        mae_by_event, pf_counts = collect_match_mae(jsonl_path, frame_map)

        for event_type in sorted(mae_by_event):
            buf = mae_by_event[event_type]
            pf_count = pf_counts[event_type]
            ev_count = event_counts.get(event_type, 0)
            per_match_rows.append(
                summarize_mae_arrays(
                    [buf],
                    pf_count,
                    num_events=ev_count,
                    match_id=match_id,
                    event_type=event_type,
                )
            )
            combined_buffers[event_type].append(buf)
            combined_pf_counts[event_type] += pf_count
            combined_event_counts[event_type] += ev_count

    combined_rows = [
        summarize_mae_arrays(
            combined_buffers[event_type],
            combined_pf_counts[event_type],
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

    Prefixes the lowest finite value(s) in each numeric column with ``"* "``.
    """
    row_list = list(rows)
    headers = [
        "event_type",
        "num_events",
        "player_frames",
        "joint_obs",
        "sum_cm",
        "mean_cm",
        "median_cm",
        "max_cm",
        "avg_per_frame_cm",
    ]
    if include_match_id:
        headers = ["match_id", *headers]

    numeric_specs: Tuple[Tuple[str, Optional[int]], ...] = (
        ("num_events", None),
        ("n_player_frames", None),
        ("n_joint_obs", None),
        ("sum_p90_mae_cm", 2),
        ("mean_p90_mae_cm", 4),
        ("median_p90_mae_cm", 4),
        ("max_p90_mae_cm", 2),
        ("mean_per_frame_p90_mae_cm", 2),
    )

    min_by_key: Dict[str, float] = {}
    for key, _decimals in numeric_specs:
        finite_vals = [
            float(r[key])
            for r in row_list
            if r.get(key) is not None and math.isfinite(float(r[key]))
        ]
        if finite_vals:
            min_by_key[key] = min(finite_vals)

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

            min_val = min_by_key.get(key)
            if (
                min_val is not None
                and math.isfinite(val_f)
                and math.isclose(val_f, min_val, rel_tol=1e-12, abs_tol=1e-12)
            ):
                formatted = f"* {formatted}"
            cells.append(formatted)

        if include_match_id:
            cells = [str(row["match_id"]), *cells]
        table_data.append(cells)

    colalign = (["left", "left"] if include_match_id else ["left"]) + ["right"] * 8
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
            "Calculate sum, mean, median, and max of body pose joint p90_mae_cm "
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
        "--raw-dir",
        type=Path,
        default=DEFAULT_RAW_DIR,
        help=f"Directory containing <match_id>.jsonl pose files (default: {DEFAULT_RAW_DIR}).",
    )
    parser.add_argument(
        "--matches-dir",
        type=Path,
        default=DEFAULT_MATCHES_DIR,
        help=f"Directory containing <match_id>/<match_id>_dynamic_events.csv (default: {DEFAULT_MATCHES_DIR}).",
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
    combined_rows, per_match_rows = compute_mae_by_event(
        match_ids=args.match_ids,
        raw_dir=args.raw_dir,
        matches_dir=args.matches_dir,
    )

    print(f"Combined p90_mae_cm by event_type (matches: {', '.join(args.match_ids)}):")
    print(format_table(combined_rows, include_match_id=False))
    print()
    print("Per-match p90_mae_cm by event_type:")
    print(format_table(per_match_rows, include_match_id=True))

    if args.output is not None:
        write_csv(args.output, combined_rows, per_match_rows)
        print(f"\nWrote CSV summary -> {args.output}")


if __name__ == "__main__":
    main()
