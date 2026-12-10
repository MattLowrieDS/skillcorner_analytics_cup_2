#!/usr/bin/env python3
"""Print a roster table for each of the SkillCorner Open Data matches.

For each match the script reads the ``*_match.json`` metadata (player names,
start/end times, periods) and the ``*_dynamic_events.csv`` file, then prints
players with their starting/ending minutes and the number of off-ball-run
events they were involved in, and the total distance they travelled in the
match. Only ``event_type_id == 1`` (off_ball_run) is counted, matching the
filter used by ``feature_eng.py``.

Total distance is the player's final cumulative distance from the cached
workload parquet built by ``tracking_workload.py`` (in metres). Only the two
needed columns are read and each player's maximum cumulative value is used,
since that series is monotonically non-decreasing; this avoids building the
six dense per-frame workload tables that this script never uses.

Goalkeepers (position ``GK``) are left out of the tables by default; pass
``--include_gk`` on the command line to keep them.
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import polars as pl
from tabulate import tabulate

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

MATCH_IDS = ("1925299", "1996435")
MATCHES_DIR = _REPO_ROOT / "opendata" / "data" / "matches"
WORKLOAD_CACHE_DIR = _REPO_ROOT / ".cache" / "workload"

FULL_TIME_MINUTES = 90
HALF_MINUTES = 45
OFF_BALL_RUN_EVENT_TYPE_ID = "1"

HEADERS = [
    "player_id",
    "player_name",
    "position",
    "team",
    "starting_minute",
    "ending_minute",
    "event_count",
    "total_dist_m",
    "status",
]

STATUS_ORDER = (
    "Starter (full)",
    "Starter (subbed off)",
    "Substitute",
    "Did not play",
)


def parse_clock(value: Optional[str]) -> Optional[int]:
    """Convert a ``HH:MM:SS`` clock string into a whole minute."""
    if not value:
        return None
    hours, minutes, _seconds = (int(part) for part in value.split(":"))
    return hours * 60 + minutes


def match_end_minute(match: Dict[str, Any]) -> int:
    """Final game-clock minute (regulation plus second-half stoppage time)."""
    last_period = match["match_periods"][-1]
    return int(FULL_TIME_MINUTES + (last_period["duration_minutes"] - HALF_MINUTES))


def count_off_ball_runs(path: Path) -> Counter:
    """Count off-ball-run events per player from a dynamic events CSV."""
    events = pl.read_csv(path, columns=["event_type_id", "player_id"])
    off_ball_runs = (
        events.filter(pl.col("event_type_id") == int(OFF_BALL_RUN_EVENT_TYPE_ID))
        .group_by("player_id")
        .len()
    )
    return Counter(
        {
            int(row["player_id"]): int(row["len"])
            for row in off_ball_runs.iter_rows(named=True)
        }
    )


def get_final_distances(match_id: str) -> Dict[int, float]:
    """Final cumulative distance (metres) per player from the workload cache.

    The cached cumulative-distance series is monotonically non-decreasing, so
    its final forward-filled value equals the maximum stored value. Reading
    just those two parquet columns keeps this O(rows-in-two-columns) instead of
    building all six dense per-frame workload tables. If no cache exists yet,
    fall back to the shared builder, which also writes the cache.
    """
    cache_path = WORKLOAD_CACHE_DIR / f"{match_id}_workload.parquet"
    if cache_path.exists():
        try:
            slim = pl.read_parquet(
                cache_path, columns=["player_id", "cum_total_distance_m"]
            )
        except (OSError, pl.exceptions.ColumnNotFoundError, pl.exceptions.ComputeError):
            pass  # Stale/corrupt cache: rebuild below.
        else:
            finals = slim.group_by("player_id").agg(
                pl.col("cum_total_distance_m").max()
            )
            return {
                int(row["player_id"]): float(row["cum_total_distance_m"])
                for row in finals.iter_rows(named=True)
            }

    from tracking_workload import get_or_build_cumulative_distance_table

    lookup = get_or_build_cumulative_distance_table(match_id, str(_REPO_ROOT))
    return {pid: float(arr[-1]) for pid, arr in lookup.items() if len(arr) > 0}


def get_total_distance_m(
    distance_lookup: Dict[int, float], player_id: int
) -> float:
    """Total metres travelled by a player over the match.

    ``distance_lookup`` maps player_id to the player's final cumulative
    distance (substitute-aware: a substitute's total only covers the period
    they were on the pitch). Players with no tracking data get 0.0 m.
    """
    dist = distance_lookup.get(player_id)
    return 0.0 if dist is None else float(dist)


def classify(player: Dict[str, Any]) -> str:
    """Label a player by how they participated in the match."""
    start_time = player["start_time"]
    end_time = player["end_time"]
    if start_time is None:
        return "Did not play"
    if start_time == "00:00:00":
        return "Starter (full)" if end_time is None else "Starter (subbed off)"
    return "Substitute"


def build_rows(
    match: Dict[str, Any],
    event_counts: Counter,
    distance_lookup: Dict[int, float],
    include_gk: bool = False,
) -> List[Dict[str, Any]]:
    """Build the table rows, sorted by team (home first) then participation.

    Players whose position is ``GK`` are skipped unless ``include_gk`` is set.
    """
    full_time_minute = match_end_minute(match)
    home_team_id = match["home_team"]["id"]
    team_names = {
        team["id"]: team["short_name"]
        for team in (match["home_team"], match["away_team"])
    }
    rows: List[tuple] = []

    for player in match["players"]:
        position = player["player_role"]["acronym"]
        if position == "GK" and not include_gk:
            continue
        status = classify(player)
        starting_minute = parse_clock(player["start_time"])
        ending_minute = parse_clock(player["end_time"])
        # A null end_time means the player finished the match, but players who
        # never took the field have no meaningful minute values at all.
        if status != "Did not play" and ending_minute is None:
            ending_minute = full_time_minute

        rows.append(
            (
                0 if player["team_id"] == home_team_id else 1,
                {
                    "player_id": player["id"],
                    "player_name": player["short_name"],
                    "position": position,
                    "team": team_names[player["team_id"]],
                    "starting_minute": starting_minute,
                    "ending_minute": ending_minute,
                    "event_count": event_counts.get(player["id"], 0),
                    "total_dist_m": get_total_distance_m(distance_lookup, player["id"]),
                    "status": status,
                },
            )
        )

    rank = {status: index for index, status in enumerate(STATUS_ORDER)}
    rows.sort(
        key=lambda item: (
            item[0],
            rank[item[1]["status"]],
            item[1]["starting_minute"] if item[1]["starting_minute"] is not None else -1,
        )
    )
    return [row for _, row in rows]


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Print a roster table for each SkillCorner Open Data match."
    )
    parser.add_argument(
        "--include_gk",
        action="store_true",
        help="Include goalkeepers (GK) in the roster tables (default: excluded).",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    for match_id in MATCH_IDS:
        match_dir = MATCHES_DIR / match_id
        with (match_dir / f"{match_id}_match.json").open() as handle:
            match = json.load(handle)

        event_counts = count_off_ball_runs(match_dir / f"{match_id}_dynamic_events.csv")
        distance_lookup = get_final_distances(match_id)
        rows = build_rows(
            match, event_counts, distance_lookup, include_gk=args.include_gk
        )

        home = match["home_team"]["short_name"]
        away = match["away_team"]["short_name"]
        score = f"{match['home_team_score']}-{match['away_team_score']}"
        print(f"\nMatch {match_id} — {home} {score} {away}")
        print(
            tabulate(
                [[row[header] if row[header] is not None else "" for header in HEADERS]
                 for row in rows],
                headers=HEADERS,
                tablefmt="github",
            )
        )


if __name__ == "__main__":
    main()
