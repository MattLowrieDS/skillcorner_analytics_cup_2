#!/usr/bin/env bash
#
# Generate fatigue-trace animations for every player of a match.
#
# Combines the per-match/per-mode helper scripts:
#   scripts/anim_1925299_full.sh
#   scripts/anim_1925299_tracking.sh
#   scripts/anim_1996435_full.sh
#   scripts/anim_1996435_tracking.sh
#
# Usage:
#   scripts/create_match_animation.sh --match_id 1925299 --mode full
#   scripts/create_match_animation.sh --match_id 1996435 --mode tracking
#   scripts/create_match_animation.sh --match_id 1996435 --mode full --out_dir /tmp/animations
#   scripts/create_match_animation.sh --match_id 1925299 --mode full --player_id 51002,287934
#   scripts/create_match_animation.sh --match_id 1925299 --mode full --output_format gif

set -u

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(dirname "$SCRIPT_DIR")"

MATCH_ID=""
MODE=""
OUT_DIR="__unset__"
PLAYER_ID=""
OUTPUT_FORMAT="mp4"

usage() {
  cat <<EOF
Usage: $(basename "$0") --match_id <ID> --mode <MODE> [--out_dir <DIR>] [--player_id <IDS>] [--output_format <FORMAT>]

Options:
  --match_id <ID>   Match id. Allowed values: 1925299, 1996435
  --mode <MODE>     Animation mode. Allowed values: full, tracking
  --out_dir <DIR>   Base output directory; <MODE>/<MATCH_ID>/ is appended.
                    Default: visuals/match_animations (so the default output is
                    visuals/match_animations/<MODE>/<MATCH_ID>/).
                    Relative paths are resolved from the current directory.
  --player_id <IDS>
                    Only render these players. <IDS> is a single player id or a
                    comma-separated list of player ids (e.g. 51002,287934).
                    Default: every starting player in the match roster.
  --output_format <FORMAT>
                    Animation file format. Allowed values: mp4, gif
                    Default: mp4
  -h, --help        Show this help message
EOF
}

# Hashmap: match id -> space-separated player ids
# These are all the match starting players for each club except for:
# - No goalkeepers are included
# - Player 69111 (match 1925299) is include because they subbed on in the first half
# A table of all players for each match can be viewed by running:
# $ python scripts/rosters.py
players_for_match() {
  case "$1" in
    1925299) echo "51002 287934 795537 965697 560983 797298 560986 560882 51043 69111 795530 560989 51694 11897 809166 966112 560987 560984 50982 966114" ;;
    1996435) echo "133852 51000 18573 51644 28293 998256 51045 25534 17231 795547 133854 973078 809759 560893 26766 51005 42513 50959 51646 50949 51686" ;;
  esac
}

# Hashmap: match id -> last minute to render
minute_end_for() {
  case "$1" in
    1925299) echo 96 ;;
    1996435) echo 94 ;;
  esac
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --match_id)
      MATCH_ID="${2:-}"
      shift 2 || shift
      ;;
    --match_id=*)
      MATCH_ID="${1#*=}"
      shift
      ;;
    --mode)
      MODE="${2:-}"
      shift 2 || shift
      ;;
    --mode=*)
      MODE="${1#*=}"
      shift
      ;;
    --out_dir)
      OUT_DIR="${2:-}"
      shift 2 || shift
      ;;
    --out_dir=*)
      OUT_DIR="${1#*=}"
      shift
      ;;
    --player_id)
      PLAYER_ID="${2:-}"
      shift 2 || shift
      ;;
    --player_id=*)
      PLAYER_ID="${1#*=}"
      shift
      ;;
    --output_format)
      OUTPUT_FORMAT="${2:-}"
      shift 2 || shift
      ;;
    --output_format=*)
      OUTPUT_FORMAT="${1#*=}"
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Error: unknown argument: $1" >&2
      usage >&2
      exit 1
      ;;
  esac
done

if [[ -z "$MATCH_ID" || -z "$MODE" ]]; then
  echo "Error: both --match_id and --mode are required." >&2
  usage >&2
  exit 1
fi

case "$MATCH_ID" in
  1925299|1996435) ;;
  *)
    echo "Error: --match_id must be one of: 1925299, 1996435 (got: $MATCH_ID)" >&2
    exit 1
    ;;
esac

case "$MODE" in
  full|tracking) ;;
  *)
    echo "Error: --mode must be one of: full, tracking (got: $MODE)" >&2
    exit 1
    ;;
esac

case "$OUTPUT_FORMAT" in
  mp4|gif) ;;
  *)
    echo "Error: --output_format must be one of: mp4, gif (got: $OUTPUT_FORMAT)" >&2
    exit 1
    ;;
esac

MINUTE_START=0
MINUTE_END="$(minute_end_for "$MATCH_ID")"

if [[ -n "$PLAYER_ID" ]]; then
  # Accept a single id or a comma-separated list; the render loop splits on spaces.
  PLAYER_IDS="${PLAYER_ID//,/ }"
  for pid in $PLAYER_IDS; do
    if [[ ! "$pid" =~ ^[0-9]+$ ]]; then
      echo "Error: --player_id must be a player id or a comma-separated list of player ids (got: $pid)" >&2
      exit 1
    fi
  done
  if [[ -z "${PLAYER_IDS// /}" ]]; then
    echo "Error: --player_id requires a non-empty value." >&2
    exit 1
  fi
else
  PLAYER_IDS="$(players_for_match "$MATCH_ID")"
fi

if [[ "$OUT_DIR" == "__unset__" ]]; then
  OUT_DIR="visuals/match_animations"
elif [[ -z "$OUT_DIR" ]]; then
  echo "Error: --out_dir requires a non-empty value." >&2
  exit 1
elif [[ "$OUT_DIR" != /* ]]; then
  # Resolve a user-supplied relative path from where the script was invoked.
  OUT_DIR="$PWD/$OUT_DIR"
fi

# Always nest the mode and match id under the output directory.
OUT_DIR="${OUT_DIR%/}/${MODE}/${MATCH_ID}/"

# The original scripts assume they are run from the repository root.
cd "$REPO_ROOT"

mkdir -p "$OUT_DIR"

for player_id in $PLAYER_IDS; do
  python visualize.py \
    --player_id="$player_id" \
    --minute_start="$MINUTE_START" \
    --minute_end="$MINUTE_END" \
    --trace_path="model_data/fatigue_idata_${MODE}.nc" \
    --feature_parquet=".cache/features/${MATCH_ID}_fatigue_features.parquet" \
    --out_dir="$OUT_DIR" \
    --train_mode="$MODE" \
    --output_format="$OUTPUT_FORMAT"
done
