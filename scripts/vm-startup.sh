# Setup script to run after cloning this repo:
# git clone https://github.com/MattLowrieDS/skillcorner_analytics_cup_2.git
set -e

on_error() {
  status=$1
  line=$2
  command=$3
  printf 'ERROR: script failed at line %s (exit status %s): %s\n' "$line" "$status" "$command" >&2
  exit "$status"
}
trap 'on_error "$?" "$LINENO" "$BASH_COMMAND"' ERR

# Change into directory if we are outside of it
if [ -d skillcorner_analytics_cup_2 ]; then
  cd skillcorner_analytics_cup_2
fi
# Git LFS plugin for handling large files in the opendata repo
sudo apt update && sudo apt install git-lfs
python -m pip install -r requirements.txt
git clone https://github.com/MattLowrieDS/skillcorner_pose_viz.git
git clone https://github.com/SkillCorner/opendata.git
python -m huggingface_hub.cli.hf download SkillCorner/opendata-bodypose --repo-type dataset --local-dir .
cd raw
unzip 1925299.jsonl.zip
unzip 1996435.jsonl.zip 