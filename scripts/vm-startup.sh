# Setup script to run after cloning this repo
# git clone https://github.com/MattLowrieDS/skillcorner_analytics_cup_2.git
set -e
# Change into directory if we are outside of it
if [ -d skillcorner_analytics_cup_2 ]; then
  cd skillcorner_analytics_cup_2
fi
# Git LFS plugin for handling large files in the opendata repo
sudo apt update && sudo apt install git-lfs
python -m pip install -r requirements.txt
git clone https://github.com/MattLowrieDS/skillcorner_pose_viz.git
git clone https://github.com/SkillCorner/opendata.git
hf download SkillCorner/opendata-bodypose --repo-type dataset --local-dir .
cd raw
unzip 1925299.jsonl.zip
unzip 1996435.jsonl.zip 