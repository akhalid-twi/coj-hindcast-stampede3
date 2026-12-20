#!/bin/bash
# Rerun Storm_2014-11-25 with the trimmed window (2014-11-18 to 2014-11-30), alone on one spr node.
# Usage (on Stampede3, from this repo):  bash run_2014trim.sh            -> print the job plan only
#                                        bash run_2014trim.sh --submit   -> submit
set -e
REPO=$(cd "$(dirname "$0")" && pwd)
COJ=/work2/12010/akhalid_twi/stampede3/COJ/coj-ras2d-production
CFG=$SCRATCH/COJ/jobs/config_coj_hindcast_2014trim.yml

mkdir -p $SCRATCH/COJ/02_simulations/_config $SCRATCH/COJ/jobs
cp "$REPO/hindcast_coj_2014trim.csv" $SCRATCH/COJ/02_simulations/_config/
cp "$REPO/config_coj_hindcast_2014trim.yml" "$CFG"

cd $COJ/03_scripts/preprocessing
python run.py --config "$CFG" --out-dir $SCRATCH/COJ/jobs
if [ "$1" == "--submit" ]; then
    python run.py --config "$CFG" --out-dir $SCRATCH/COJ/jobs --submit
fi
