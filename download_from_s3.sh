#!/bin/bash
# Pull the COJ hindcast results from S3 to the PC for the validation (Git Bash or WSL).
# Only what the analysis needs: *_max.p01.tmp.hdf (geometry, max WSE, full WSE time series), time_log.txt,
# the QA/QC html and hdf_summary json. Add FULL=1 to also pull compressed_*.h5 (about 2x the size).
#
#   export AWS_ACCESS_KEY_ID=... AWS_SECRET_ACCESS_KEY=... AWS_SESSION_TOKEN=...
#   SRC=s3://<bucket>/<prefix> LOCAL=/v/projects/.../Hindcast_stampede3 bash download_from_s3.sh
set -euo pipefail
: "${SRC:?set SRC=s3://bucket/prefix}"
: "${LOCAL:?set LOCAL=local folder}"
mkdir -p "$LOCAL"
inc=(--exclude "*" --include "*_max.p01.tmp.hdf" --include "*time_log*" --include "*.html" --include "*hdf_summary.json")
[[ -n ${FULL:-} ]] && inc+=(--include "*.h5")
aws s3 sync "$SRC/" "$LOCAL/" "${inc[@]}" --only-show-errors
echo "runs downloaded: $(ls -d "$LOCAL"/clean_* | wc -l)"
