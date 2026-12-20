#!/bin/bash
# Copy the finished COJ hindcast outputs from $SCRATCH to S3. Resumable: aws s3 sync uploads only what is
# missing, so rerun it after the 2014 rerun finishes or after the credentials expire.
#
#   conda activate s3env
#   export AWS_ACCESS_KEY_ID=... AWS_SECRET_ACCESS_KEY=... AWS_SESSION_TOKEN=...
#   DEST=s3://<bucket>/<prefix> bash outputs_to_s3.sh          # inside tmux
#   DRY=1 DEST=... bash outputs_to_s3.sh                       # list what would be uploaded
#
# Uploads outputs/coj_hindcast/clean_* (15 runs) and outputs/coj_hindcast_2014trim/clean_* (2014 rerun) to
# $DEST/clean_<run>/. Leftover test folders (*_idevtest) are skipped.
set -uo pipefail
: "${DEST:?set DEST=s3://bucket/prefix}"
OUT=${OUT:-$SCRATCH/COJ/02_simulations/outputs}
SCENS=${SCENS:-"coj_hindcast coj_hindcast_2014trim"}

aws sts get-caller-identity >/dev/null 2>&1 || { echo "credentials missing or expired: export fresh keys and rerun"; exit 1; }
aws configure set default.s3.max_concurrent_requests 32
aws configure set default.s3.multipart_chunksize 128MB
for s in $SCENS; do
    src=$OUT/$s
    [[ -d $src ]] || { echo "== $s: $src not found, skipped"; continue; }
    for d in "$src"/clean_*; do
        [[ -d $d ]] || continue
        run=$(basename "$d")
        [[ $run == *_idevtest ]] && { echo "   skip $run"; continue; }
        if ! ls "$d"/*_max.p01.tmp.hdf >/dev/null 2>&1; then echo "   skip $run (no *_max.p01.tmp.hdf yet)"; continue; fi
        echo "== $(date '+%F %T') $run ($(du -sh "$d" | cut -f1))"
        args=(--only-show-errors --no-follow-symlinks); [[ -n ${DRY:-} ]] && args+=(--dryrun)
        aws s3 sync "$d/" "$DEST/$run/" "${args[@]}" || { echo "== stopped at $run (expired credentials or network): rerun to continue"; exit 1; }
    done
done
echo "== done"; aws s3 ls "$DEST/" | head -30
