#!/usr/bin/env bash
# FreeSurfer recon-all reference run, for the FastSurfer-vs-recon-all agreement check.
#
# Needs a FreeSurfer licence (free, emailed after registering at
# https://surfer.nmr.mgh.harvard.edu/registration.html). Nobody can obtain it for you.
#
# Colab reality check: the free CPU runtime has 2 vCPUs, where recon-all takes roughly
# 3-8 hours per subject. Five subjects is therefore several sessions and Colab will
# disconnect long before they finish. Use a many-core CPU VM for this step if you can;
# the script is the same, just with more threads.
#
# Usage:
#   export FS_LICENSE=/content/license.txt
#   export FREESURFER_TARBALL=/content/freesurfer-linux-ubuntu22_amd64-8.x.x.tar.gz
#   !bash ml/scripts/colab_recon_all.sh /content/t1s /content/recon_out
set -euo pipefail

T1_DIR=${1:?usage: colab_recon_all.sh <t1_dir> [out_root]}
OUT=${2:-/content/recon_out}
THREADS=${THREADS:-4}
FREESURFER_HOME=${FREESURFER_HOME:-/usr/local/freesurfer}

: "${FS_LICENSE:?set FS_LICENSE to your FreeSurfer license.txt}"
[ -f "$FS_LICENSE" ] || { echo "FS_LICENSE does not point to a file: $FS_LICENSE" >&2; exit 1; }
export FS_LICENSE

if [ ! -d "$FREESURFER_HOME" ]; then
  : "${FREESURFER_TARBALL:?set FREESURFER_TARBALL to the Linux tar.gz from surfer.nmr.mgh.harvard.edu/pub/dist/freesurfer}"
  echo "== installing FreeSurfer from $FREESURFER_TARBALL"
  tar -xzf "$FREESURFER_TARBALL" -C /usr/local
fi
[ -f "$FREESURFER_HOME/SetUpFreeSurfer.sh" ] || {
  echo "FreeSurfer setup script missing under $FREESURFER_HOME" >&2; exit 1; }
# shellcheck disable=SC1091
source "$FREESURFER_HOME/SetUpFreeSurfer.sh"

export SUBJECTS_DIR="$OUT"
mkdir -p "$OUT"
shopt -s nullglob
scans=("$T1_DIR"/*.nii.gz "$T1_DIR"/*.nii)
if [ ${#scans[@]} -eq 0 ]; then echo "no .nii/.nii.gz files in $T1_DIR" >&2; exit 1; fi

for t1 in "${scans[@]}"; do
  sid=$(basename "$t1"); sid=${sid%.nii.gz}; sid=${sid%.nii}
  if [ -f "$OUT/$sid/mri/aparc+aseg.mgz" ]; then echo "== $sid already reconstructed"; continue; fi
  echo "== recon-all $sid (hours on a small CPU)"
  recon-all -s "$sid" -i "$t1" -all -parallel -openmp "$THREADS"
done

echo "== reference segmentations written to $OUT"
echo "copy them next to the FastSurfer outputs and run:"
echo "  python ml/src/agreement.py --fastsurfer <fastsurfer_root> --recon <recon_root> --out ml/reports/agreement.csv"
