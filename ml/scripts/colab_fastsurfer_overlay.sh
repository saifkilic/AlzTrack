#!/usr/bin/env bash
# FastSurfer seg-only + AlzTrack ROI overlay, for a Colab (Ubuntu, root, GPU) runtime.
#
# No FreeSurfer licence is needed for --seg_only. Run in Colab:
#   !git clone <this project>  # or just upload ml/src + ml/scripts
#   !bash ml/scripts/colab_fastsurfer_overlay.sh /content/t1s /content/fastsurfer_out
#
# Inputs:  a directory of T1 NIfTIs (*.nii / *.nii.gz), e.g. ml/data/processed/calib_niftis.
# Outputs: <out_root>/<sid>/mri/...                     (FastSurfer segmentation + orig.mgz)
#          <out_root>/<sid>/roi_overlay.png             (6-panel overlay rendered by ml/src/overlay.py)
#          /content/fastsurfer_outputs.zip              (download this)
set -euo pipefail

T1_DIR=${1:?usage: colab_fastsurfer_overlay.sh <t1_dir> [out_root] [device]}
OUT=${2:-/content/fastsurfer_out}
DEVICE=${3:-cuda}
THREADS=${THREADS:-4}
FS_HOME=${FASTSURFER_HOME:-/content/FastSurfer}
SRC_DIR=${ALZTRACK_ML_SRC:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../src" && pwd)}

if [ ! -d "$T1_DIR" ]; then echo "no such directory: $T1_DIR" >&2; exit 1; fi
if [ ! -f "$SRC_DIR/overlay.py" ]; then echo "ml/src/overlay.py not found at $SRC_DIR" >&2; exit 1; fi

# --- FastSurfer (stable branch), installed from source as Deep-MI documents ---------------
if [ ! -x "$FS_HOME/run_fastsurfer.sh" ]; then
  echo "== cloning FastSurfer (stable) into $FS_HOME"
  git clone --branch stable https://github.com/Deep-MI/FastSurfer.git "$FS_HOME"
fi

if [ ! -x "$FS_HOME/.venv/bin/python" ]; then
  echo "== creating the FastSurfer Python environment (uv)"
  command -v uv >/dev/null || wget -qO- https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
  cd "$FS_HOME"
  uv venv --python 3.14
  # shellcheck disable=SC1091
  source .venv/bin/activate
  resolved=$(uv pip compile --no-build --torch-backend auto requirements.txt)
  uv pip sync --no-build --torch-backend auto - <<<"$resolved"
  uv pip install nibabel matplotlib          # for ml/src/overlay.py
  cd - >/dev/null
fi

# shellcheck disable=SC1091
source "$FS_HOME/.venv/bin/activate"
export PYTHONPATH="${PYTHONPATH:-}:$FS_HOME"
export FASTSURFER_HOME="$FS_HOME"

echo "== downloading model checkpoints (no-op if present)"
python "$FS_HOME/FastSurferCNN/download_checkpoints.py" --all || \
  echo "   checkpoint download reported an error; FastSurfer will retry lazily"

mkdir -p "$OUT"
shopt -s nullglob
scans=("$T1_DIR"/*.nii.gz "$T1_DIR"/*.nii)
if [ ${#scans[@]} -eq 0 ]; then echo "no .nii/.nii.gz files in $T1_DIR" >&2; exit 1; fi

for t1 in "${scans[@]}"; do
  sid=$(basename "$t1"); sid=${sid%.nii.gz}; sid=${sid%.nii}
  subject_dir="$OUT/$sid"
  seg="$subject_dir/mri/aparc.DKTatlas+aseg.deep.withCC.mgz"

  if [ ! -f "$seg" ]; then
    echo "== segmenting $sid"
    "$FS_HOME/run_fastsurfer.sh" --t1 "$t1" --sid "$sid" --sd "$OUT" --seg_only \
      --device "$DEVICE" --threads "$THREADS" --allow_root
  else
    echo "== $sid already segmented, reusing"
  fi

  [ -f "$seg" ] || seg="$subject_dir/mri/aparc.DKTatlas+aseg.deep.mgz"
  if [ ! -f "$seg" ]; then echo "!! no segmentation produced for $sid" >&2; continue; fi

  orig="$subject_dir/mri/orig.mgz"
  [ -f "$orig" ] || orig="$t1"
  echo "== rendering overlay for $sid"
  python "$SRC_DIR/extraction.py" overlay "$orig" "$seg" "$subject_dir/roi_overlay.png"
done

echo "== zipping outputs"
cd "$OUT"
python -m zipfile -c /content/fastsurfer_outputs.zip .
echo "download /content/fastsurfer_outputs.zip, then locally:"
echo "  ml/.venv311/Scripts/python.exe ml/scripts/import_colab_outputs.py <zip>"
