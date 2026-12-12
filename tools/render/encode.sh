#!/usr/bin/env bash
# Encode PNG frames (one per 0.05 s control step) to an H.264 MP4 at 30 fps.
# Usage: tools/render/encode.sh FRAME_DIR OUT.mp4 [STEP_RATE]
set -euo pipefail
dir=$1; out=$2; rate=${3:-20}
ffmpeg -y -loglevel error -framerate "$rate" -pattern_type glob -i "$dir/frame_*.png" \
  -vf "minterpolate=fps=30:mi_mode=blend,format=yuv420p" -c:v libx264 -crf 18 -preset slow "$out"
echo "$out"
