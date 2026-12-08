#!/usr/bin/env bash
set -euo pipefail
if [ "$#" -ne 3 ]; then
  echo 'Usage: DEVICE=cuda bash scripts/package_author.sh DATA_DIR ORIGINAL_WORK_DIR OUTPUT_DIR' >&2
  exit 2
fi
# The XGBoost members were trained on GPU and match their saved predictions within
# 1e-7 only when restored there; DEVICE=cpu is for checkpoints trained on CPU.
DEVICE="${DEVICE:?set DEVICE=cuda (or cpu for CPU-trained checkpoints)}"
DATA="$1"
AUTHOR_WORK="$2"
OUTPUT="$3"
PYTHON_BIN="${PYTHON_BIN:-python}"
if [ -e "$OUTPUT" ]; then
  echo 'Choose a new output directory; existing outputs are never overwritten.' >&2
  exit 2
fi
mkdir -p "$OUTPUT"
source scripts/final_members.sh
# Both splits use the train-mode runs: labels of val and test never feed features.
for SPLIT in val test; do
  if [ "$SPLIT" = val ]; then CSV=val_predictions.csv; else CSV=sample_submission.csv; fi
  "$PYTHON_BIN" -m ctr.package_original --data-dir "$DATA" --work-dir "$AUTHOR_WORK" \
    --runs $MEMBERS --split "$SPLIT" --device "$DEVICE" \
    --calibration submission/submission.json --out "$OUTPUT/final-$SPLIT"
  "$PYTHON_BIN" -m ctr.predict --bundle "$OUTPUT/final-$SPLIT" --out "$OUTPUT/$CSV" --reference "submission/$CSV"
  tar -czf "$OUTPUT/final-$SPLIT.tar.gz" -C "$OUTPUT" "final-$SPLIT"
done
"$PYTHON_BIN" -m scripts.ensemble_ablation --data-dir "$DATA" --work-dir "$AUTHOR_WORK" --out "$OUTPUT/model_ablations.json"
"$PYTHON_BIN" - "$OUTPUT" <<'PY'
import hashlib,json,sys
from pathlib import Path
root=Path(sys.argv[1]); result={}
for p in sorted(root.glob('*.tar.gz')):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    result[p.name]={'bytes':p.stat().st_size,'sha256':h.hexdigest()}
(root/'SHA256.json').write_text(json.dumps(result,indent=2)+'\n')
(root/'READY.txt').write_text('Original author checkpoints passed restore and reference CSV checks.\n')
PY
