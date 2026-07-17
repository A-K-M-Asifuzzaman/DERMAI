#!/bin/bash
# Overnight "best model" chain.
#
# Waits for the current run + its evaluation to finish, benchmarks backbones on THIS
# machine, picks the strongest that fits the budget, trains it, evaluates it.
# Everything is logged; nothing needs a human.
set -u
cd "/Users/asifzaman/Desktop/untitled folder"

echo "=== waiting for current training + eval chain  $(date '+%H:%M:%S') ==="
while pgrep -f "scripts/train_classifier.py|scripts/evaluate.py|scripts/gradcam_demo.py" > /dev/null; do
  sleep 30
done

echo "=== benchmarking backbones  $(date '+%H:%M:%S') ==="
PYTHONUNBUFFERED=1 uv run python scripts/pick_backbone.py --budget-hours 10 --epochs 20 \
  > logs/pick_backbone.log 2>&1
tail -6 logs/pick_backbone.log

# macOS ships bash 3.2 (Apple froze it over GPLv3), so `readarray`/`mapfile` do not
# exist -- using them fails at runtime with "unbound variable", which `bash -n` cannot
# catch because it is a missing builtin, not a syntax error. awk is portable everywhere.
PICK_LINE=$(uv run python -c "
import json; from dermai.config import REPORT_DIR
r = json.loads((REPORT_DIR/'backbone_choice.json').read_text())['recommended']
print(r['backbone'], r['size'], r['batch_size'])
" 2>/dev/null)

BACKBONE=$(printf '%s' "$PICK_LINE" | awk '{print $1}')
SIZE=$(printf '%s'     "$PICK_LINE" | awk '{print $2}')
BS=$(printf '%s'       "$PICK_LINE" | awk '{print $3}')

if [ -z "$BACKBONE" ] || [ -z "$SIZE" ] || [ -z "$BS" ]; then
  echo "!! no usable recommendation (got: '$PICK_LINE'); aborting"
  exit 1
fi
echo "=== training $BACKBONE @ ${SIZE}px bs=$BS  $(date '+%H:%M:%S') ==="

PYTHONUNBUFFERED=1 uv run python scripts/train_classifier.py \
  --backbone "$BACKBONE" --size "$SIZE" --batch-size "$BS" \
  --epochs 20 --workers 6 --tag classifier_best \
  > logs/train_best.log 2>&1
echo "=== train exit=$?  $(date '+%H:%M:%S') ==="

PYTHONUNBUFFERED=1 uv run python scripts/evaluate.py --tag classifier_best \
  > logs/evaluate_best.log 2>&1
echo "=== evaluate exit=$?  $(date '+%H:%M:%S') ==="

PYTHONUNBUFFERED=1 uv run python scripts/gradcam_demo.py --tag classifier_best \
  > logs/gradcam_best.log 2>&1
echo "=== gradcam exit=$?  DONE $(date '+%H:%M:%S') ==="
