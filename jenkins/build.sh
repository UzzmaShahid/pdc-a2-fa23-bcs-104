#!/bin/bash
# PDC A2 pipeline (FA23-BCS-104): new data batch -> Kaggle retrain -> gate -> deploy
set -uo pipefail

KUSER=uzzmashahid
KERNEL=$KUSER/fa23-bcs-104-retrain
BATCH_DS=$KUSER/fa23-bcs-104-batches
CKPT_DS=$KUSER/fa23-bcs-104-checkpoint
IMAGE=uzmashahid/fa23-bcs-104-food101
APP_URL=http://localhost:8000
ACCEL=NvidiaTeslaT4            # T4 x2 (check: kaggle kernels push --help)
B=${BUILD_NUMBER:-0}
W=$(mktemp -d)
fail() { echo "BUILD FAILED: $*"; exit 1; }

# ---- 1) find the batch file added/changed by the latest commit ----
BATCH=$(git diff --name-only HEAD~1 HEAD -- data/ 2>/dev/null | grep -E '\.csv$' | tail -n1)
if [ -z "$BATCH" ] || [ ! -f "$BATCH" ]; then
  echo "No new batch file in data/ - nothing to do."
  exit 0
fi
NAME=$(basename "$BATCH" .csv)
echo "== New batch: $BATCH ($(($(wc -l < "$BATCH") - 1)) rows)"

# ---- upload it as a new version of the private batch dataset ----
mkdir -p "$W/batch" && cp "$BATCH" "$W/batch/"
echo "{\"title\": \"fa23-bcs-104-batches\", \"id\": \"$BATCH_DS\", \"licenses\": [{\"name\": \"CC0-1.0\"}]}" > "$W/batch/dataset-metadata.json"
kaggle datasets version -p "$W/batch" -m "$NAME (build $B)" || fail "batch upload failed"

wait_ready() {
  sleep 30
  for i in $(seq 1 60); do
    s=$(kaggle datasets status "$1" 2>&1)
    echo "dataset $1: $s"
    [ "$s" = "ready" ] && return 0
    sleep 10
  done
  return 1
}
wait_ready "$BATCH_DS" || fail "batch dataset never became ready"

# ---- 2) start retraining on Kaggle (T4 x2) ----
sed -i "s/^EXPECTED_BATCH = .*/EXPECTED_BATCH = \"$NAME\"/" kaggle/train.py
kaggle kernels push -p kaggle/ --accelerator "$ACCEL" || fail "kernel push failed"

# ---- 3) poll until finished: waits through the queue, 40-min limit once running ----
sleep 30
START=$(date +%s); RUN_START=""
while true; do
  s=$(kaggle kernels status "$KERNEL" 2>&1)
  echo "$(date +%T) $s"
  if echo "$s" | grep -q "has status"; then
    case "$(echo "$s" | tr '[:lower:]' '[:upper:]')" in
      *COMPLETE*) break ;;
      *ERROR*|*CANCEL*) fail "Kaggle run ended with: $s" ;;
      *RUNNING*) [ -z "$RUN_START" ] && RUN_START=$(date +%s) ;;
    esac
  fi
  NOW=$(date +%s)
  [ -n "$RUN_START" ] && [ $((NOW - RUN_START)) -gt 2400 ] && fail "timeout: running for more than 40 min"
  [ $((NOW - START)) -gt 43200 ] && fail "timeout: 12 hours"
  sleep 30
done

# ---- 4) download model.pt and metrics.json ----
rm -rf out && mkdir out
kaggle kernels output "$KERNEL" -p out || fail "download failed"
[ -f out/model.pt ] && [ -f out/metrics.json ] || fail "model.pt or metrics.json missing"
cat out/metrics.json

# ---- 5) gate: deploy only if better than the running app ----
NEW=$(python3 -c "import json; print(json.load(open('out/metrics.json'))['accuracy'])")
OLD=$(curl -s --max-time 20 "$APP_URL/accuracy" | python3 -c "import sys,json; print(json.load(sys.stdin)['accuracy'])" 2>/dev/null || echo 0)
echo "== Gate: new accuracy = $NEW, running app = $OLD"

if python3 -c "import sys; sys.exit(0 if float('$NEW') > float('$OLD') else 1)"; then
  python3 -c "import json; m=json.load(open('out/metrics.json')); m['model_version']='build-$B'; json.dump(m, open('out/metrics.json','w'), indent=2)"
  cp out/model.pt out/metrics.json app/

  mkdir -p "$W/ckpt" && cp out/model.pt out/metrics.json "$W/ckpt/"
  echo "{\"title\": \"fa23-bcs-104-checkpoint\", \"id\": \"$CKPT_DS\", \"licenses\": [{\"name\": \"CC0-1.0\"}]}" > "$W/ckpt/dataset-metadata.json"
  kaggle datasets version -p "$W/ckpt" -m "build-$B" || fail "checkpoint upload failed"

  docker build -t "$IMAGE:latest" -t "$IMAGE:build-$B" . || fail "docker build failed"
  echo "$DH_PASS" | docker login -u "$DH_USER" --password-stdin || fail "docker login failed"
  docker push "$IMAGE:latest" || fail "push latest failed"
  docker push "$IMAGE:build-$B" || fail "push build-$B failed"

  docker rm -f food101 || true
  docker run -d --restart always --name food101 -p 8000:8000 "$IMAGE:latest" || fail "docker run failed"
  echo "model deployed"
else
  echo "model rejected"
fi
