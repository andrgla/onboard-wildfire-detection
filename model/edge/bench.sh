#!/usr/bin/env bash
# Kjører en målerunde på Jetson Nano fra Mac-en og henter resultatene hjem. Kjør fra model/edge/:
#     ./bench.sh                                  # fp16 + fp32, nåværende effektmodus, merke r1
#     RUN=cloudscout_best_d2_s0 TAG=r2 ./bench.sh
#     PRECISIONS=fp16 POWER_SECONDS=0 ./bench.sh  # rask sjekk uten effektmåling
#     RUN=hotmap TAG=arch2 ./bench.sh             # hot-pixel-testen på CPU-en (artifacts/hotmap fra export_hotmap.py)
# Forutsetter `ssh jetson` (se agentic/Skills/gpu-accessing) og at artifacts/$RUN/ finnes lokalt
# (fra export_onnx.py på aulus). Bygger motoren på kortet hvis den mangler. Setter IKKE effektmodus eller
# klokker; det gjøres bevisst per kampanje (se RESULTS.md), så tallene i én kampanje er sammenlignbare.
set -euo pipefail
RUN=${RUN:-cloudscout_best_d4_s0}
TAG=${TAG:-r1}
HOTMAP=0; grep -q '"kind": "hotmap"' "artifacts/$RUN/meta.json" 2>/dev/null && HOTMAP=1   # hot-pixel-testen (export_hotmap.py)
if [ $HOTMAP = 1 ]; then PRECISIONS=${PRECISIONS:-cpu}; else PRECISIONS=${PRECISIONS:-"fp16 fp32"}; fi
POWER_SECONDS=${POWER_SECONDS:-30}
STAMP=$(date +%Y%m%d_%H%M%S)
quiet() { grep -v -E 'post-quantum|store now|upgraded' || true; }

[ -d "artifacts/$RUN" ] || { echo "mangler artifacts/$RUN (kjør export_onnx.py på aulus og hent den)"; exit 1; }
ssh -o BatchMode=yes jetson true 2>&1 | quiet

# Rett kortets klokke hvis vi har lov (ingen internett på kortet); ellers brukes --stamp fra Mac-en.
ssh -o BatchMode=yes jetson "sudo -n /bin/date -s @$(date +%s) >/dev/null 2>&1 || true" 2>&1 | quiet

rsync -az --exclude export_onnx.py --exclude 'export.log' --exclude __pycache__ --exclude results \
  --exclude reports --exclude '*.trt' "artifacts/$RUN" jetson:edge/artifacts/ 2>&1 | quiet
rsync -az run_pipeline.py build_engine.sh setup_bench_sudo.sh jetson:edge/ 2>&1 | quiet

[ $HOTMAP = 1 ] || ssh -o BatchMode=yes jetson "cd ~/edge && { [ -f artifacts/$RUN/engine.fp16.trt ] && [ -f artifacts/$RUN/engine.fp32.trt ]; } \
  || ./build_engine.sh artifacts/$RUN" 2>&1 | quiet

for P in $PRECISIONS; do
  ssh -o BatchMode=yes jetson "cd ~/edge && python3 run_pipeline.py artifacts/$RUN --precision $P \
    --tag $TAG --stamp $STAMP --power-seconds $POWER_SECONDS" 2>&1 | quiet
done

mkdir -p results
rsync -az jetson:edge/results/ results/ 2>&1 | quiet
for P in fp16 fp32; do
  [ $HOTMAP = 1 ] && break
  [ -f "results/trtexec_${RUN}_$P.log" ] || rsync -az "jetson:edge/artifacts/$RUN/trtexec.$P.log" \
    "results/trtexec_${RUN}_$P.log" 2>&1 | quiet
done
echo "resultater i model/edge/results/; lag rapport med: ../../.venv/bin/python report.py"
