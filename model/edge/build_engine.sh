#!/usr/bin/env bash
# Bygger TensorRT-motorer fra model.onnx PÅ Jetson Nano (motorer er ikke flyttbare mellom GPU-er/TRT-versjoner).
# Kjør på kortet fra model/edge/:   ./build_engine.sh artifacts/cloudscout_best_d4_s0
# Skriver <dir>/engine.fp16.trt og <dir>/engine.fp32.trt + trtexec-logger. INT8 finnes ikke på denne GPU-en.
set -euo pipefail
DIR=${1:?bruk: ./build_engine.sh artifacts/<RUN>}
TRTEXEC=/usr/src/tensorrt/bin/trtexec

for PREC in fp16 fp32; do
  FLAG=""; [ "$PREC" = fp16 ] && FLAG="--fp16"
  echo "== bygger $PREC"
  "$TRTEXEC" --onnx="$DIR/model.onnx" --saveEngine="$DIR/engine.$PREC.trt" $FLAG \
      --workspace=1024 --warmUp=2000 --duration=30 --avgRuns=100 --verbose \
      > "$DIR/trtexec.$PREC.log" 2>&1 || { echo "trtexec feilet, se $DIR/trtexec.$PREC.log"; exit 1; }
  # Lag som faller tilbake til CPU eller ikke støttes ugyldiggjør "onboard"-tallet: si fra i stedet for å skjule det.
  if grep -i -E "unsupported|fall(ing)? ?back|not supported|on cpu" "$DIR/trtexec.$PREC.log" | grep -v -i "INT8" ; then
    echo "!! ADVARSEL: mulig fallback i $PREC, se loggen over før du rapporterer tall"
  fi
  grep -E "GPU Compute Time|Latency:|Throughput" "$DIR/trtexec.$PREC.log" | tail -4
done
