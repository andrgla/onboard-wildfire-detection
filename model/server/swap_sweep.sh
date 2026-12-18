#!/bin/bash
# Val/test-byttet (SWAP=1: scene 4 = val, scene 3 = test): trener alle jobbene i swap_jobs.txt (de 26 CNN-ene i
# figur 23, 2 seeds, samme innstillinger og navn som originalene) med WORKERS parallelle jobber per GPU.
# Kjøres fra model/server/ i en egen kopi av model/ (ikke den delte), så results/ og weights/ ikke blandes.
# Bruk: bash swap_sweep.sh "0 1" 2      (GPU-liste, jobber per GPU)
GPUS=($1); PER=${2:-2}; N=$(( ${#GPUS[@]} * PER ))
mkdir -p logs
for w in $(seq 0 $((N - 1))); do
  gpu=${GPUS[$(( w % ${#GPUS[@]} ))]}
  (
    i=0
    while read -r line; do
      if [ $(( i % N )) -eq $w ]; then
        tag=${line##*TAG=}
        [ -f ../results/cloudscout_$tag.json ] || env $line SWAP=1 CUDA_VISIBLE_DEVICES=$gpu \
          ../../.venv/bin/python cloudscout.py > logs/swap_$tag.log 2>&1
      fi
      i=$((i + 1))
    done < swap_jobs.txt
  ) &
done
wait
echo "TRENING FERDIG $(date)"
