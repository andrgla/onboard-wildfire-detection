#!/bin/bash
# Én arbeider for val/test-byttet: tar neste ledige jobb i swap_jobs.txt (krav med mkdir, så flere arbeidere på
# flere GPU-maskiner kan dele køen over felles hjem-mappe) og trener den med SWAP=1. Begrenset antall CPU-tråder,
# siden kjøringene er CPU-bundet. Kjøres fra model/server/ i en egen kopi av repoet:
#   bash swap_worker.sh GPU [tråder]
GPU=$1; THREADS=${2:-6}
mkdir -p logs/claims
while read -r line; do
  tag=${line##*TAG=}
  [ -f ../results/cloudscout_$tag.json ] && continue
  mkdir logs/claims/$tag 2>/dev/null || continue
  echo "$(hostname) GPU $GPU: $tag $(date +%H:%M)"
  env $line SWAP=1 CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS \
    ../../.venv/bin/python cloudscout.py > logs/swap_$tag.log 2>&1 || echo "FEIL i $tag"
done < swap_jobs.txt
echo "$(hostname) GPU $GPU: ingen flere jobber $(date +%H:%M)"
