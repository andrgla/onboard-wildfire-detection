#!/usr/bin/env bash
# Ablasjon uten aerosol: trener alle 53 run i results/spatial/ på nytt med 12 bånd (cloudscout_noaero.py),
# samme config som originalen (lest fra results/<run>.json). Hopper over run som allerede har resultat.
# Generert; kjør fra model/server/ i tmux:  tmux new -d -s noaero_all "GPU=1 bash noaero_all.sh 2>&1 | tee noaero_all.log"
set -u
r() { [ -e "../results/cloudscout_$1.json" ] && { echo "hopper over $1 (finnes)"; return; }
      SCRIPT=cloudscout_noaero.py bash sweep_cloudscout.sh run "$@"; }
r noaero_cloudscout_d4_w0.5_s0 LOSS=pixel POS_WEIGHT=full AUG=1 LR=1.0 PATIENCE=10 SEED=0 DEPTH=4 ARCH=cloudscout WIDTH=0.5   # = cloudscout_arch_cloudscout_d4_w0.5_s0
r noaero_cloudscout_d4_w2_s0 LOSS=pixel POS_WEIGHT=full AUG=1 LR=1.0 PATIENCE=10 SEED=0 DEPTH=4 ARCH=cloudscout WIDTH=2.0   # = cloudscout_arch_cloudscout_d4_w2_s0
r noaero_cloudscout_d5_s0 LOSS=pixel POS_WEIGHT=full AUG=1 LR=1.0 PATIENCE=10 SEED=0 DEPTH=5 ARCH=cloudscout   # = cloudscout_arch_cloudscout_d5_s0
r noaero_cloudscout_wide_d4_s0 LOSS=pixel POS_WEIGHT=full AUG=1 LR=1.0 PATIENCE=10 SEED=0 DEPTH=4 ARCH=cloudscout_wide   # = cloudscout_arch_cloudscout_wide_d4_s0
r noaero_dilated_fcn_s0 LOSS=pixel POS_WEIGHT=full AUG=1 LR=1.0 PATIENCE=10 SEED=0 DEPTH=3 ARCH=dilated_fcn WIDTH=1.0   # = cloudscout_arch_dilated_fcn_s0
r noaero_dilated_fcn_w2_s0 LOSS=pixel POS_WEIGHT=full AUG=1 LR=1.0 PATIENCE=10 SEED=0 DEPTH=3 ARCH=dilated_fcn WIDTH=2.0   # = cloudscout_arch_dilated_fcn_w2_s0
r noaero_fcn_shallow_s0 LOSS=pixel POS_WEIGHT=full AUG=1 LR=1.0 PATIENCE=10 SEED=0 DEPTH=3 ARCH=fcn_shallow   # = cloudscout_arch_fcn_shallow_s0
r noaero_mobilenet_aspp_s0 LOSS=pixel POS_WEIGHT=full AUG=1 LR=1.0 PATIENCE=10 SEED=0 DEPTH=3 ARCH=mobilenet_aspp WIDTH=1.0   # = cloudscout_arch_mobilenet_aspp_s0
r noaero_mobilenet_aspp_w0.5_s0 LOSS=pixel POS_WEIGHT=full AUG=1 LR=1.0 PATIENCE=10 SEED=0 DEPTH=3 ARCH=mobilenet_aspp WIDTH=0.5   # = cloudscout_arch_mobilenet_aspp_w0.5_s0
r noaero_mobilenet_unet_s0 LOSS=pixel POS_WEIGHT=full AUG=1 LR=1.0 PATIENCE=10 SEED=0 DEPTH=3 ARCH=mobilenet_unet   # = cloudscout_arch_mobilenet_unet_s0
r noaero_mobilenet_unet_w0.25_s0 LOSS=pixel POS_WEIGHT=full AUG=1 LR=1.0 PATIENCE=10 SEED=0 DEPTH=3 ARCH=mobilenet_unet WIDTH=0.25   # = cloudscout_arch_mobilenet_unet_w0.25_s0
r noaero_mobilenet_unet_w0.35_s0 LOSS=pixel POS_WEIGHT=full AUG=1 LR=1.0 PATIENCE=10 SEED=0 DEPTH=3 ARCH=mobilenet_unet WIDTH=0.35   # = cloudscout_arch_mobilenet_unet_w0.35_s0
r noaero_mobilenet_unet_w0.5_s0 LOSS=pixel POS_WEIGHT=full AUG=1 LR=1.0 PATIENCE=10 SEED=0 DEPTH=3 ARCH=mobilenet_unet WIDTH=0.5   # = cloudscout_arch_mobilenet_unet_w0.5_s0
r noaero_mobilenet_unet_w0.75_s0 LOSS=pixel POS_WEIGHT=full AUG=1 LR=1.0 PATIENCE=10 SEED=0 DEPTH=3 ARCH=mobilenet_unet WIDTH=0.75   # = cloudscout_arch_mobilenet_unet_w0.75_s0
r noaero_mobilenet_unet_w1.4_s0 LOSS=pixel POS_WEIGHT=full AUG=1 LR=1.0 PATIENCE=10 SEED=0 DEPTH=3 ARCH=mobilenet_unet WIDTH=1.4   # = cloudscout_arch_mobilenet_unet_w1.4_s0
r noaero_resnet_unet_s0 LOSS=pixel POS_WEIGHT=full AUG=1 LR=1.0 PATIENCE=10 SEED=0 DEPTH=3 ARCH=resnet_unet   # = cloudscout_arch_resnet_unet_s0
r noaero_resnet_unet_w0.25_s0 LOSS=pixel POS_WEIGHT=full AUG=1 LR=1.0 PATIENCE=10 SEED=0 DEPTH=3 ARCH=resnet_unet WIDTH=0.25   # = cloudscout_arch_resnet_unet_w0.25_s0
r noaero_resnet_unet_w0.5_s0 LOSS=pixel POS_WEIGHT=full AUG=1 LR=1.0 PATIENCE=10 SEED=0 DEPTH=3 ARCH=resnet_unet WIDTH=0.5   # = cloudscout_arch_resnet_unet_w0.5_s0
r noaero_unet_s0 LOSS=pixel POS_WEIGHT=full AUG=1 LR=1.0 PATIENCE=10 SEED=0 DEPTH=3 ARCH=unet   # = cloudscout_arch_unet_s0
r noaero_unet_w0.25_s0 LOSS=pixel POS_WEIGHT=full AUG=1 LR=1.0 PATIENCE=10 SEED=0 DEPTH=3 ARCH=unet WIDTH=0.25   # = cloudscout_arch_unet_w0.25_s0
r noaero_unet_w0.5_s0 LOSS=pixel POS_WEIGHT=full AUG=1 LR=1.0 PATIENCE=10 SEED=0 DEPTH=3 ARCH=unet WIDTH=0.5   # = cloudscout_arch_unet_w0.5_s0
r noaero_cloudscout_d2_s0 LOSS=pixel POS_WEIGHT=full AUG=1 LR=1.0 PATIENCE=10 SEED=0 DEPTH=2 ARCH=cloudscout   # = cloudscout_best_d2_s0
r noaero_cloudscout_d3_s0 LOSS=pixel POS_WEIGHT=full AUG=1 LR=1.0 PATIENCE=10 SEED=0 DEPTH=3 ARCH=cloudscout   # = cloudscout_best_d3_s0
r noaero_cloudscout_d4_s0 LOSS=pixel POS_WEIGHT=full AUG=1 LR=1.0 PATIENCE=10 SEED=0 DEPTH=4 ARCH=cloudscout   # = cloudscout_best_d4_s0
r noaero_sinkhorn_cloudscout_d4_s0 LOSS=pixel_wass POS_WEIGHT=full AUG=1 LR=1.0 PATIENCE=10 SEED=0 DEPTH=4 ARCH=cloudscout WIDTH=1.0 WASS_LAMBDA=1.0 WASS_BLUR=0.05   # = cloudscout_wass_cloudscout_d4_s0
r noaero_sinkhorn_mobilenet_unet_w0.5_s0 LOSS=pixel_wass POS_WEIGHT=full AUG=1 LR=1.0 PATIENCE=10 SEED=0 DEPTH=3 ARCH=mobilenet_unet WIDTH=0.5 WASS_LAMBDA=1.0 WASS_BLUR=0.05   # = cloudscout_wass_mobilenet_unet_w0.5_s0
r noaero_cloudscout_d4_w0.5_s1 LOSS=pixel POS_WEIGHT=full AUG=1 LR=1.0 PATIENCE=10 SEED=1 DEPTH=4 ARCH=cloudscout WIDTH=0.5   # = cloudscout_arch_cloudscout_d4_w0.5_s1
r noaero_cloudscout_d4_w2_s1 LOSS=pixel POS_WEIGHT=full AUG=1 LR=1.0 PATIENCE=10 SEED=1 DEPTH=4 ARCH=cloudscout WIDTH=2.0   # = cloudscout_arch_cloudscout_d4_w2_s1
r noaero_cloudscout_d5_s1 LOSS=pixel POS_WEIGHT=full AUG=1 LR=1.0 PATIENCE=10 SEED=1 DEPTH=5 ARCH=cloudscout   # = cloudscout_arch_cloudscout_d5_s1
r noaero_cloudscout_wide_d4_s1 LOSS=pixel POS_WEIGHT=full AUG=1 LR=1.0 PATIENCE=10 SEED=1 DEPTH=4 ARCH=cloudscout_wide   # = cloudscout_arch_cloudscout_wide_d4_s1
r noaero_dilated_fcn_s1 LOSS=pixel POS_WEIGHT=full AUG=1 LR=1.0 PATIENCE=10 SEED=1 DEPTH=3 ARCH=dilated_fcn WIDTH=1.0   # = cloudscout_arch_dilated_fcn_s1
r noaero_dilated_fcn_w2_s1 LOSS=pixel POS_WEIGHT=full AUG=1 LR=1.0 PATIENCE=10 SEED=1 DEPTH=3 ARCH=dilated_fcn WIDTH=2.0   # = cloudscout_arch_dilated_fcn_w2_s1
r noaero_fcn_shallow_s1 LOSS=pixel POS_WEIGHT=full AUG=1 LR=1.0 PATIENCE=10 SEED=1 DEPTH=3 ARCH=fcn_shallow   # = cloudscout_arch_fcn_shallow_s1
r noaero_mobilenet_aspp_s1 LOSS=pixel POS_WEIGHT=full AUG=1 LR=1.0 PATIENCE=10 SEED=1 DEPTH=3 ARCH=mobilenet_aspp WIDTH=1.0   # = cloudscout_arch_mobilenet_aspp_s1
r noaero_mobilenet_aspp_w0.5_s1 LOSS=pixel POS_WEIGHT=full AUG=1 LR=1.0 PATIENCE=10 SEED=1 DEPTH=3 ARCH=mobilenet_aspp WIDTH=0.5   # = cloudscout_arch_mobilenet_aspp_w0.5_s1
r noaero_mobilenet_unet_s1 LOSS=pixel POS_WEIGHT=full AUG=1 LR=1.0 PATIENCE=10 SEED=1 DEPTH=3 ARCH=mobilenet_unet   # = cloudscout_arch_mobilenet_unet_s1
r noaero_mobilenet_unet_w0.25_s1 LOSS=pixel POS_WEIGHT=full AUG=1 LR=1.0 PATIENCE=10 SEED=1 DEPTH=3 ARCH=mobilenet_unet WIDTH=0.25   # = cloudscout_arch_mobilenet_unet_w0.25_s1
r noaero_mobilenet_unet_w0.35_s1 LOSS=pixel POS_WEIGHT=full AUG=1 LR=1.0 PATIENCE=10 SEED=1 DEPTH=3 ARCH=mobilenet_unet WIDTH=0.35   # = cloudscout_arch_mobilenet_unet_w0.35_s1
r noaero_mobilenet_unet_w0.5_s1 LOSS=pixel POS_WEIGHT=full AUG=1 LR=1.0 PATIENCE=10 SEED=1 DEPTH=3 ARCH=mobilenet_unet WIDTH=0.5   # = cloudscout_arch_mobilenet_unet_w0.5_s1
r noaero_mobilenet_unet_w0.75_s1 LOSS=pixel POS_WEIGHT=full AUG=1 LR=1.0 PATIENCE=10 SEED=1 DEPTH=3 ARCH=mobilenet_unet WIDTH=0.75   # = cloudscout_arch_mobilenet_unet_w0.75_s1
r noaero_mobilenet_unet_w1.4_s1 LOSS=pixel POS_WEIGHT=full AUG=1 LR=1.0 PATIENCE=10 SEED=1 DEPTH=3 ARCH=mobilenet_unet WIDTH=1.4   # = cloudscout_arch_mobilenet_unet_w1.4_s1
r noaero_resnet_unet_s1 LOSS=pixel POS_WEIGHT=full AUG=1 LR=1.0 PATIENCE=10 SEED=1 DEPTH=3 ARCH=resnet_unet   # = cloudscout_arch_resnet_unet_s1
r noaero_resnet_unet_w0.25_s1 LOSS=pixel POS_WEIGHT=full AUG=1 LR=1.0 PATIENCE=10 SEED=1 DEPTH=3 ARCH=resnet_unet WIDTH=0.25   # = cloudscout_arch_resnet_unet_w0.25_s1
r noaero_resnet_unet_w0.5_s1 LOSS=pixel POS_WEIGHT=full AUG=1 LR=1.0 PATIENCE=10 SEED=1 DEPTH=3 ARCH=resnet_unet WIDTH=0.5   # = cloudscout_arch_resnet_unet_w0.5_s1
r noaero_unet_s1 LOSS=pixel POS_WEIGHT=full AUG=1 LR=1.0 PATIENCE=10 SEED=1 DEPTH=3 ARCH=unet   # = cloudscout_arch_unet_s1
r noaero_unet_w0.25_s1 LOSS=pixel POS_WEIGHT=full AUG=1 LR=1.0 PATIENCE=10 SEED=1 DEPTH=3 ARCH=unet WIDTH=0.25   # = cloudscout_arch_unet_w0.25_s1
r noaero_unet_w0.5_s1 LOSS=pixel POS_WEIGHT=full AUG=1 LR=1.0 PATIENCE=10 SEED=1 DEPTH=3 ARCH=unet WIDTH=0.5   # = cloudscout_arch_unet_w0.5_s1
r noaero_cloudscout_d2_s1 LOSS=pixel POS_WEIGHT=full AUG=1 LR=1.0 PATIENCE=10 SEED=1 DEPTH=2 ARCH=cloudscout   # = cloudscout_best_d2_s1
r noaero_cloudscout_d3_s1 LOSS=pixel POS_WEIGHT=full AUG=1 LR=1.0 PATIENCE=10 SEED=1 DEPTH=3 ARCH=cloudscout   # = cloudscout_best_d3_s1
r noaero_cloudscout_d4_s1 LOSS=pixel POS_WEIGHT=full AUG=1 LR=1.0 PATIENCE=10 SEED=1 DEPTH=4 ARCH=cloudscout   # = cloudscout_best_d4_s1
r noaero_sinkhorn_cloudscout_d4_s1 LOSS=pixel_wass POS_WEIGHT=full AUG=1 LR=1.0 PATIENCE=10 SEED=1 DEPTH=4 ARCH=cloudscout WIDTH=1.0 WASS_LAMBDA=1.0 WASS_BLUR=0.05   # = cloudscout_wass_cloudscout_d4_s1
r noaero_sinkhorn_mobilenet_unet_w0.5_s1 LOSS=pixel_wass POS_WEIGHT=full AUG=1 LR=1.0 PATIENCE=10 SEED=1 DEPTH=3 ARCH=mobilenet_unet WIDTH=0.5 WASS_LAMBDA=1.0 WASS_BLUR=0.05   # = cloudscout_wass_mobilenet_unet_w0.5_s1
r noaero_cloudscout_wide_d4_s2 LOSS=pixel POS_WEIGHT=full AUG=1 LR=1.0 PATIENCE=10 SEED=2 DEPTH=4 ARCH=cloudscout_wide WIDTH=1.0   # = cloudscout_arch_cloudscout_wide_d4_s2
echo "$(date +%T) eval start"
CUDA_VISIBLE_DEVICES=${GPU:-0} ../../.venv/bin/python eval_spatial_noaero.py noaero_ > eval_spatial_noaero.log 2>&1 && echo "$(date +%T) eval ferdig" || echo "$(date +%T) eval FEIL"
