#!/usr/bin/env bash
# Kjører CloudScout-eksperimenter sekvensielt på ett GPU-kort, én logg per kjøring (sweep_<TAG>.log).
# Metrikkene havner i ../results/cloudscout[_fullres]_<TAG>.json; oppsummer med summarize_results.py.
#
# Kjør fra model/server/ i tmux:
#   tmux new -d -s sweep "bash sweep_cloudscout.sh stage1"
#   tmux new -d -s sweep "SUFFIX=_p10 bash sweep_cloudscout.sh stage1 PATIENCE=10"
#   tmux new -d -s sweep "bash sweep_cloudscout.sh run TAG LOSS=cell POS_WEIGHT=sqrt AUG=1 SEED=0"
#   tmux new -d -s archs "GPU=1 bash sweep_cloudscout.sh archs"     # arkitektursammenligningen (../archs.py)
#   tmux new -d -s widths "GPU=0 bash sweep_cloudscout.sh widths"   # breddevarianter (WIDTH) + 3. seed wide d4
#   tmux new -d -s wass "GPU=0 bash sweep_cloudscout.sh wass"       # Sinkhorn-tap, sidestilt med arch_*
#   tmux new -d -s more "GPU=0 bash sweep_cloudscout.sh more"       # flere arkitekturer (dilatert, ASPP, smale nett)
# SCRIPT=cloudscout_fullres.py velger 512 px-skriptet (standard er cloudscout.py, 128 px). GPU velger kort (standard 0).
set -u
PY=../../.venv/bin/python
SCRIPT=${SCRIPT:-cloudscout.py}

run() {
    tag=$1; shift
    log="sweep_$tag.log"
    [ "$SCRIPT" != cloudscout.py ] && log="sweep_${SCRIPT%.py}_$tag.log"   # samme TAG på 512 px skal ikke overskrive
    echo "$(date +%T) start $tag ($*)"
    if env CUDA_VISIBLE_DEVICES=${GPU:-0} LR=1.0 TAG="$tag" "$@" $PY "$SCRIPT" > "$log" 2>&1; then
        echo "$(date +%T) ferdig $tag"
    else
        echo "$(date +%T) FEIL $tag (se $log)"
    fi
}

case ${1:-} in
stage1)    # tapsvekt x tap, 2 seeds; seed-løkka ytterst så én seed av alt er ferdig først
    # ekstra VAR=verdi etter stage1 sendes til alle kjøringene; SUFFIX legges til i navnet (f.eks. _p10)
    shift
    for seed in 0 1; do
        for loss in pixel cell; do
            for pw in full sqrt none; do
                run "${loss}_${pw}${SUFFIX:-}_s$seed" LOSS=$loss POS_WEIGHT=$pw SEED=$seed "$@"
            done
        done
    done ;;
archs)     # arkitekturer for F1 mot latens/energi, med beste oppsett fra 2026-11-04, 2 seeds.
    # cloudscout d2/d3/d4 trenes ikke på nytt: cloudscout_best_d{2,3,4}_s{0,1} har samme oppsett.
    shift
    best="LOSS=pixel POS_WEIGHT=full AUG=1 PATIENCE=10"
    for seed in 0 1; do
        run "arch_fcn_shallow_s$seed"        $best SEED=$seed ARCH=fcn_shallow "$@"
        run "arch_cloudscout_d5_s$seed"      $best SEED=$seed ARCH=cloudscout DEPTH=5 "$@"
        run "arch_cloudscout_wide_d4_s$seed" $best SEED=$seed ARCH=cloudscout_wide DEPTH=4 "$@"
        run "arch_mobilenet_unet_s$seed"     $best SEED=$seed ARCH=mobilenet_unet "$@"
        run "arch_unet_s$seed"               $best SEED=$seed ARCH=unet "$@"
        run "arch_resnet_unet_s$seed"        $best SEED=$seed ARCH=resnet_unet "$@"
    done ;;
widths)    # breddevarianter som fyller midten av kostnadskurven (0.1-4 G MAC), + 3. seed av cloudscout_wide d4
    shift
    best="LOSS=pixel POS_WEIGHT=full AUG=1 PATIENCE=10"
    run "arch_cloudscout_wide_d4_s2" $best SEED=2 ARCH=cloudscout_wide DEPTH=4 "$@"
    for seed in 0 1; do
        run "arch_mobilenet_unet_w0.5_s$seed"  $best SEED=$seed ARCH=mobilenet_unet WIDTH=0.5 "$@"
        run "arch_mobilenet_unet_w0.75_s$seed" $best SEED=$seed ARCH=mobilenet_unet WIDTH=0.75 "$@"
        run "arch_mobilenet_unet_w1.4_s$seed"  $best SEED=$seed ARCH=mobilenet_unet WIDTH=1.4 "$@"
        run "arch_cloudscout_d4_w0.5_s$seed"   $best SEED=$seed ARCH=cloudscout DEPTH=4 WIDTH=0.5 "$@"
        run "arch_cloudscout_d4_w2_s$seed"     $best SEED=$seed ARCH=cloudscout DEPTH=4 WIDTH=2 "$@"
    done ;;
wass)      # BCE + Sinkhorn-tap (LOSS=pixel_wass) som sidestilte modeller til arch_*-kjøringene med samme arkitektur
    shift
    best="LOSS=pixel_wass POS_WEIGHT=full AUG=1 PATIENCE=10"
    for seed in 0 1; do
        run "wass_mobilenet_unet_w0.5_s$seed" $best SEED=$seed ARCH=mobilenet_unet WIDTH=0.5 "$@"
        run "wass_cloudscout_d4_s$seed"       $best SEED=$seed ARCH=cloudscout DEPTH=4 "$@"
    done ;;
more)      # flere arkitekturer/bredder (2026-11-20): smal mobilenet, smale unet/resnet, dilatert FCN, MobileNet-ASPP
    shift
    best="LOSS=pixel POS_WEIGHT=full AUG=1 PATIENCE=10"
    for seed in 0 1; do
        run "arch_mobilenet_unet_w0.25_s$seed" $best SEED=$seed ARCH=mobilenet_unet WIDTH=0.25 "$@"
        run "arch_mobilenet_unet_w0.35_s$seed" $best SEED=$seed ARCH=mobilenet_unet WIDTH=0.35 "$@"
        run "arch_mobilenet_aspp_w0.5_s$seed"  $best SEED=$seed ARCH=mobilenet_aspp WIDTH=0.5 "$@"
        run "arch_mobilenet_aspp_s$seed"       $best SEED=$seed ARCH=mobilenet_aspp "$@"
        run "arch_dilated_fcn_s$seed"          $best SEED=$seed ARCH=dilated_fcn "$@"
        run "arch_dilated_fcn_w2_s$seed"       $best SEED=$seed ARCH=dilated_fcn WIDTH=2 "$@"
        run "arch_resnet_unet_w0.25_s$seed"    $best SEED=$seed ARCH=resnet_unet WIDTH=0.25 "$@"
        run "arch_resnet_unet_w0.5_s$seed"     $best SEED=$seed ARCH=resnet_unet WIDTH=0.5 "$@"
        run "arch_unet_w0.25_s$seed"           $best SEED=$seed ARCH=unet WIDTH=0.25 "$@"
        run "arch_unet_w0.5_s$seed"            $best SEED=$seed ARCH=unet WIDTH=0.5 "$@"
    done ;;
run)       # én kjøring: run TAG VAR=verdi ...
    shift; run "$@" ;;
*)
    echo "bruk: bash sweep_cloudscout.sh stage1 | archs | widths | wass | more | run TAG VAR=verdi ..."; exit 1 ;;
esac
