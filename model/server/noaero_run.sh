for s in 0 1; do
  for spec in "mobilenet_aspp_w0.5 ARCH=mobilenet_aspp WIDTH=0.5" "mobilenet_aspp ARCH=mobilenet_aspp" "dilated_fcn ARCH=dilated_fcn"; do
    set -- $spec; name=$1; shift
    SCRIPT=cloudscout_noaero.py GPU=1 bash sweep_cloudscout.sh run noaero_${name}_s$s LOSS=pixel POS_WEIGHT=full AUG=1 PATIENCE=10 SEED=$s "$@"
  done
done
echo "$(date +%T) eval start"
CUDA_VISIBLE_DEVICES=1 ../../.venv/bin/python eval_spatial_noaero.py noaero_ > eval_spatial_noaero.log 2>&1 && echo "$(date +%T) eval ferdig" || echo "$(date +%T) eval FEIL"
