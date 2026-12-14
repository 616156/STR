#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
sae_python="${SAE_PYTHON:-/home/hnyu/miniconda3/bin/python}"
sae_out="${1:-experiment/outputs/sae_behavior_training/sae_line_v2_20260908}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-6}"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
mkdir -p "$sae_out"
"$sae_python" -m unittest discover -s experiment/tests -v > "$sae_out/tests.log" 2>&1
"$sae_python" -m experiment.src.prepare_behavior_training --config experiment/configs/sae_line_v2.yaml --out "$sae_out"
"$sae_python" -m experiment.src.train_behavior_v2 --out "$sae_out" --reference-audit
"$sae_python" -m experiment.src.train_behavior_v2 --out "$sae_out" --baselines
"$sae_python" -m experiment.src.train_behavior_v2 --out "$sae_out" --tiny
"$sae_python" -m experiment.src.train_behavior_v2 --out "$sae_out" --arms \
  sae_oldP_c8 sae_a0_c8 sae_aligned_c4 sae_aligned_c8 sae_aligned_c12 \
  direction_aligned_c8 sae_aligned_rec_c8 sae_aligned_recR_c8 sae_aligned_full_c8
"$sae_python" -m experiment.src.report_behavior_v2 --out "$sae_out"
