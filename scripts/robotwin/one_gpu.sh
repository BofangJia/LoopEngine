#!/usr/bin/env bash
set -euo pipefail
gpu=$1
shift
exec env CUDA_VISIBLE_DEVICES=0 CUDA_DEVICE_ORDER=PCI_BUS_ID "${BWRAP:-bwrap}" --bind / / --dev /dev --bind /dev/shm /dev/shm \
  --dev-bind /dev/nvidiactl /dev/nvidiactl --dev-bind /dev/nvidia-uvm /dev/nvidia-uvm \
  --dev-bind /dev/nvidia-uvm-tools /dev/nvidia-uvm-tools --dev-bind /dev/nvidia-modeset /dev/nvidia-modeset \
  --dev-bind "/dev/nvidia$gpu" "/dev/nvidia$gpu" --die-with-parent -- "$@"
