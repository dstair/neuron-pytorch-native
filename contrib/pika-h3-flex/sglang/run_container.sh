#!/bin/bash
# run_container.sh NAME [extra docker args...] -- CMD...
# Runs the SGLang-Neuron image detached with the devices, models, compile cache and /bench mounted.
# Set PLUGIN_SRC=/data/sglang-neuron to mount a plugin checkout over the installed sglang_neuron.
# PORT: the host port (127.0.0.1) for the server (default 30000); PORT=0 publishes none (replicas).
I=${IMAGE:-public.ecr.aws/neuron/pytorch-inference-sglang-neuron:v0.1.0-neuron-py314-sdk-2.33.0-ubuntu26.04}
NAME=$1; shift
EXTRA=()
while [ "$#" -gt 0 ] && [ "$1" != "--" ]; do EXTRA+=("$1"); shift; done
shift
DEVICES=$(for d in /dev/neuron*; do printf -- '--device %s ' "$d"; done)
PUB=(-p "127.0.0.1:${PORT:-30000}:30000"); [ "${PORT:-30000}" = 0 ] && PUB=()
PLUG=()
if [ -n "$PLUGIN_SRC" ]; then
  PLUG=(-v "$PLUGIN_SRC/sglang_neuron:/opt/sglang-neuron/sglang_neuron:ro"
        -v "$PLUGIN_SRC/sglang_neuron:/usr/local/lib/python3.14/site-packages/sglang_neuron:ro")
fi
sudo docker rm -f "$NAME" >/dev/null 2>&1
sudo docker run -d --name "$NAME" --init --ipc=host --cap-add SYS_NICE $DEVICES \
  -v /data/models:/models:ro -v ${CACHE_ROOT:-/data/cache}:/cache -v /data/bench:/bench "${PLUG[@]}" \
  -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 -e TORCH_NEURONX_NEFF_CACHE_DIR=/cache/neff \
  -e TORCH_NEURONX_HLO_CACHE_DIR=/cache/hlo -e NKI_COMPILE_CACHE_URL=/cache/nki \
  -e HF_HUB_OFFLINE=1 "${PUB[@]}" \
  -e MALLOC_ARENA_MAX=4 -e MALLOC_TRIM_THRESHOLD_=268435456 \
  "${EXTRA[@]}" "$I" "$@"
