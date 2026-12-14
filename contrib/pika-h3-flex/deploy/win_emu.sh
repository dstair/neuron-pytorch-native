#!/bin/bash
# win_emu.sh CALL [ROWS]: tools/window_attn_emu.py on dump2/c<CALL>_qkv*, in the image on CPU
sudo docker run --rm -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 -v /data/bench:/bench --entrypoint python3 sglang-neuron-pika:v0.1.0 \
  /bench/tools/window_attn_emu.py /bench/out/dump2/c$1 0,12,25,37,49 ${2:-512} "$3" 2>&1 | grep -v -i warn
