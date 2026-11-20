# The SGLang-Neuron image plus ffmpeg/ffprobe: SGLang's MiniMax-H3 request layer probes and
# decodes ref2va reference media with them (material_io._ffprobe_media), and the image ships
# PyAV only.
ARG BASE=public.ecr.aws/neuron/pytorch-inference-sglang-neuron:v0.1.0-neuron-py314-sdk-2.33.0-ubuntu26.04
FROM ${BASE}
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg && rm -rf /var/lib/apt/lists/*
