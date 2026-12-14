# Pipeline configs for shapes_48xl.sh (source this).
# TP4 on one chip: the trn2.3xlarge's best config (sup18): everything FP8, AdaLN table, per-block
# graphs, 2-head attention calls, text encoder and VAE parked on the host while the DiT runs.
PC_TP4='{"transformer_overrides": {"fp8_ffn": true, "fp8_attn": true, "adaln_table": true, "compile_per_block": true, "attention_heads_per_call": 2}, "text_encoder_fp8": true, "residency": {"park_vae_above_rows": 0, "park_text_encoder_above_rows": 0}}'
# TP8 on two chips (192 GB HBM): the same DiT, all resident (no parking); 7 heads a rank -> 1 a call.
# Text encoder BF16: FP8's SwiGLU packing needs the rank's MLP width (25600 / 8 = 3200) to be a
# multiple of 256 (TP4's 6400 is).
PC_TP8='{"transformer_overrides": {"fp8_ffn": true, "fp8_attn": true, "adaln_table": true, "compile_per_block": true, "attention_heads_per_call": 1}}'
# TP8, the rank's 7 heads in one attention call a block (vs 7 one-head calls).
PC_TP8H7='{"transformer_overrides": {"fp8_ffn": true, "fp8_attn": true, "adaln_table": true, "compile_per_block": true, "attention_heads_per_call": 7}}'
# CP shapes: ring attention, so no attention_heads_per_call (it needs CP 1).
# TP8 x CP2 on four chips: all resident, BF16 text encoder (as TP8).
PC_TP8CP2='{"transformer_overrides": {"fp8_ffn": true, "fp8_attn": true, "adaln_table": true, "compile_per_block": true}}'
# TP4 x CP2 on two chips: TP4's per-core weights, so the 3xl's parking.
PC_TP4CP2='{"transformer_overrides": {"fp8_ffn": true, "fp8_attn": true, "adaln_table": true, "compile_per_block": true}, "text_encoder_fp8": true, "residency": {"park_vae_above_rows": 0, "park_text_encoder_above_rows": 0}}'
