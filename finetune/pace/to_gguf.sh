#!/usr/bin/env bash
set -eu
MERGED=${1:-data/merged}
OUT=${2:-data/verifier.gguf}
QUANT=${3:-Q4_K_M}
if [ -z "${LLAMA_CPP:-}" ]; then
  echo "set LLAMA_CPP to your llama.cpp folder" >&2
  exit 2
fi
if [ ! -d "$MERGED" ]; then
  echo "merged model folder not found: $MERGED" >&2
  exit 2
fi
TEMP="${OUT%.gguf}.f16.gguf"
python "$LLAMA_CPP/convert_hf_to_gguf.py" "$MERGED" --outfile "$TEMP" --outtype f16
"$LLAMA_CPP/build/bin/llama-quantize" "$TEMP" "$OUT" "$QUANT"
rm -f "$TEMP"
echo "wrote $OUT"
