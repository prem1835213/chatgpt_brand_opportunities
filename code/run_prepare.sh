#!/bin/bash
# One-time setup + run. Usage:  bash run_prepare.sh
set -e
cd "$(dirname "$0")"
if [ ! -d .venv ]; then
  python3 -m venv .venv
fi
.venv/bin/python -m pip install -q -U pip
.venv/bin/python -m pip install -q -U "huggingface_hub[hf_xet]" pandas pyarrow tqdm
.venv/bin/python prepare_wildchat.py "$@" 2>&1 | tee run.log
echo "DONE" >> run.log
