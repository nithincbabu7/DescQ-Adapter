#!/bin/bash
# One environment for all three modules. Run from the repository root.
set -e
conda create -y -n descq_adapter -c conda-forge python=3.10
eval "$(conda shell.bash hook)"
conda activate descq_adapter

pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
# --no-deps: MA-LMM pins other torch/transformers versions; everything it needs is in requirements.txt
pip install -e MA-LMM --no-deps
