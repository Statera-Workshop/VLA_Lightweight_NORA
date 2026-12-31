#!/usr/bin/env bash
# Phase 3 VLA A environments (12-31). New venvs only (on top of p3_pub with --system-site-packages);
# no existing env is changed. Each install step is capped at 60 min (blocked(install) rule: half a day).
set -u
cd "$(dirname "$0")/.."
E=<data_root>/envs
BASE=$E/p3_pub/bin/python
TV=$($BASE -c "import torch, torchvision; print(f'torch=={torch.__version__.split(\"+\")[0]}\ntorchvision=={torchvision.__version__.split(\"+\")[0]}')")
echo "$TV" > /tmp/p3_vla_constraints.txt
mk() { [ -x "$E/$1/bin/python" ] || $BASE -m venv --system-site-packages "$E/$1"; }
cl() { [ -d "ext/$1" ] || git clone -q --depth 1 "$2" "ext/$1"; }
mkdir -p ext
cl nora https://github.com/declare-lab/nora
cl minivla https://github.com/Stanford-ILIAD/openvla-mini
cl vla_adapter https://github.com/OpenHelix-Team/VLA-Adapter
cl bitvla https://github.com/ustcwhy/BitVLA
cl graspvla https://github.com/PKU-EPIC/GraspVLA
C="-c /tmp/p3_vla_constraints.txt"
# NORA
mk p3_vla_nora
timeout 3600 $E/p3_vla_nora/bin/pip install -q $C -r ext/nora/inference/requirements.txt 2>&1 | tail -3 \
  || timeout 3600 $E/p3_vla_nora/bin/pip install -q --no-deps -r ext/nora/inference/requirements.txt 2>&1 | tail -3
# EdgeVLA (LeRobot SmolVLA)
mk p3_vla_lerobot
timeout 3600 $E/p3_vla_lerobot/bin/pip install -q $C "lerobot[smolvla]" 2>&1 | tail -3
# OpenVLA-OFT family (MiniVLA prismatic, VLA-Adapter): transformers 4.40.1 as pinned by the authors
mk p3_vla_oft
timeout 3600 $E/p3_vla_oft/bin/pip install -q $C transformers==4.40.1 tokenizers==0.19.1 timm==0.9.10 draccus \
  json-numpy jsonlines peft==0.11.1 sentencepiece accelerate diffusers uv 2>&1 | tail -3
$E/p3_vla_oft/bin/pip install -q --no-deps -e ext/minivla 2>&1 | tail -2
$E/p3_vla_oft/bin/pip install -q --no-deps -e ext/vla_adapter 2>&1 | tail -2
# BitVLA: its own transformers fork + openvla-oft + bitvla packages
mk p3_vla_bit
timeout 3600 $E/p3_vla_bit/bin/pip install -q $C draccus json-numpy jsonlines peft sentencepiece accelerate \
  diffusers timm==0.9.10 2>&1 | tail -3
for d in transformers openvla-oft bitvla; do
  [ -d ext/bitvla/$d ] && $E/p3_vla_bit/bin/pip install -q --no-deps -e ext/bitvla/$d 2>&1 | tail -2
done
echo "VLA SETUP: done"
