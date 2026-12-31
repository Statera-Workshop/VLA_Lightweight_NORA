# VLA_Lightweight_NORA

<!-- registry:begin (Physical AI Model Taxonomy & Registry v1.3, 13.5) -->
| Registry field | Value |
| --- | --- |
| Primary function | `control.action_policy` |
| Learning paradigm (method) | multi-stage (original training; inference only here) |
| weights_origin | public |
| evidence_level | not_applicable (inference only, not a TrainingRun) |
| S verdict | **pass** (see table below) |
| Training / inference / checkpoint / functional validation | S check only / not_tested / not published / not_tested |
<!-- registry:end -->

Part of the *Physical AI* model library of **Statera-Workshop** (PAI-SG Phase 3).

| | |
| --- | --- |
| Check level | **S - first-pass check**: the model runs and converges on a small benchmark under a short fixed budget. Not a performance claim; the detailed verification follows later. |
| What was run | public pretrained weights, inference only |
| Data | synthetic table-top scenes (5) with a pick-up instruction |
| Verdict | **pass** - finite, repeatable, input-dependent |
| Metric | inference checks passed (finite, repeatable, input-dependent) = **3.0** (reference: chance / trivial baseline = 3.0) |
| Compute | 0.053 GPU-h on one RTX 4090, seed 777 |


## Notes

NORA (Hung et al. 2025), Qwen2.5-VL 3B + FAST action tokens, pre-trained (OXE), unnorm bridge_orig; weights declare-lab/nora; code https://github.com/declare-lab/nora; action shape (1, 7), first action [0.0026, -0.0211, 0.0037, 0.0005, -0.016, -0.0017, 1.0]; seed 777

## Method and Workshop deviations

See the docstring at the top of `code/vlainfer.py`: it names the paper, what is implemented, and every simplification.

## Run

```bash
# 1. data (see code/prep_*.py where present), 2. the check:
python code/vlainfer.py --model nora
python - <<'EOF'
import json; print(json.load(open("runs/vla_nora/result.json")))
EOF
```

`code/common.py` holds the shared logger, the S pass rule and the reference metrics.

## Licence

Code of this repository: MIT (see LICENSE). Pretrained weights, datasets and third-party code that the scripts
download keep their own licences; check them before redistribution or commercial use.
