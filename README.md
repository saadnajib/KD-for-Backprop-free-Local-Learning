# KD for Backprop-free Local Learning

Can a large pretrained **teacher** give useful "hints" to a **student** that is
trained greedily, block by block, with **local losses and no end-to-end backprop**?

```
 x ──► [block 0] ─detach─► [block 1] ─detach─► [block 2] ─detach─► [block 3]
          │                   │                   │                   │
       aux head            aux head            aux head            aux head ──► prediction
          │                   │                   │                   │
       L_0 local           L_1 local           L_2 local           L_3 local
          ▲                   ▲                   ▲                   ▲
          └──── teacher logits (soft KD) and/or teacher features (hints) ────┘
                         from a frozen pretrained teacher
```

Each block's loss `L_k` only updates block `k` (its input is detached), so no
gradient ever flows across blocks. `L_k` mixes the usual label loss with KD
signals from the teacher (see `src/kdlocal/losses.py`).

## Layout
```
configs/               experiment configs (YAML, inherit from base.yaml)
docs/                  research questions, related work, weekly progress log
scripts/train_teacher.py   train / fine-tune the teacher, save checkpoint
src/kdlocal/
  data.py              CIFAR-10/100 (+ FakeData for smoke tests)
  losses.py            soft_kd, hint_loss (FitNets), similarity_preserving, LocalKDLoss
  models/student.py    block-wise student (VGG / ResNet), aux heads, hint projectors
  models/teacher.py    frozen teacher (torchvision ResNet or timm ViT) with feature hooks
  train.py             modes: e2e | local | local_kd ; schedules: simultaneous | sequential
tests/                 gradient-isolation + smoke tests
```

## Setup
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .
pytest -q
```

## Running
```bash
# 0. sanity check on fake data, CPU, ~1 min
python -m kdlocal.train --config configs/smoke.yaml

# 1. baselines
python -m kdlocal.train --config configs/e2e_baseline.yaml      # upper bound
python -m kdlocal.train --config configs/local_baseline.yaml    # local CE only

# 2. teacher
python scripts/train_teacher.py --arch resnet50 --dataset cifar10 --epochs 200

# 3. local learning + KD
python -m kdlocal.train --config configs/local_kd_logits.yaml
python -m kdlocal.train --config configs/local_kd_hints.yaml kd.beta=0.5 name=hints_b0.5
```
Any config value can be overridden from the CLI as `key.sub=value`.

Each run writes `runs/<name>/{config.yaml,metrics.jsonl,student.pt}`. Per epoch
it logs the losses per block, test accuracy **of every aux head** (`acc_b0..`),
final accuracy, `step_ms` and `peak_mem_mb` (CUDA only) — the RQ4 numbers.

## Research questions
See [`docs/research_questions.md`](docs/research_questions.md). In short:
where to inject the teacher (RQ1), which KD signal works locally (RQ2),
homogeneous vs heterogeneous teacher (RQ3), and what it buys in accuracy,
memory and compute (RQ4).
