# KD for Backprop-free Local Learning

Can a large pretrained **teacher** give useful "hints" to a **student** that is trained greedily,
block by block, with **local losses and no end-to-end backprop**?

```
 x ──► [block 0] ─detach─► [block 1] ─detach─► [block 2] ─detach─► [block 3]
          │                   │                   │                   │
       aux head            aux head            aux head            aux head ──► prediction
          │                   │                   │                   │
        L_0                 L_1                 L_2                 L_3        (one local loss per block)
          ▲                   ▲                   ▲                   ▲
          └── teacher logits (KL / OFA) and/or teacher features (MSE hint, attention, similarity) ──┘
                                   frozen pretrained teacher
```

Each block's loss `L_k` updates block `k` only (its input is detached), so no gradient crosses a block
boundary. Backprop still runs *inside* a block: this is "no end-to-end backprop", not "no backprop at all".
The same per-block loss can also be trained end-to-end, which gives the matched upper bound.

## Baselines (agreed with the supervisor, 19 Nov 2026)

| ID | What | Config | Mode |
|----|------|--------|------|
| T  | Teacher: pretrained torchvision weights, fine-tuned on the dataset | `scripts/train_teacher.py` | — |
| B1 | Student, end-to-end backprop, labels only | `configs/e2e_baseline.yaml` | `e2e` |
| B2 | Student, end-to-end backprop, teacher logits (Hinton KD) | `configs/e2e_kd_logits.yaml` | `e2e_kd` |
| B4 | Student, local learning, labels only | `configs/local_baseline.yaml` | `local` |
| L1 | Student, local learning, teacher logits at every block | `configs/local_kd_logits.yaml` | `local_kd` |

Further configs: `e2e_kd_hints` (B3, FitNets), `local_predsim` (B5, Nøkland & Eidnes), `local_kd_hints` (L2),
`local_kd_attention` (L3), `local_kd_lakd_sdm` (R1, the rival paper's core mechanism), `local_kd_ofa_vit`
(H1, ViT teacher → CNN student). Protocol, commands and the results table: [`docs/baselines.md`](docs/baselines.md).

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .
pytest -q                                              # 94 tests, CPU only, about a minute
python -m kdlocal.train --config configs/smoke.yaml    # pipeline check on fake data
```

## Running the first baseline matrix

```bash
# 1. teacher: ImageNet-pretrained ResNet-50, fine-tuned on CIFAR-10 at 224 px  ->  checkpoints/teacher_resnet50_cifar10.pt
python scripts/train_teacher.py --arch resnet50 --source torchvision --weights DEFAULT --dataset cifar10 --epochs 15 --lr 0.01 --amp

# 2. students (each writes runs/<dataset>_<student>/<config name>/seed<k>/)
python -m kdlocal.train --config configs/e2e_baseline.yaml
python -m kdlocal.train --config configs/e2e_kd_logits.yaml
python -m kdlocal.train --config configs/local_baseline.yaml
python -m kdlocal.train --config configs/local_kd_logits.yaml

# 3. table (mean ± std over seeds, gap to end-to-end, time and memory)  ->  docs/results.md
python scripts/collect_results.py --runs runs --out docs/results.md
```

`scripts/run_baselines.sh` does all three steps on one machine. On the SLURM cluster, `bash scripts/slurm/submit_all.sh`
submits the teacher and then the student runs as a job array (`scripts/slurm/job.sbatch` runs any single command).
Any config value can be overridden on the command line: `seed=1 kd.logit.weight=0.5 student.arch=resnet`.

## Distillation signals

| Signal | Config keys | Paper | Function |
|--------|-------------|-------|----------|
| logits, KL with temperature | `kd.logit: {loss: kl}` | Hinton et al. 2015 | `soft_kd` |
| logits, OFA loss (heterogeneous teachers) | `kd.logit: {loss: ofa, ofa_gamma}` | Hao et al. 2023 | `ofa_loss` |
| feature maps, MSE through a regressor | `kd.hint` | Romero et al. 2015 (FitNets) | `hint_loss` |
| attention maps | `kd.attention` | Zagoruyko & Komodakis 2017 | `attention_transfer` |
| batch similarity (relational) | `kd.sp` | Tung & Mori 2019 | `similarity_preserving` |
| labels only, similarity matching | `local.sim_weight` | Nøkland & Eidnes 2019 | `label_similarity_loss` |

`kd.logit.blocks` and `kd.feature_map` choose **where** the teacher is injected; `kd.logit.weight: 1.0` makes KD
replace the local label loss; `local.heads` / `e2e.heads` choose which blocks get a label loss at all.

## What a run records

`metrics.jsonl` (one row per epoch) and `summary.json`: test accuracy of **every** auxiliary head (`acc_b0..`),
final accuracy (last epoch, no best-on-test selection), the teacher's own test accuracy, `step_ms`, `teacher_ms`
(the teacher's forward pass is part of the step and of the peak memory), `peak_mem_mb` (CUDA), parameter counts
and the git commit.

Guards against silently wrong results: a `*_kd` run refuses to start without a trained teacher checkpoint, a
finished run directory is never overwritten or appended to, unknown config keys raise, and a mode that does not
match the kd weights raises.

## Layout

```
configs/                   one YAML per experiment (all inherit base.yaml)
docs/                      meeting notes, research questions, related work + research gaps, baselines, progress log
scripts/train_teacher.py   fine-tune a pretrained teacher (torchvision / timm) or train a CIFAR ResNet from scratch
scripts/run_baselines.sh   teacher + first baseline matrix + results table
scripts/collect_results.py runs/ -> Markdown / CSV table
src/kdlocal/
  data.py                  CIFAR-10/100 (+ FakeData for tests), optional fixed subsets
  losses.py                the six signals above and LocalKDLoss (the per-block loss)
  models/student.py        block-wise student (VGG / ResNet), auxiliary heads, hint projectors
  models/teacher.py        frozen teacher with feature hooks; adapts normalisation and resolution to the teacher
  train.py                 modes e2e | e2e_kd | local | local_kd ; schedules simultaneous | sequential
tests/                     gradient isolation, loss-vs-reference-code checks, config validation, smoke runs
```
