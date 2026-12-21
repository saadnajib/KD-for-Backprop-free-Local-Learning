# Supervisor meeting 2 — December 2026

*Exact date not recorded in the transcript (the week before the supervisor's holiday). Next meeting: **Tue 22 Dec 2026, 16:00**.*

## What was agreed
1. **Position against LAKD** (one supervision type: activation/attention-based). This project: a **grid** of KD signals ×
   architectures, to find which signal works best in which scenario.
2. **Student:** ResNet-18 (or smaller), teacher ResNet-50 (already trained). The 4 ResNet stages are the 4 local blocks
   first; finer splits (layers / 8 blocks) later.
3. **Local learning:** a classifier on every block; its logits learn from the teacher's **final** logits (OFA-style), or
   the block features learn from the teacher's intermediate features (FitNets-style).
4. **Four baselines:** student with backprop (upper bound); student with local learning (aux classifiers); teacher logits
   guiding the backprop student; teacher logits guiding every local block.
5. **KD signals to compare:** activation/attention (LAKD's type, as baseline), logit-based, feature-based, hybrid (OFA).
6. **Datasets:** CIFAR-10 and CIFAR-100 for now (MNIST too easy); larger later if it works.
7. **Later:** heterogeneous teacher (ViT → CNN).
8. **When there is time:** search for more prior work to compare with besides LAKD.
9. Goal stated by the supervisor: get the local student as close to backprop as possible, while saving memory.

## Status (21 Dec)
| Item | Status |
|------|--------|
| Grid configs (13 per dataset) for the ResNet-18 student | ready: `scripts/slurm/submit_grid.sh` |
| CIFAR-10 runs with the ResNet-18 student | to submit |
| CIFAR-100 teacher + runs | to submit (the script trains the teacher first) |
| VGG results (4 and 8 blocks) | done — `docs/findings_baselines.md` (8 blocks: teacher halves the local-learning gap) |
| More prior work | first list in `docs/related_work.md` (block-wise KD, local proxies) |
| ViT teacher | config ready (`local_kd_ofa_vit.yaml`), teacher not trained |
