# Baseline results — CIFAR-10, 4-block VGG student (runs of 7 Dec 2026)

Teacher: ImageNet-pretrained ResNet-50, fine-tuned 15 epochs at 224 px → **97.60 %** test accuracy (last epoch).
Students: 100 epochs, SGD + cosine, batch 128, seeds 0/1/2, last-epoch test accuracy, mean ± sample std.
Generated table with timings: `docs/results.md` (`scripts/collect_results.py`).

## Accuracy per block

| ID | Run | Final head | Block 0 | Block 1 | Block 2 |
|----|-----|-----------|---------|---------|---------|
| B1 | e2e, labels | 92.97 ± 0.15 | 80.56* | 88.79* | 91.75* |
| B2 | e2e + teacher logits | **94.33 ± 0.04** | 80.27* | 89.16* | 91.95* |
| B4 | local, labels | 92.86 ± 0.12 | 83.58 ± 0.17 | 90.03 | 91.54 |
| L1 | local + teacher logits (every block) | **94.38 ± 0.13** | **85.85 ± 0.22** | **91.69** | **93.28** |

\* e2e intermediate heads are probes trained on detached features; local heads are trained with gradient
into their block. Compare block-wise numbers only *within* a training regime (B1↔B2, B4↔L1).

## What the numbers say

1. **The teacher adds the same at the output with or without gradient isolation:** +1.36 (B2−B1) vs +1.52 (L1−B4).
2. **With 4 blocks, gradient isolation costs almost nothing:** B4 is 0.11 below B1; L1 equals B2 (+0.05, within noise).
   There is no local-learning gap for the teacher to close at this depth.
3. **Local KD improves every intermediate block** (L1−B4: +2.3 / +1.7 / +1.7 at blocks 0/1/2), whereas end-to-end KD
   leaves the intermediate probes unchanged (B2−B1: −0.3 / +0.4 / +0.2). Under local training the teacher acts on
   the early blocks directly.
4. **Cost** (same GPU type only — A100-40GB, seed 0): step 15.3 ms (B1), 14.5 (B4), 41.9 (B2), 41.4 (L1), of which
   the teacher forward is 26.6 ms; peak memory 947 / 668 / 1039 / 935 MB. Local learning saves ~30 % memory without a
   teacher; the 224-px ResNet-50 teacher takes ~64 % of each KD step and most of that memory saving. Runs on A40 /
   RTX A6000 are 2–3× slower, so cross-GPU timings in `docs/results.md` must not be compared.

## Consequences for the next experiments

- **More blocks** (8, then 16): the only way to create a gap that KD could close (InfoPro: 7.4 % → 24.6 % error at
  K = 16 without a teacher). The VGG student already supports it through `student.kwargs`.
- **Cheaper teacher signal**: cache teacher logits once per (image, augmentation) is not possible with random
  augmentation, so measure the trade-off with a smaller / lower-resolution teacher (ResNet-18, 128 px).
- **Timing runs on one fixed partition** (e.g. `-p A100-40GB`) for every cost number in a report.
- Remaining configs (B5 predsim, L2 hints, L3 attention, R1 LAKD-style, H1 ViT teacher) after the K sweep.
