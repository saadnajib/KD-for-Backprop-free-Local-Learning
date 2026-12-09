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

## 8 blocks (runs of 8 Dec 2026)

Student: 8 conv layers, one per local block (`widths: [64, 64, 128, 128, 256, 256, 512, 512]`), 7.57 M parameters.

| Run | Final head | Gap to e2e (same teacher setting) | Block 0 | peak mem (MB) |
|-----|-----------|------|---------|------|
| e2e, labels | 94.41 ± 0.08 | — | 76.94* | 873 |
| e2e + teacher | **95.12 ± 0.13** | — | 76.49* | 994 |
| local, labels | 92.44 ± 0.09 | **−1.97** | 81.47 | 408 |
| local + teacher | 94.09 ± 0.18 | **−1.03** | 83.77 | 987 |

1. **With 8 blocks a local-learning gap appears:** −1.97 points without a teacher (it was −0.11 with 4 blocks).
2. **The teacher halves it:** −1.03 with the teacher. KD helps local learning more than end-to-end learning here:
   +1.65 (local) vs +0.71 (e2e). At 4 blocks the two gains were similar (+1.52 vs +1.36).
   This is the first evidence for the project's core hypothesis.
3. **Local learning cannot use the extra depth:** going from 4 to 8 layers gains +1.44 end-to-end, but −0.42 locally
   (−0.29 with the teacher).
4. Memory: local training without a teacher needs 53 % less peak memory than e2e (408 vs 873 MB); with the 224-px
   teacher the two are equal (987 vs 994 MB). Peak memory does not depend on the GPU type; step times do.

**Caveat — depth and number of blocks are confounded.** One conv per block means K = 8 is also a *deeper* network
than K = 4. To separate "more blocks" from "more layers", split the same 8-layer network into 2, 4 and 8 blocks
(`student.kwargs.layers_per_block`, submitted with `scripts/slurm/submit_depth_sweep.sh`).

## Consequences for the next experiments

- **The same 8-layer network split into 2 / 4 / 8 blocks**, and **16 layers / 16 blocks**: `bash scripts/slurm/submit_depth_sweep.sh` (36 jobs; the 8/8 case reuses the k8_* runs). Tables are labelled `vgg L=<layers> K=<blocks>`.
- **Cheaper teacher signal**: cache teacher logits once per (image, augmentation) is not possible with random
  augmentation, so measure the trade-off with a smaller / lower-resolution teacher (ResNet-18, 128 px).
- **Timing runs on one fixed partition** (e.g. `-p A100-40GB`) for every cost number in a report.
- Remaining configs (B5 predsim, L2 hints, L3 attention, R1 LAKD-style, H1 ViT teacher) after the K sweep.
