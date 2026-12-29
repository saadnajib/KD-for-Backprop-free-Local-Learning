# Experiment log: KD for backprop-free local learning

**How to read the tables.** Numbers are last-epoch test accuracy (%). "BP" is the student trained with backprop *using the teacher signal in that row*; only the "None" row is backprop alone. "Local" is the same student trained block by block, each block with its own classifier. Gap = Local − BP in the same row.

**Common setup.** Teacher ResNet-50 (ImageNet weights, fine-tuned on CIFAR-10, 97.6 %). SGD, learning rate 0.05, cosine schedule, batch size 128, **100 epochs**.

## Experiment 1: KD signals, ResNet-18 student (Dec 2026)

CIFAR-10, 4 local blocks (the 4 ResNet stages), 1 seed.

| Teacher signal | BP | Local | Gap |
|---|---|---|---|
| None | 94.75 | 93.11 | −1.64 |
| Logits | 95.69 | 94.61 | −1.08 |
| Features (FitNets) | 97.20 | 96.68 | −0.52 |
| Logits + features | 96.78 | 96.16 | −0.62 |
| OFA | 94.91 | 93.44 | −1.47 |
| Attention | 96.04 | pending | |
| LAKD-style | not applicable | pending | |

Observation: features are the best signal for both BP and local training. One seed only, so not yet confirmed.

## Experiment 2: number of local blocks, VGG student (Dec 2026)

CIFAR-10, logit KD, 3 seeds (mean).

| Layers / blocks | BP, no teacher | BP + logits | Local, no teacher | Local + logits | Gap, no teacher | Gap, with teacher |
|---|---|---|---|---|---|---|
| 8 / 2 | 94.39 | 95.05 | 93.91 | 95.00 | −0.49 | −0.05 |
| 8 / 4 | 94.24 | 95.04 | 93.41 | 94.68 | −0.83 | −0.36 |
| 8 / 8 | 94.41 | 95.12 | 92.44 | 94.09 | −1.97 | −1.03 |
| 16 / 16 | 94.53 | 94.93 | 90.86 | 93.04 | −3.67 | −1.89 |

Observation: the gap grows with the number of blocks, and the teacher recovers about half of it or more.

## Experiment 3: first baselines, small VGG student (Dec 2026)

CIFAR-10, 4 layers, 4 local blocks, 3 seeds (mean ± std).

| Teacher signal | BP | Local | Gap |
|---|---|---|---|
| None | 92.97 ± 0.15 | 92.86 ± 0.12 | −0.11 |
| Logits | 94.33 ± 0.04 | 94.38 ± 0.13 | +0.05 |

Observation: with one layer per block there is almost no gap to close.

## Next

- Repeat experiment 1 with 200 epochs, then more seeds for the main rows.
- CIFAR-100 with the same grid.
- Memory of the largest local block, with the teacher listed separately.
