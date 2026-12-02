# Related work, and the research gaps it leaves

Status 2 Dec 2026. Everything below was checked against the paper text (arXiv) and, where it exists, the
official or reference code. "Not stated" means the paper does not say. Tick a paper when you have read it yourself.

## 1. The rival: LAKD

**Zhang, Zhang, Zhao, Zhang, Zhu — "LAKD-Activation Mapping Distillation Based on Local Learning", arXiv
[2408.11478](https://arxiv.org/abs/2408.11478) (Aug 2024).** No venue stated, no code released. - [ ] read

**What it does**
- *Separation-Decoupling Mechanism (SDM).* The student is cut into 3 segments (CIFAR ResNets) or 4 (ImageNet
  ResNet-18) with `detach` between them. Quote: "we employ the detach method and do not introduce local modules
  commonly used in local learning" — there are **no auxiliary classifiers**.
- *Loss.* `L = α·CE + (1−α)·L_att + β·L_f`. `L_f` is the squared-L2 distance between teacher and student feature
  maps at each cut; `L_att` is the class-activation-map loss of CAT-KD at the output. Because of the detach,
  labels and `L_att` reach the last segment only; **every earlier segment is trained by feature mimicry alone**.
  There is **no logit-KD term**.
- *Non-Directional Activation Mapping (NDAM).* A spatial weight from the teacher's previous layer,
  `W = a·avgpool(Σ_c|T_c|) + b·maxpool(Σ_c|T_c|)` (best a = 0.25, b = 0.75), re-weights the target.
- *Experiments.* CIFAR-100: ResNet56→20, ResNet110→32, ResNet32×4→8×4, WRN-40-2→16-2, WRN-40-2→40-1,
  VGG13→VGG8. CIFAR-10: ResNet56→20. ImageNet: ResNet34→18. "Teachers and students have the same architecture."

**Reported results (CIFAR-100, top-1 %)**

| Pair | Teacher | Student alone | KD | CAT-KD | LAKD |
|---|---|---|---|---|---|
| ResNet56 → ResNet20 | 72.34 | 69.06 | 70.66 | 71.62 | **72.01** |
| ResNet110 → ResNet32 | 74.31 | 71.14 | 73.08 | 73.62 | **74.26** |
| ResNet32×4 → ResNet8×4 | 79.42 | 72.50 | 73.33 | **76.91** | 75.72 |
| WRN-40-2 → WRN-16-2 | 75.61 | 73.26 | 74.92 | 75.60 | **75.87** |
| WRN-40-2 → WRN-40-1 | 76.61 (sic) | 71.98 | 73.54 | **74.82** | 74.47 |
| VGG13 → VGG8 | 74.64 | 70.36 | 72.98 | **74.65** | 74.45 |

ImageNet ResNet34→18: LAKD 71.51 vs CAT-KD 71.26 (student 69.75). GPU memory: −17.1 % (CIFAR, batch 1024) and
−4.4 % (ImageNet) relative to training the student alone.

**Weaknesses we can cite**
1. Same-family CNN pairs only. No ViT, no mixed CNN pair — although CAT-KD, which it builds on, did test mixed pairs.
2. No auxiliary classifiers and no logit KD: the standard local-learning setup combined with KD is not covered.
   The authors name auxiliary networks as future work.
3. No teacher-free local-learning baseline (DGL, InfoPro, predsim are not even cited), so the paper cannot say
   what the teacher adds to a locally trained student.
4. LAKD wins 3 of 6 CIFAR-100 pairs; margins over CAT-KD are −1.19 to +0.64 points, single runs, no seeds.
5. All baseline numbers equal those in CAT-KD's tables, which used a different schedule (240 epochs, step decay)
   from LAKD's (300 epochs, linear decay); DKD and ReviewKD from the same tables are left out — with them, LAKD
   is best on 2 of the 6 CIFAR-100 pairs.
6. Not reproducible as written: the weights α, β, the NDAM operator, pooling sizes, how channel mismatches are
   handled (needed for WRN-40-2→WRN-40-1) and the augmentation are not given.
7. Cost evidence is one memory figure per dataset, measured at a batch size (1024) different from training (64);
   no training time.
8. Very coarse locality (3–4 segments); no study of the number of segments.

## 2. Knowledge distillation

- [ ] **Hinton, Vinyals & Dean 2015 — Distilling the Knowledge in a Neural Network** ([1503.02531](https://arxiv.org/abs/1503.02531)).
  Soft targets at temperature T, loss scaled by T². `losses.soft_kd` matches the reference implementation
  (RepDistiller); benchmark setting 0.1·CE + 0.9·KD, T = 4.
- [ ] **Romero et al. 2015 — FitNets** ([1412.6550](https://arxiv.org/abs/1412.6550)). Squared-L2 between a
  teacher "hint" layer and a student "guided" layer **through a learned regressor**, as a first training stage,
  followed by KD. It does not compare MSE with other feature losses. In the CRD benchmark the joint version
  (CE + 100·MSE at one middle layer) is below plain KD in 12 of 13 pairs. `losses.hint_loss`.
- [ ] **Zagoruyko & Komodakis 2017 — Attention Transfer** ([1612.03928](https://arxiv.org/abs/1612.03928)).
  Match channel-pooled, L2-normalised spatial attention maps; discards sign and channel identity, so it needs no
  projector. Across CNN families it can hurt: in the CRD benchmark AT is *below the undistilled student* for
  VGG13→MobileNetV2 (59.40 vs 64.60) and ResNet50→MobileNetV2 (58.58 vs 64.60). `losses.attention_transfer`.
- [ ] **Tung & Mori 2019 — Similarity-Preserving KD** ([1907.09682](https://arxiv.org/abs/1907.09682)).
  Match batch×batch similarity matrices; shape-agnostic. γ = 3000 comes from their CIFAR-10 experiments (batch
  128) and was inherited by the CRD benchmark. `losses.similarity_preserving`.
- [ ] **Hao et al., NeurIPS 2023 — One-for-All (OFA-KD)** ([2310.19444](https://arxiv.org/abs/2310.19444)).
  Features of different architecture families are poorly aligned (CKA analysis), so OFA adds exit classifiers at
  four depths of the **student** and distils the teacher's final logits into each, with a loss whose target-class
  term is raised to a power γ ≥ 1 (γ = 1 is plain KD). The student is trained **end-to-end**. CIFAR-100 at 224 px:
  Swin-T→ResNet18 80.54 (KD 78.74), ViT-S→ResNet18 80.15 (KD 77.26). Paper and official code differ in the loss
  (see the docstring of `losses.ofa_loss`). **Our per-block logit KD is this design with a stop-gradient between blocks.**

## 3. Local learning without a teacher (baselines)

- [x] **Nøkland & Eidnes, ICML 2019 — Training Neural Networks with Local Error Signals** ([1901.06656](https://arxiv.org/abs/1901.06656)).
  Per-layer `pred` (classifier) + `sim` (similarity matching) losses; CIFAR-10 VGG8B test error: backprop 5.99,
  pred 8.40, sim 7.16, predsim 5.58. Single runs, Adam. `local_baseline.yaml` (pred) and `local_predsim.yaml`.
- [ ] **Belilovsky, Eickenberg & Oyallon, ICML 2020 — Decoupled Greedy Learning** ([1901.08164](https://arxiv.org/abs/1901.08164)).
  All blocks updated on every batch with their own auxiliary networks (`schedule: simultaneous`).
- [ ] **Wang et al., ICLR 2021 — Revisiting Locally Supervised Learning (InfoPro)** ([2101.10832](https://arxiv.org/abs/2101.10832)).
  Why greedy local learning degrades. CIFAR-10, ResNet-32, test error for K = 2 / 4 / 8 / 16 local modules
  (end-to-end: 7.37): greedy SL 10.30 / 16.07 / 21.19 / 24.59; DGL 8.69 / 11.48 / 14.17 / 16.21; InfoPro 7.76 /
  8.58 / 11.13 / 12.75. Memory: −42.8 % at K = 2 on ResNet-110.
- [ ] Hinton 2022 — Forward-Forward; Sun et al. — DeeperForward; Gong et al. 2026 — MonoForward (from the brief; not yet checked).
- Stronger recent supervised local learning (candidate baselines, found by search; abstracts checked only):
  AugLocal ([2402.17318](https://arxiv.org/abs/2402.17318)), ContSup ([2312.07636](https://arxiv.org/abs/2312.07636)),
  MAN ([2407.05623](https://arxiv.org/abs/2407.05623), ECCV 2024) and MAN++ ([2507.16279](https://arxiv.org/abs/2507.16279), TPAMI),
  HPFF ([2407.05638](https://arxiv.org/abs/2407.05638), ECCV 2024), MLAAN ([2406.16633](https://arxiv.org/abs/2406.16633)),
  long-term feature bank ([2406.00446](https://arxiv.org/abs/2406.00446)), successive gradient reconciliation
  ([2406.05222](https://arxiv.org/abs/2406.05222), ICML 2024), greedy local learning for language-model
  pretraining ([2610.04867](https://arxiv.org/abs/2610.04867), 2026).

## 4. Other work that combines local or block-wise training with a teacher

Found by arXiv and web search on 2 Dec 2026 (abstracts read; papers not yet read in full). None is framed as
"local learning with auxiliary classifiers + a pretrained teacher", but two neighbouring lines exist.

**(a) Local learning with distillation, but no external teacher**
- [ ] **Zihan, Yuan & Bellec 2026 — Local proxies for memory-efficient training** ([2610.23145](https://arxiv.org/abs/2610.23145)).
  For each transformer block a local proxy network is trained "to predict the global network output via
  distillation"; gradients flow through the proxy only. ViTs on CIFAR-100, LLM fine-tuning. The "teacher" is the
  network's own output. *Closest recent work in spirit; read first.*
- [ ] Zhang et al. 2019 — Be Your Own Teacher ([1905.08094](https://arxiv.org/abs/1905.08094)): the deepest classifier
  teaches shallow auxiliary classifiers, but everything is trained end-to-end.

**(b) Block-wise distillation: a teacher supervises student blocks independently** (compression / NAS community)
- [ ] Koratana et al. 2018 — LIT ([1810.01937](https://arxiv.org/abs/1810.01937)): each student block gets the
  *teacher's* previous-block representation as input and regresses the teacher's block output.
- [ ] Shao et al. 2020 — Neighbourhood Distillation ([2010.01189](https://arxiv.org/abs/2010.01189)): "break away
  from the end-to-end paradigm in the context of Knowledge Distillation"; sub-networks distilled independently, in parallel.
- [ ] Li et al., CVPR 2020 — DNA, block-wisely supervised NAS with KD ([1911.13053](https://arxiv.org/abs/1911.13053)).
- [ ] Jang et al. 2023 — Pipe-BD ([2301.12443](https://arxiv.org/abs/2301.12443)): systems work on parallel block-wise
  distillation; the teacher is run up to the current block to produce the student block's input.
- [ ] Kao, Chen & Chan 2023 — StableKD ([2312.13223](https://arxiv.org/abs/2312.13223)): splits teacher and student
  into blocks for separate distillation, then merges them back progressively towards end-to-end.
- [ ] Bercovich et al. 2024 — Puzzle ([2411.19146](https://arxiv.org/abs/2411.19146)): "blockwise local knowledge
  distillation" for architecture search in LLMs.
- [ ] Ramadan et al. 2026 — ZeroGraph ([2611.02200](https://arxiv.org/abs/2611.02200)): stores a frozen teacher's
  boundary activations as a dataset so that partitions train with no live dependency; language models; finds that
  plain regression to the teacher's boundary activations is what works.
- [ ] Yu et al. 2024 — Block-wise logit distillation ([2411.01547](https://arxiv.org/abs/2411.01547)); Xu & Yu 2026 —
  when block-wise additivity breaks in distillation-based NAS ([2611.07487](https://arxiv.org/abs/2611.07487));
  Li et al. 2021 — BRECQ, block reconstruction for quantization ([2102.05426](https://arxiv.org/abs/2102.05426)).
- Federated / split setting: He et al., NeurIPS 2020 — FedGKT ([2007.14513](https://arxiv.org/abs/2007.14513)).

The structural difference between line (b) and local learning (our reading of the abstracts): block-wise
distillation feeds each student block the **teacher's** activations, so blocks are fully independent, but teacher
and student must share block boundaries of compatible shape (LIT, for example, requires the same width). Local
learning feeds each block the **student's own** detached features, so nothing has to match in shape, and a ViT
can in principle teach a CNN.

*Search coverage:* 17 arXiv queries (abstract / all-field) and 3 web searches. Not done: forward-citation search
of LAKD, InfoPro and DGL (Semantic Scholar and Google Scholar were not reachable), and the Forward-Forward
literature. Treat the list as a first pass, not as complete.

## 5. Research gaps

| # | Gap | Evidence | How this project addresses it |
|---|-----|----------|-------------------------------|
| G1 | **Auxiliary-classifier local learning + a pretrained teacher** has not been studied (in what we found). | LAKD has no auxiliary heads and no logit KD; local-proxy work distils the network's own output; block-wise KD trains blocks to reproduce teacher activations. | `local_kd_logits` and variants; `local_kd_lakd_sdm` as the rival mechanism |
| G2 | **Heterogeneous teacher (ViT → CNN) under gradient isolation** is untested. | LAKD: same-family CNNs only. OFA-KD: heterogeneous, but end-to-end. Block-wise KD needs matching block interfaces. | `local_kd_ofa_vit`; OFA's logit-space idea applied per isolated block |
| G3 | **Which teacher signal survives gradient isolation** — logits, feature MSE, attention, relational — under one protocol with seeds. | LAKD fixes feature MSE + attention and has no ablation removing either. | one loss object, six signals, matched end-to-end controls |
| G4 | **Does a teacher flatten the accuracy-vs-number-of-blocks curve?** | InfoPro shows the degradation without a teacher (7.4 → 24.6 % error at K = 16); LAKD uses 3–4 segments and does not vary K. | needs a finer block split (RQ5, not implemented) |
| G5 | **Honest cost accounting.** | LAKD: memory at one batch size, no time; nobody counts the teacher's forward pass against the claimed savings. | `step_ms`, `teacher_ms`, `peak_mem_mb` logged for every run |
| G6 | **Student-input vs teacher-input block training**: no comparison found. | Lines (a) and (b) above come from different communities (local learning vs compression / NAS). | optional extension: feed teacher activations to student blocks |
| G7 | **A reproducible benchmark.** | LAKD: no code, missing hyper-parameters, baselines taken from another paper's tables, no seeds. | public code, every run records config + commit, ≥ 3 seeds |

The strongest, most defensible combination for this project is **G1 + G2 + G3**: the standard local-learning setup
(auxiliary classifiers) with a pretrained teacher, compared across signal types and across a CNN and a ViT teacher,
with matched end-to-end controls. G4 is the natural second paper-sized question.
