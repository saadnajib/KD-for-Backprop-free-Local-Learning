# Research questions and scope

Updated after the supervisor meeting of 19 Nov 2026 ([notes](meetings/2026-11-19-supervisor.md)) and the
literature check of 2 Dec 2026 ([related work](related_work.md)). To be finalised in milestone 3.

## Core hypothesis
Greedy local learning loses accuracy as the number of gradient-isolated blocks grows, because early blocks
optimise a short-sighted objective and discard information that later blocks need (InfoPro: 7.4 % → 24.6 % test
error on CIFAR-10 when a ResNet-32 is split into 16 modules). A frozen pretrained teacher can give every block a
target that reflects the whole network, without any gradient crossing a block boundary.

## Positioning against LAKD (the rival paper)
LAKD is the only paper found that explicitly frames itself as "local learning + KD". What it does and does not do:

| | LAKD (Zhang et al. 2024) | This project |
|---|---|---|
| Student training | 3–4 gradient-isolated segments, **no auxiliary classifiers** | blocks with auxiliary classifiers and local label losses (the standard local-learning setup) |
| Teacher signal | feature MSE per segment + CAT attention at the output; **no logit KD** | logit KD at every block (KL / OFA), feature MSE, attention, relational — compared under one protocol |
| Architectures | same-family CNN pairs only | CNN → CNN and **ViT → CNN** |
| Controls | no teacher-free local baseline; baselines copied from another paper; no seeds | teacher-free local baselines, matched end-to-end runs with the *same* loss, several seeds |
| Cost | GPU memory at one batch size; no time | step time, teacher time and peak memory logged for every run |

## Research questions
| RQ | Question | What varies | Config knobs |
|----|----------|-------------|--------------|
| RQ1 | **Where** should the teacher be injected? | which blocks get teacher logits / features | `kd.logit.blocks`, `kd.feature_map`, `local.heads` |
| RQ2 | **Which** signal works under gradient isolation? | KL, OFA, MSE hint, attention, similarity; KD replacing the label loss | `kd.logit.loss`, `kd.logit.weight` (1.0 = replace), `kd.hint`, `kd.attention`, `kd.sp` |
| RQ3 | Homogeneous vs **heterogeneous** teacher? | CNN teacher vs ViT teacher for a CNN student | `teacher.checkpoint` (ResNet-50 / ViT-B/16) |
| RQ4 | What does it **buy**, and at what cost? | gap to the end-to-end student; time and memory per step | logged: `acc`, `acc_b*`, `step_ms`, `teacher_ms`, `peak_mem_mb` |
| RQ5 (candidate) | Does the teacher flatten the accuracy-vs-number-of-blocks curve? | K = 2, 4, 8, 16 local blocks | needs a finer block split of the student (not implemented yet) |

## Comparisons that answer them
- **What the teacher adds locally:** `local_kd_*` vs `local_baseline` (and vs `local_predsim`, the stronger teacher-free baseline).
- **What gradient isolation costs with the same loss:** `local_kd_logits` vs `e2e_kd_logits` run with `e2e.heads=all kd.logit.blocks=all`.
- **What KD adds without isolation:** `e2e_kd_logits` vs `e2e_baseline`.
- **Rival mechanism:** `local_kd_lakd_sdm` (feature mimicry, no auxiliary label losses) vs `local_kd_hints` (same hints + auxiliary classifiers) vs `local_kd_logits`.
- **Heterogeneous:** `local_kd_ofa_vit` vs `local_kd_logits` (same student, ViT vs ResNet teacher).

## Open decisions (see the questions in the meeting notes)
Schedule (simultaneous vs sequential), benchmark for the LAKD comparison, whether the teacher's forward pass
counts in the cost, number of blocks, datasets (CIFAR-10 only or also CIFAR-100), number of seeds (at least 3).
