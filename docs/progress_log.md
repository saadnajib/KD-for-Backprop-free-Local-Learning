# Weekly progress log

Fill in one row before each weekly meeting. Course ends 31 Mar 2027.

| Wk | Dates | Done this week | Findings (numbers, plots) | Blockers / questions |
|----|-------|----------------|---------------------------|----------------------|
| 1 | 29 Oct – 4 Nov | Kickoff meeting; repository and first codebase set up | — | Milestone deadlines to fix |
| 2 | 5 – 11 Nov | | | |
| 3 | 12 – 18 Nov | Read Nøkland & Eidnes 2019 (local error signals) | Their main method still back-propagates inside each layer's sub-network; pred alone is ~2.4 points behind backprop on CIFAR-10 VGG8B, predsim matches it | — |
| 4 | 19 – 25 Nov | Supervisor meeting: KD methods, LAKD named as rival paper, baseline plan agreed ([notes](meetings/2026-11-19-supervisor.md)) | — | Next meeting Mon 7 Dec |
| 5 | 26 Nov – 2 Dec | Baselines implemented as agreed: pretrained torchvision teacher; student end-to-end (± KD); student local (± KD); KD signals checked against reference code; LAKD-style config; run scripts and results table. LAKD, OFA-KD, FitNets, AT, SP read and summarised; first search for other local-learning + KD papers; seven research gaps drafted ([related work](related_work.md)) | No GPU results yet. Pipeline checks on a CIFAR-10 subset (CPU): all configs train; predsim needs Adam; raw FitNets weight 100 is mis-scaled for an ImageNet-pretrained teacher ([details](baselines.md)). Literature: LAKD is CNN-only with same-family pairs, has no auxiliary classifiers and no logit KD | Cluster login to verify. Three statements from the meeting do not match the papers (see meeting notes) |
| 6 | 3 – 9 Dec | Cluster set up (venv on GPU nodes; login node CPU cannot run numpy); SLURM scripts. Teacher trained; baseline matrix B1/B2/B4/L1 × 3 seeds done ([findings](findings_baselines.md)) | Teacher 97.60 %. Final head: e2e 92.97, e2e+KD 94.33, local 92.86, local+KD 94.38. KD +1.4–1.5 in both regimes; with 4 blocks isolation costs ~0.1. Local KD lifts block 0 from 83.6 to 85.9 %. Teacher = ~64 % of KD step time | 4 blocks show no local-learning gap → ran 8 blocks: gap −1.97 without teacher, −1.03 with teacher (KD +1.65 local vs +0.71 e2e). Depth and K are confounded → next: same network split into 2/4/8 blocks, and K=16 |
| 7 | 10 – 16 Dec | Meeting 2 ([notes](meetings/2026-12-supervisor-2.md)): ResNet-18 student, KD-signal grid, CIFAR-10/100. Depth sweep (same 8-layer net in 2/4/8 blocks; 16 blocks) | Gap grows with blocks at fixed depth (−0.48/−0.83/−1.97; −3.67 at 16); teacher recovers ~half (gain +1.1 → +2.2 vs +0.4–0.8 for backprop) | — |
| 8 | 17 – 23 Dec | ResNet-18 grid submitted for CIFAR-10 and CIFAR-100 (13 configs, seed 0); meeting Tue 22 Dec | | Grid jobs still queued on 21 Dec |
| 9 | 24 – 30 Dec | | | |
| 10 | 31 Dec – 6 Jan | | | |
| 11 | 7 – 13 Jan | | | |
| 12 | 14 – 20 Jan | | | |
| 13 | 21 – 27 Jan | | | |
| 14 | 28 Jan – 3 Feb | | | |
| 15 | 4 – 10 Feb | | | |
| 16 | 11 – 17 Feb | | | |
| 17 | 18 – 24 Feb | | | |
| 18 | 25 Feb – 3 Mar | | | |
| 19 | 4 – 10 Mar | | | |
| 20 | 11 – 17 Mar | | | |
| 21 | 18 – 24 Mar | | | |
| 22 | 25 – 31 Mar | | | |

## Milestones
| # | Milestone | Deadline | Status |
|---|-----------|----------|--------|
| 1 | Literature review & background study | TBD | In progress: seed papers summarised, first LL+KD search done |
| 2 | Initial codebase & baselines | 7 Dec 2026 (meeting) | Code ready; GPU runs pending |
| 3 | Finalise research questions & scope | TBD | Draft in `research_questions.md` |
| 4 | Experiments & ablations | TBD | |
| 5 | Final architecture / findings write-up | TBD (≤ 31 Mar 2027) | |
