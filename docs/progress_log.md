# Weekly progress log

Fill in one row before each weekly meeting. Course ends 31 Mar 2027.

| Wk | Dates | Done this week | Findings (numbers, plots) | Blockers / questions |
|----|-------|----------------|---------------------------|----------------------|
| 1 | 29 Oct – 4 Nov | Kickoff meeting; repository and first codebase set up | — | Milestone deadlines to fix |
| 2 | 5 – 11 Nov | | | |
| 3 | 12 – 18 Nov | Read Nøkland & Eidnes 2019 (local error signals) | Their main method still back-propagates inside each layer's sub-network; pred alone is ~2.4 points behind backprop on CIFAR-10 VGG8B, predsim matches it | — |
| 4 | 19 – 25 Nov | Supervisor meeting: KD methods, LAKD named as rival paper, baseline plan agreed ([notes](meetings/2026-11-19-supervisor.md)) | — | Next meeting Mon 7 Dec |
| 5 | 26 Nov – 2 Dec | Baselines implemented as agreed: pretrained torchvision teacher; student end-to-end (± KD); student local (± KD); KD signals checked against reference code; LAKD-style config; run scripts and results table. LAKD, OFA-KD, FitNets, AT, SP read and summarised; first search for other local-learning + KD papers; seven research gaps drafted ([related work](related_work.md)) | No GPU results yet. Pipeline checks on a CIFAR-10 subset (CPU): all configs train; predsim needs Adam; raw FitNets weight 100 is mis-scaled for an ImageNet-pretrained teacher ([details](baselines.md)). Literature: LAKD is CNN-only with same-family pairs, has no auxiliary classifiers and no logit KD | Cluster login to verify. Three statements from the meeting do not match the papers (see meeting notes) |
| 6 | 3 – 9 Dec | *Plan:* run the baseline matrix on the cluster (teacher, B1, B2, B4, L1; 3 seeds); meeting Mon 7 Dec | | |
| 7 | 10 – 16 Dec | | | |
| 8 | 17 – 23 Dec | | | |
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
