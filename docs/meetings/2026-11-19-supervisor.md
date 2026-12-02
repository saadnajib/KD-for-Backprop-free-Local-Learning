# Supervisor meeting — 19 Nov 2026

*Date inferred from the recording ("two weeks from now is the third"); correct it if wrong.*
*Notes written from the meeting transcript. The section "Checked against the papers" was added afterwards.*

## What was covered
1. **KD recap.** Logit distillation uses KL divergence on softened outputs (Hinton). With feature maps between
   teacher and student, use an MSE loss (FitNets). Across different architectures (ViT ↔ CNN) features cannot be
   matched directly; One-for-All KD projects features into logit space and distils there.
2. **Closest prior work: LAKD** (local learning + KD). To be treated as the **rival paper / baseline** to compare
   against. Limitations named in the meeting: homogeneous networks only, a single type of teacher supervision.
3. **Our angle.** Inside local learning, compare (a) heterogeneous teacher–student pairs and (b) several types of
   teacher supervision.
4. **How to start.** Build baselines first, compare later:
   - one teacher: pretrained weights (torchvision or similar);
   - a smaller student trained **end-to-end with backprop**, supervised by the teacher;
   - the student trained with **local learning**;
   - "you can choose whatever as baselines" — the goal is to establish them and see how they behave.

## Decisions
- LAKD is the paper to position against.
- Baselines must be ready for the next meeting; everything else builds on them.
- Next meeting: **Monday 7 Dec 2026**.

## Action items
| # | Item | Owner | Status (2 Dec) |
|---|------|-------|----------------|
| 1 | Baselines ready: pretrained teacher, student end-to-end (+KD), student local (+KD) | me | Code and configs ready and tested on CPU ([`docs/baselines.md`](../baselines.md)); **GPU runs still to do** |
| 2 | Read LAKD | me | Summary and critique in [`docs/related_work.md`](../related_work.md); still read the paper itself |
| 3 | Find other "local learning + KD" papers, list research gaps | me | First list and seven gaps in [`docs/related_work.md`](../related_work.md) |
| 4 | Implement what LAKD implements | me | Its core mechanism only (`configs/local_kd_lakd_sdm.yaml`); the rest is not specified in the paper |
| 5 | Create a repository and share it with the supervisor | me | Repository exists (public); **send the link / add as collaborator** |
| 6 | From 1 Dec: check that the cluster login still works, report if not | me | **To do** |
| 7 | Add the link to the KD overview article (neptune.ai) to the shared doc | supervisor | Pending |
| 8 | Message on Teams when something is finished or unclear | me | Ongoing |

## Checked against the papers (bring to the next meeting)
Three statements from the meeting do not match the papers. Evidence and quotes are in `docs/related_work.md`.

| Statement in the meeting | What the paper says |
|--------------------------|---------------------|
| "LAKD works only on ViTs, ViT to ViT." | **No.** LAKD uses CNNs only: ResNet, WRN and VGG pairs on CIFAR-10/100 and ImageNet. The words ViT / Transformer do not occur in the paper. |
| "LAKD uses one type of supervision, attention-based; not feature-based or logit-based." | **Partly.** Its loss has an attention term (taken from CAT-KD) **and** a feature term (squared-L2 between teacher and student feature maps). Every segment except the last is trained by the feature term alone. It has no logit term. |
| "LAKD uses only homogeneous networks." | **Yes**, and more strictly than said: only same-family pairs (ResNet→ResNet, WRN→WRN, VGG→VGG). |
| "One-for-All projects features into logit space and then uses KL divergence like standard KD." | **Partly.** Only the *student's* features are projected, by extra exit classifiers; the loss equals KD only for γ = 1 (reported optima on ImageNet are 1.1–1.5), and the student is still trained end-to-end. |
| "With feature maps it is better to use an MSE loss; that is what FitNets does." | **Partly.** FitNets does use MSE, through a learned regressor and as a pre-training stage. It never shows MSE is the best feature loss; in the CRD benchmark the MSE hint is below plain logit KD in 12 of 13 pairs. |

Consequence for the project: the heterogeneity gap is *wider* than assumed (LAKD has no ViT and no mixed pair at
all), and "different supervision types" must be framed as *logit-level and relational signals, with auxiliary
classifiers* — LAKD already combines feature and attention signals.

## Questions for the next meeting
1. "Block by block": simultaneous updates (all blocks every batch, as in DGL and, apparently, LAKD) or one block
   after another? The code supports both (`schedule`).
2. Should the comparison with LAKD use its benchmark (CIFAR-100, ResNet56→ResNet20 etc., CRD protocol), where its
   published numbers can be quoted, in addition to the pretrained-teacher baselines?
3. LAKD cannot be reproduced exactly (no code, loss weights and one operator not given). Is an "LAKD-style"
   re-implementation plus their published numbers acceptable as the rival baseline?
4. Does the teacher's forward pass count in the compute and memory comparison? (It dominates the step time.)
5. Number of local blocks: 4 now; the known degradation of local learning is much clearer at 8–16.
