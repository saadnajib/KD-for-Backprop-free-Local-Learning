# Related work

Seed papers from the project brief. Tick when read; add notes and
citation-search follow-ups underneath each.

## Local learning
- [ ] Nøkland & Eidnes — *Training Neural Networks with Local Error Signals* (ICML 2019). **Student baseline**: gradient-isolated blocks, aux classifier each.
- [ ] Belilovsky, Eickenberg & Oyallon — *Decoupled Greedy Learning of CNNs* (ICML 2020). `schedule: simultaneous` implements this.
- [ ] Gong et al. — *MonoForward* (arXiv 2026).
- [ ] Hinton — *The Forward-Forward Algorithm* (arXiv 2022). Contrastive local losses.
- [ ] Sun et al. — *DeeperForward: Enhanced Forward-Forward Training for Deeper and Better Performance*.
- [ ] Wang et al. — *Revisiting Locally Supervised Learning* (InfoPro, ICLR 2021). Why accuracy drops with more blocks; motivates the teacher.

## Knowledge distillation
- [ ] Hinton, Vinyals & Dean — *Distilling the Knowledge in a Neural Network* (2015). `losses.soft_kd`.
- [ ] Romero et al. — *FitNets: Hints for Thin Deep Nets* (ICLR 2015). `losses.hint_loss`.
- [ ] Hao et al. — *One-for-All: KD across Heterogeneous Architectures* (OFA, NeurIPS 2023). Project into logit space for CNN/ViT/MLP.
- [ ] (added) Tung & Mori — *Similarity-Preserving KD* (ICCV 2019). `losses.similarity_preserving`; shape-agnostic, good for RQ3.

## Local learning + KD
- [ ] Zhang et al. — *LAKD: Activation Mapping Distillation Based on Local Learning* (arXiv 2024). **Closest prior work.** Limitation: one KD type (attention), homogeneous only. Our positioning: multiple KD signals + heterogeneous teachers + cost analysis.

## Citation-search queue
<!-- papers found by forward/backward citation search from the seeds -->
