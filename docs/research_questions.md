# Research questions (draft — finalise in milestone 3)

Core hypothesis: greedy local learning loses accuracy as depth grows because
early blocks optimise a short-sighted local objective and discard information
later blocks need (Wang et al., InfoPro, ICLR 2021). A pretrained teacher can
provide a *globally informed* target at every block and close that gap without
end-to-end backprop.

| RQ | Question | Independent variable | Config knobs |
|----|----------|----------------------|--------------|
| RQ1 | **Where** to inject the teacher? | logits / features / both; which student blocks | `kd.logit_blocks`, `kd.hint_map` |
| RQ2 | **Which** KD signal works locally? | soft-label KD, FitNets hint, SP (relational), KD replacing CE | `kd.alpha` (1.0 = replace CE), `kd.beta`, `kd.gamma`, `kd.temperature` |
| RQ3 | Homogeneous vs **heterogeneous**? | teacher family vs student family (CNN<-CNN, CNN<-ViT) | `teacher.name`, `student.arch` |
| RQ4 | What does it **buy**? | gap to e2e student, peak memory, ms/step | logged automatically: `acc`, `acc_b*`, `peak_mem_mb`, `step_ms` |

## Baselines every result must be compared against
1. `e2e` student (same architecture, backprop) — upper bound.
2. `e2e` student + logit KD — the fair upper bound when KD is used.
3. `local` student (CE only) — lower bound / what we are trying to improve.
4. LAKD (Zhang et al. 2024) — closest prior work: attention-map KD, homogeneous only.

## Things to decide with the supervisor
- Dataset scope: CIFAR-10 only, or CIFAR-100 too (KD gains are usually larger on 100 classes)? Tiny-ImageNet?
- Number of blocks: 4 is the default; the InfoPro degradation is much clearer at 8–16 blocks.
- Schedule: simultaneous (DGL) vs sequential greedy — "block by block" in the brief may mean sequential.
- Does the teacher's forward pass count against the compute budget in RQ4? (It should — report both.)
- Seeds: at least 3 per configuration for anything that goes in the report.
