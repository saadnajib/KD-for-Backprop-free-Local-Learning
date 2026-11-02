"""Local KD signals (RQ2). All functions are per-block and differentiable
w.r.t. student tensors only; teacher tensors are expected to be detached."""
import torch
import torch.nn.functional as F


def soft_kd(student_logits, teacher_logits, T: float = 4.0):
    """Hinton et al. 2015: KL(teacher_T || student_T) * T^2."""
    return F.kl_div(F.log_softmax(student_logits / T, dim=1),
                    F.softmax(teacher_logits / T, dim=1),
                    reduction="batchmean") * T * T


def hint_loss(student_proj, teacher_feat, normalize: bool = True):
    """FitNets (Romero et al. 2015) hint regression.

    With `normalize=True` both maps are L2-normalised per sample, which makes
    the loss scale independent of teacher depth/architecture (useful when
    mixing CNN and ViT teachers).
    """
    if normalize:
        s = F.normalize(student_proj.flatten(1), dim=1)
        t = F.normalize(teacher_feat.flatten(1), dim=1)
        return (s - t).pow(2).sum(1).mean()
    return F.mse_loss(student_proj, teacher_feat)


def similarity_preserving(student_feat, teacher_feat):
    """Tung & Mori 2019 (SP-KD): match batch-wise similarity (Gram) matrices.

    Relational, so it needs NO projector and works across architectures
    with mismatched channel/spatial shapes.
    """
    def gram(f):
        f = f.flatten(1)
        return F.normalize(f @ f.t(), dim=1)
    return (gram(student_feat) - gram(teacher_feat)).pow(2).mean()


class LocalKDLoss:
    """Combines the local losses for ONE block.

        L_k = (1 - alpha) * CE(aux_k, y)
              + alpha     * KD(aux_k, teacher_logits)        if k in logit_blocks
              + beta      * Hint(proj_k(h_k), t_feat[j])     if k in hint_map
              + gamma     * SP(h_k, t_feat[j])               if k in hint_map

    `alpha=1` gives "KD as a replacement for the local label loss".
    If a block receives no logit-KD, it falls back to plain CE.
    """

    def __init__(self, cfg: dict):
        self.alpha = cfg.get("alpha", 0.0)
        self.T = cfg.get("temperature", 4.0)
        self.beta = cfg.get("beta", 0.0)
        self.gamma = cfg.get("gamma", 0.0)
        self.normalize = cfg.get("hint_normalize", True)
        self.logit_blocks = cfg.get("logit_blocks", [])
        # student block index -> teacher feature index
        self.hint_map = {int(k): int(v) for k, v in (cfg.get("hint_map") or {}).items()}

    def resolve(self, n_blocks: int):
        if self.logit_blocks == "all":
            self.logit_blocks = list(range(n_blocks))
        elif self.logit_blocks == "last":
            self.logit_blocks = [n_blocks - 1]
        self.logit_blocks = [b % n_blocks for b in self.logit_blocks]
        self.hint_map = {k % n_blocks: v for k, v in self.hint_map.items()}
        return self

    def __call__(self, k, block, h, logits, y, t_logits=None, t_feats=None):
        parts = {}
        use_kd = t_logits is not None and k in self.logit_blocks and self.alpha > 0
        ce = F.cross_entropy(logits, y)
        if use_kd:
            parts["ce"] = (1 - self.alpha) * ce
            parts["kd"] = self.alpha * soft_kd(logits, t_logits, self.T)
        else:
            parts["ce"] = ce
        if t_feats is not None and k in self.hint_map:
            tf = t_feats[self.hint_map[k]]
            if self.beta > 0 and block.hint_proj is not None:
                parts["hint"] = self.beta * hint_loss(block.hint_proj(h), tf, self.normalize)
            if self.gamma > 0:
                parts["sp"] = self.gamma * similarity_preserving(h, tf)
        # detached tensors, not .item(): avoids a GPU sync per block inside the timed step
        return sum(parts.values()), {n: v.detach() for n, v in parts.items()}
