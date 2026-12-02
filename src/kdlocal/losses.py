"""Distillation and local-learning losses, each traceable to its paper.

Every function works on one block. Teacher tensors are constants (the caller
passes tensors without grad); gradients flow to student tensors only.

    signal            function                 paper / reference implementation
    ----------------  -----------------------  ---------------------------------------------
    logits (KL)       soft_kd                  Hinton et al. 2015  / RepDistiller DistillKL
    logits (OFA)      ofa_loss                 Hao et al. 2023     / OFAKD distillers/ofa.py
    feature maps      hint_loss                Romero et al. 2015  / RepDistiller HintLoss
    attention maps    attention_transfer       Zagoruyko & Komodakis 2017 / RepDistiller AT
    relational        similarity_preserving    Tung & Mori 2019    / RepDistiller SP
    labels (no KD)    label_similarity_loss    Nøkland & Eidnes 2019 / anokland/local-loss
"""
import torch
import torch.nn.functional as F


def soft_kd(student_logits, teacher_logits, T: float = 4.0):
    """Hinton et al. 2015: KL(teacher_T || student_T) * T^2 (sum over classes, mean over the batch).

    Identical to RepDistiller's DistillKL.
    """
    return F.kl_div(F.log_softmax(student_logits / T, dim=1),
                    F.softmax(teacher_logits / T, dim=1),
                    reduction="batchmean") * T * T


def ofa_loss(student_logits, teacher_logits, target, gamma: float = 1.0, T: float = 1.0,
             variant: str = "code"):
    """OFA-KD (Hao et al., NeurIPS 2023): logit-space loss with an amplified target-class term.

    variant="code"   official repository (distillers/ofa.py): per-class weight
                     (pt + onehot)^gamma - onehot, i.e. (1 + pt)^gamma - 1 for the target class
                     and pt^gamma for the others.
    variant="paper"  Eq. (6): (1 + pt)^gamma for the target class, pt for the others. This form
                     already contains the hard-label cross-entropy; use it with kd.logit.weight=1.

    The two differ: the code drops the hard-label "1" at every exit (it adds one CE on the final
    head only) and also raises the non-target probabilities to the power gamma. With gamma = 1 the
    "code" variant is the soft cross-entropy -sum(pt * log ps) = KL(pt || ps) + H(pt), which has
    the same gradient as plain KD at T = 1. No T^2 factor, as in the official code (the paper has
    no temperature). Reported optima for gamma: 1.1-1.5 on ImageNet, 1.0 in the CIFAR-100 command.
    """
    if gamma < 1:
        raise ValueError(f"ofa gamma must be >= 1, got {gamma}")
    mask = F.one_hot(target, student_logits.size(1)).to(student_logits.dtype)
    log_ps = F.log_softmax(student_logits / T, dim=1)
    pt = F.softmax(teacher_logits / T, dim=1)
    if variant == "code":
        w = (pt + mask) ** gamma - mask
    elif variant == "paper":
        w = mask * (1 + pt) ** gamma + (1 - mask) * pt
    else:
        raise ValueError(f"unknown ofa variant '{variant}' (use 'code' or 'paper')")
    return -(w * log_ps).sum(dim=1).mean()


def align_spatial(a, b):
    """Average-pool the spatially larger map down to the smaller one's size (no-op if equal).

    Same rule as RepDistiller's AT loss. A project choice, not part of FitNets (which sizes its
    convolutional regressor to do this) nor of the AT paper (which interpolates attention maps).
    """
    if a.shape[-2:] == b.shape[-2:]:
        return a, b
    hw = (min(a.shape[-2], b.shape[-2]), min(a.shape[-1], b.shape[-1]))
    return F.adaptive_avg_pool2d(a, hw), F.adaptive_avg_pool2d(b, hw)


def hint_loss(student_proj, teacher_feat, scale: str = "raw"):
    """FitNets hint (Romero et al. 2015): MSE between the regressed student map and the teacher map.

    scale="raw"  plain mean-reduced MSE, as RepDistiller's HintLoss (nn.MSELoss). LAKD's per-segment
                 feature loss (its Eq. 5) is the same squared-L2 distance.
    scale="var"  the same MSE divided by the variance of the teacher map in the batch. The divisor is
                 a constant for the student, so the minimiser and the gradient direction are unchanged;
                 the value becomes the fraction of teacher variance left unexplained (1.0 for a constant
                 prediction), which makes one weight usable for every teacher layer and every teacher.
                 NOT part of FitNets: raw MSE differs by orders of magnitude between layers of an
                 ImageNet-pretrained teacher.

    Deviations from FitNets in both cases: the regressor is a 1x1 conv + BatchNorm (HintProjector),
    spatial mismatch is resolved by average pooling, and the hint is trained jointly with the other
    terms instead of in a separate first stage.
    """
    if student_proj.shape[1] != teacher_feat.shape[1]:
        raise ValueError(f"hint_loss needs equal channels, got student {student_proj.shape[1]} "
                         f"vs teacher {teacher_feat.shape[1]} (attach a HintProjector)")
    s, t = align_spatial(student_proj, teacher_feat)
    mse = F.mse_loss(s, t)
    if scale == "raw":
        return mse
    if scale == "var":
        return mse / t.var().clamp_min(1e-8)
    raise ValueError(f"unknown hint scale '{scale}' (use 'raw' or 'var')")


def attention_map(feat, p: int = 2):
    """Activation-based spatial attention (Zagoruyko & Komodakis 2017): mean_c |A_c|^p,
    vectorised and L2-normalised per sample -> (B, H*W). Discards sign and channel identity."""
    return F.normalize(feat.abs().pow(p).mean(dim=1).flatten(1), dim=1)


def attention_transfer(student_feat, teacher_feat, p: int = 2):
    """Attention transfer: squared distance between normalised attention maps (mean reduction).

    Matches RepDistiller's Attention.at_loss (weight 1000 belongs to this reduction). Needs no
    projector: the channel dimension is collapsed, so channel counts may differ.
    """
    s, t = align_spatial(student_feat, teacher_feat)
    return (attention_map(s, p) - attention_map(t, p)).pow(2).mean()


def similarity_preserving(student_feat, teacher_feat):
    """SP-KD (Tung & Mori 2019): ||G_t - G_s||_F^2 / b^2 with row-normalised b x b Gram matrices.

    Matches the paper and RepDistiller's Similarity exactly. Relational, so it needs no projector
    and works for any pair of feature shapes.
    """
    def gram(f):
        f = f.flatten(1)
        return F.normalize(f @ f.t(), dim=1)
    return (gram(student_feat) - gram(teacher_feat)).pow(2).mean()


def similarity_matrix(x):
    """Adjusted cosine similarity matrix (b x b) of Nøkland & Eidnes 2019 (official code).

    A 4-D input is first reduced to the standard deviation of every feature map.
    """
    if x.dim() == 4:
        if x.size(1) > 3 and x.size(2) > 1:
            x = x.flatten(2).std(dim=2)
        else:
            x = x.flatten(1)
    xc = x - x.mean(dim=1, keepdim=True)
    xn = xc / (1e-8 + xc.pow(2).sum(dim=1, keepdim=True).sqrt())
    return (xn @ xn.t()).clamp(-1, 1)


def label_similarity_loss(h_sim, y, num_classes: int):
    """Nøkland & Eidnes "sim" loss: MSE between the similarity matrix of the block's sim-head
    output and that of the one-hot labels. Uses labels only (no teacher)."""
    r_y = similarity_matrix(F.one_hot(y, num_classes).float())
    return F.mse_loss(similarity_matrix(h_sim), r_y)


_KD_DEFAULTS = {
    "logit": {"weight": 0.0, "loss": "kl", "temperature": 4.0, "blocks": "all",
              "ofa_gamma": 1.0, "ofa_variant": "code"},
    "hint": {"weight": 0.0, "scale": "raw"},
    "attention": {"weight": 0.0, "p": 2},
    "sp": {"weight": 0.0},
    "feature_map": {},
}
_LOCAL_DEFAULTS = {"sim_weight": 0.0, "heads": "all", "probes": True}


def _merged(defaults: dict, given, where: str) -> dict:
    """Defaults overlaid with `given`; unknown keys raise (catches typos and old key names)."""
    given = given or {}
    unknown = set(given) - set(defaults)
    if unknown:
        raise ValueError(f"unknown key(s) {sorted(unknown)} in '{where}'; allowed: {sorted(defaults)}")
    return {**defaults, **given}


class LocalKDLoss:
    """The loss of ONE block, assembled from the `kd` and `local` config sections.

        logit terms (when logit_terms=True)
            ce  = CE(aux logits, y)
            kd  = soft_kd | ofa_loss against the teacher's final logits     (block in kd.logit.blocks)
                  -> (1 - w) * ce + w * kd          (w = kd.logit.weight; w = 1: KD replaces the label loss)
            sim = Nøkland & Eidnes: (1 - beta) * [logit terms] + beta * sim  (beta = local.sim_weight)
        feature terms (block in kd.feature_map, teacher features given)
            hint = kd.hint.weight      * hint_loss(block.hint_proj(h), t_feat)
            at   = kd.attention.weight * attention_transfer(h, t_feat)
            sp   = kd.sp.weight        * similarity_preserving(h, t_feat)

    Which blocks get logit terms is decided by the training loop (e2e.heads / local.heads) through
    the `logit_terms` argument.
    """

    def __init__(self, kd_cfg, local_cfg, num_classes: int):
        kd = _merged(_KD_DEFAULTS, kd_cfg, "kd")
        logit = _merged(_KD_DEFAULTS["logit"], kd["logit"], "kd.logit")
        hint = _merged(_KD_DEFAULTS["hint"], kd["hint"], "kd.hint")
        att = _merged(_KD_DEFAULTS["attention"], kd["attention"], "kd.attention")
        sp = _merged(_KD_DEFAULTS["sp"], kd["sp"], "kd.sp")
        local = _merged(_LOCAL_DEFAULTS, local_cfg, "local")

        self.num_classes = num_classes
        self.logit_weight, self.logit_loss = float(logit["weight"]), logit["loss"]
        self.temperature = float(logit["temperature"])
        self.ofa_gamma, self.ofa_variant = float(logit["ofa_gamma"]), logit["ofa_variant"]
        self.logit_blocks = logit["blocks"]
        self.hint_weight, self.hint_scale = float(hint["weight"]), hint["scale"]
        self.at_weight, self.at_p = float(att["weight"]), att["p"]
        self.sp_weight = float(sp["weight"])
        self.feature_map = dict(kd["feature_map"] or {})
        self.sim_weight = float(local["sim_weight"])

        if self.logit_loss not in ("kl", "ofa"):
            raise ValueError(f"kd.logit.loss must be 'kl' or 'ofa', got '{self.logit_loss}'")
        if self.hint_scale not in ("raw", "var"):
            raise ValueError(f"kd.hint.scale must be 'raw' or 'var', got '{self.hint_scale}'")
        if self.ofa_variant not in ("code", "paper"):
            raise ValueError(f"kd.logit.ofa_variant must be 'code' or 'paper', got '{self.ofa_variant}'")
        if not 0 <= self.logit_weight <= 1:
            raise ValueError(f"kd.logit.weight must be in [0, 1], got {self.logit_weight}")
        if not 0 <= self.sim_weight <= 1:
            raise ValueError(f"local.sim_weight must be in [0, 1], got {self.sim_weight}")
        for name, w in (("hint", self.hint_weight), ("attention", self.at_weight), ("sp", self.sp_weight)):
            if w < 0:
                raise ValueError(f"kd.{name}.weight must be >= 0, got {w}")

    # ---- what the configuration needs -------------------------------------------------
    @property
    def uses_features(self) -> bool:
        return self.hint_weight > 0 or self.at_weight > 0 or self.sp_weight > 0

    @property
    def uses_teacher(self) -> bool:
        return self.logit_weight > 0 or self.uses_features

    @property
    def needs_projector(self) -> bool:
        return self.hint_weight > 0

    @property
    def needs_sim_head(self) -> bool:
        return self.sim_weight > 0

    # ---- validation -------------------------------------------------------------------
    def resolve(self, n_blocks: int) -> "LocalKDLoss":
        """Turn 'all' / 'last' / negative / string indices into block indices and validate them."""
        def block_index(i, what):
            i = int(i)
            if not -n_blocks <= i < n_blocks:
                raise ValueError(f"{what}: block index {i} out of range for {n_blocks} blocks")
            return i % n_blocks

        blocks = self.logit_blocks
        if blocks == "all":
            blocks = list(range(n_blocks))
        elif blocks == "last":
            blocks = [n_blocks - 1]
        elif isinstance(blocks, (list, tuple)):
            blocks = [block_index(b, "kd.logit.blocks") for b in blocks]
        else:
            raise ValueError(f"kd.logit.blocks must be 'all', 'last' or a list, got {blocks!r}")
        self.logit_blocks = sorted(set(blocks))

        fmap = {}
        for k, j in self.feature_map.items():
            if int(j) < 0:
                raise ValueError(f"kd.feature_map: teacher feature index must be >= 0, got {j}")
            fmap[block_index(k, "kd.feature_map")] = int(j)
        self.feature_map = fmap
        if self.uses_features and not fmap:
            raise ValueError("a feature weight (kd.hint / kd.attention / kd.sp) is > 0 but "
                             "kd.feature_map is empty")
        return self

    def validate_teacher(self, n_teacher_feats: int) -> None:
        """The feature map must point at features the teacher actually returns."""
        if not self.uses_features:
            return
        bad = {k: j for k, j in self.feature_map.items() if j >= n_teacher_feats}
        if bad:
            raise ValueError(f"kd.feature_map {bad} points outside the teacher's "
                             f"{n_teacher_feats} feature layer(s)")

    def has_feature_terms(self, k: int) -> bool:
        """True if block k receives at least one teacher feature term."""
        return self.uses_features and k in self.feature_map

    # ---- the loss ---------------------------------------------------------------------
    def __call__(self, k, block, h, logits, y, t_logits=None, t_feats=None, logit_terms=True):
        terms = {}
        if logit_terms:
            ce = F.cross_entropy(logits, y)
            w = self.logit_weight if (t_logits is not None and k in self.logit_blocks) else 0.0
            if w > 0:
                if self.logit_loss == "kl":
                    kd = soft_kd(logits, t_logits, self.temperature)
                else:
                    kd = ofa_loss(logits, t_logits, y, self.ofa_gamma, self.temperature, self.ofa_variant)
                terms["ce"], terms["kd"] = (1 - w) * ce, w * kd
            else:
                terms["ce"] = ce
            if self.sim_weight > 0:
                if block.sim_head is None:
                    raise RuntimeError(f"local.sim_weight > 0 but block {k} has no sim_head "
                                       "(call block.attach_sim_head() before building the optimizer)")
                beta = self.sim_weight
                terms = {name: (1 - beta) * v for name, v in terms.items()}
                terms["sim"] = beta * label_similarity_loss(block.sim_head(h), y, self.num_classes)
        if self.uses_features and t_feats is not None and k in self.feature_map:
            tf = t_feats[self.feature_map[k]]
            if self.hint_weight > 0:
                if block.hint_proj is None:
                    raise RuntimeError(f"kd.hint.weight > 0 but block {k} has no hint projector "
                                       "(call block.attach_hint_projector() before building the optimizer)")
                terms["hint"] = self.hint_weight * hint_loss(block.hint_proj(h), tf, self.hint_scale)
            if self.at_weight > 0:
                terms["at"] = self.at_weight * attention_transfer(h, tf, self.at_p)
            if self.sp_weight > 0:
                terms["sp"] = self.sp_weight * similarity_preserving(h, tf)
        if not terms:
            return h.sum() * 0, {}
        return sum(terms.values()), {name: v.detach() for name, v in terms.items()}
