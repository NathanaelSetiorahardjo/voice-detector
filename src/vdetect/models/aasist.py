"""E2: XLS-R 300M front-end + AASIST back-end (Tak et al., Odyssey 2022).

Port of the SSL model in github.com/TakHemlata/SSL_Anti-spoofing (model.py), with two changes
that keep it inside our pipeline:
  - The SSL front-end is Hugging Face `transformers` Wav2Vec2Model (facebook/wav2vec2-xls-r-300m)
    instead of fairseq, which does not install on current Python. Same weights, last-layer output
    (after the final layer norm), as fairseq's `features_only=True` output.
  - One logit (higher = spoof, our score convention) instead of two-class softmax output.

Shapes for a 4 s window (64,000 samples): XLS-R -> (B, 199, 1024) -> Linear -> (B, 199, 128)
-> as an image (B, 1, 128, 199) -> max-pool 3x3 -> (B, 1, 42, 66) -> 6 residual blocks
-> (B, 64, 42, 66) -> spectral graph (42 nodes) + temporal graph (66 nodes) -> heterogeneous
graph attention -> 1 logit. 42 = 128 // 3 is fixed by the projection, so any window length works.

Mixed precision: use torch.autocast, never model.half(). LayerNorm/softmax must stay in fp32
(the Whisper fp16 crash, docs/DECISIONS.md 2026-12-02); autocast does that, .half() does not.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

XLSR_300M = "facebook/wav2vec2-xls-r-300m"


# ------------------------------------------------------------------ AASIST graph modules

def _xavier(*size) -> nn.Parameter:
    p = nn.Parameter(torch.empty(*size))
    nn.init.xavier_normal_(p)
    return p


def _bn_last_dim(bn: nn.BatchNorm1d, x: torch.Tensor) -> torch.Tensor:
    s = x.shape
    return bn(x.reshape(-1, s[-1])).reshape(s)


def _pairwise(x: torch.Tensor) -> torch.Tensor:
    """(B, N, D) -> (B, N, N, D) with element [i, j] = x_i * x_j."""
    n = x.size(1)
    x = x.unsqueeze(2).expand(-1, -1, n, -1)
    return x * x.transpose(1, 2)


class GraphAttentionLayer(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, temperature: float = 1.0):
        super().__init__()
        self.att_proj = nn.Linear(in_dim, out_dim)
        self.att_weight = _xavier(out_dim, 1)
        self.proj_with_att = nn.Linear(in_dim, out_dim)
        self.proj_without_att = nn.Linear(in_dim, out_dim)
        self.bn = nn.BatchNorm1d(out_dim)
        self.input_drop = nn.Dropout(0.2)
        self.act = nn.SELU()
        self.temp = temperature

    def forward(self, x):
        x = self.input_drop(x)
        att = torch.tanh(self.att_proj(_pairwise(x)))
        att = F.softmax(torch.matmul(att, self.att_weight) / self.temp, dim=-2)
        x = self.proj_with_att(torch.matmul(att.squeeze(-1), x)) + self.proj_without_att(x)
        return self.act(_bn_last_dim(self.bn, x))


class HtrgGraphAttentionLayer(nn.Module):
    """Heterogeneous graph attention over temporal (type 1) and spectral (type 2) nodes plus a
    stack (master) node."""

    def __init__(self, in_dim: int, out_dim: int, temperature: float = 1.0):
        super().__init__()
        self.proj_type1 = nn.Linear(in_dim, in_dim)
        self.proj_type2 = nn.Linear(in_dim, in_dim)
        self.att_proj = nn.Linear(in_dim, out_dim)
        self.att_projM = nn.Linear(in_dim, out_dim)
        self.att_weight11 = _xavier(out_dim, 1)
        self.att_weight22 = _xavier(out_dim, 1)
        self.att_weight12 = _xavier(out_dim, 1)
        self.att_weightM = _xavier(out_dim, 1)
        self.proj_with_att = nn.Linear(in_dim, out_dim)
        self.proj_without_att = nn.Linear(in_dim, out_dim)
        self.proj_with_attM = nn.Linear(in_dim, out_dim)
        self.proj_without_attM = nn.Linear(in_dim, out_dim)
        self.bn = nn.BatchNorm1d(out_dim)
        self.input_drop = nn.Dropout(0.2)
        self.act = nn.SELU()
        self.temp = temperature

    def forward(self, x1, x2, master=None):
        n1, n2 = x1.size(1), x2.size(1)
        x = torch.cat([self.proj_type1(x1), self.proj_type2(x2)], dim=1)
        if master is None:
            master = x.mean(dim=1, keepdim=True)
        x = self.input_drop(x)
        att = self._att_map(x, n1)
        master = self._update_master(x, master)
        x = self.proj_with_att(torch.matmul(att.squeeze(-1), x)) + self.proj_without_att(x)
        x = self.act(_bn_last_dim(self.bn, x))
        return x.narrow(1, 0, n1), x.narrow(1, n1, n2), master

    def _att_map(self, x, n1):
        a = torch.tanh(self.att_proj(_pairwise(x)))
        # same-type blocks use their own weight, both cross-type blocks share att_weight12
        top = torch.cat([a[:, :n1, :n1] @ self.att_weight11, a[:, :n1, n1:] @ self.att_weight12], 2)
        bot = torch.cat([a[:, n1:, :n1] @ self.att_weight12, a[:, n1:, n1:] @ self.att_weight22], 2)
        return F.softmax(torch.cat([top, bot], 1) / self.temp, dim=-2)

    def _update_master(self, x, master):
        att = torch.tanh(self.att_projM(x * master))
        att = F.softmax(torch.matmul(att, self.att_weightM) / self.temp, dim=-2)
        return (self.proj_with_attM(torch.matmul(att.squeeze(-1).unsqueeze(1), x))
                + self.proj_without_attM(master))


class GraphPool(nn.Module):
    """Keep the top-k fraction of nodes by a learned sigmoid score (scores also gate the nodes)."""

    def __init__(self, k: float, in_dim: int, p: float):
        super().__init__()
        self.k = k
        self.proj = nn.Linear(in_dim, 1)
        self.drop = nn.Dropout(p) if p > 0 else nn.Identity()

    def forward(self, h):
        scores = torch.sigmoid(self.proj(self.drop(h)))
        n = max(int(h.size(1) * self.k), 1)
        _, idx = torch.topk(scores, n, dim=1)
        return torch.gather(h * scores, 1, idx.expand(-1, -1, h.size(2)))


class ResidualBlock(nn.Module):
    """RawNet2-style 2-D residual block of the SSL AASIST (no max-pool, unlike plain AASIST)."""

    def __init__(self, c_in: int, c_out: int, first: bool = False):
        super().__init__()
        self.first = first
        if not first:
            self.bn1 = nn.BatchNorm2d(c_in)
        self.conv1 = nn.Conv2d(c_in, c_out, (2, 3), padding=(1, 1))
        self.bn2 = nn.BatchNorm2d(c_out)
        self.conv2 = nn.Conv2d(c_out, c_out, (2, 3), padding=(0, 1))
        self.conv_downsample = nn.Conv2d(c_in, c_out, (1, 3), padding=(0, 1)) if c_in != c_out else None
        self.selu = nn.SELU()

    def forward(self, x):
        # The reference applies conv1 to the block INPUT, so the bn1/SELU pre-activation is
        # computed but unused. Kept as is: E2 must match the published model, and its weights
        # (bn1 included) stay loadable from the reference implementation's state-dict layout.
        out = self.conv2(self.selu(self.bn2(self.conv1(x))))
        identity = self.conv_downsample(x) if self.conv_downsample is not None else x
        return out + identity


class AASISTBackend(nn.Module):
    """AASIST on a (B, frames, feat_dim) sequence of SSL features -> (B,) logits."""

    def __init__(self, feat_dim: int, proj_dim: int = 128,
                 filts=((1, 32), (32, 32), (32, 64), (64, 64), (64, 64), (64, 64)),
                 gat_dims=(64, 32), pool_ratios=(0.5, 0.5, 0.5, 0.5),
                 temperatures=(2.0, 2.0, 100.0, 100.0)):
        super().__init__()
        self.LL = nn.Linear(feat_dim, proj_dim)
        self.first_bn = nn.BatchNorm2d(1)
        self.selu = nn.SELU()
        self.encoder = nn.Sequential(*[ResidualBlock(a, b, first=i == 0)
                                       for i, (a, b) in enumerate(filts)])
        c = filts[-1][1]
        self.first_bn1 = nn.BatchNorm2d(c)
        self.attention = nn.Sequential(nn.Conv2d(c, 128, 1), nn.SELU(), nn.BatchNorm2d(128),
                                       nn.Conv2d(128, c, 1))
        self.n_freq = proj_dim // 3
        self.pos_S = nn.Parameter(torch.randn(1, self.n_freq, c))
        self.master1 = nn.Parameter(torch.randn(1, 1, gat_dims[0]))
        self.master2 = nn.Parameter(torch.randn(1, 1, gat_dims[0]))
        g0, g1 = gat_dims
        self.GAT_layer_S = GraphAttentionLayer(c, g0, temperatures[0])
        self.GAT_layer_T = GraphAttentionLayer(c, g0, temperatures[1])
        self.HtrgGAT_layer_ST11 = HtrgGraphAttentionLayer(g0, g1, temperatures[2])
        self.HtrgGAT_layer_ST12 = HtrgGraphAttentionLayer(g1, g1, temperatures[2])
        self.HtrgGAT_layer_ST21 = HtrgGraphAttentionLayer(g0, g1, temperatures[2])
        self.HtrgGAT_layer_ST22 = HtrgGraphAttentionLayer(g1, g1, temperatures[2])
        self.pool_S = GraphPool(pool_ratios[0], g0, 0.3)
        self.pool_T = GraphPool(pool_ratios[1], g0, 0.3)
        self.pool_hS1 = GraphPool(pool_ratios[2], g1, 0.3)
        self.pool_hT1 = GraphPool(pool_ratios[2], g1, 0.3)
        self.pool_hS2 = GraphPool(pool_ratios[2], g1, 0.3)
        self.pool_hT2 = GraphPool(pool_ratios[2], g1, 0.3)
        self.drop = nn.Dropout(0.5)
        self.drop_way = nn.Dropout(0.2)
        self.out_layer = nn.Linear(5 * g1, 1)

    def _branch(self, out_T, out_S, master, l1, l2, pool_S, pool_T):
        t, s, m = l1(out_T, out_S, master=master)
        s, t = pool_S(s), pool_T(t)
        t_aug, s_aug, m_aug = l2(t, s, master=m)
        return t + t_aug, s + s_aug, m + m_aug

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        x = self.LL(feats).transpose(1, 2).unsqueeze(1)            # (B, 1, proj, frames)
        x = self.selu(self.first_bn(F.max_pool2d(x, (3, 3))))      # (B, 1, proj//3, frames//3)
        x = self.selu(self.first_bn1(self.encoder(x)))             # (B, C, F, T)
        w = self.attention(x)
        e_S = torch.sum(x * F.softmax(w, dim=-1), dim=-1).transpose(1, 2) + self.pos_S
        out_S = self.pool_S(self.GAT_layer_S(e_S))                 # spectral graph
        e_T = torch.sum(x * F.softmax(w, dim=-2), dim=-2).transpose(1, 2)
        out_T = self.pool_T(self.GAT_layer_T(e_T))                 # temporal graph
        t1, s1, m1 = self._branch(out_T, out_S, self.master1, self.HtrgGAT_layer_ST11,
                                  self.HtrgGAT_layer_ST12, self.pool_hS1, self.pool_hT1)
        t2, s2, m2 = self._branch(out_T, out_S, self.master2, self.HtrgGAT_layer_ST21,
                                  self.HtrgGAT_layer_ST22, self.pool_hS2, self.pool_hT2)
        d = self.drop_way
        out_T = torch.max(d(t1), d(t2))
        out_S = torch.max(d(s1), d(s2))
        master = torch.max(d(m1), d(m2))
        hidden = torch.cat([out_T.abs().amax(1), out_T.mean(1), out_S.abs().amax(1),
                            out_S.mean(1), master.squeeze(1).expand(out_T.size(0), -1)], dim=1)
        return self.out_layer(self.drop(hidden)).squeeze(-1)


# ------------------------------------------------------------------ XLS-R front-end + full model

def build_ssl_config(name: str = XLSR_300M, ssl_config: dict | None = None):
    """Wav2Vec2Config for the front-end. Training-time overrides: no SpecAugment masking (the
    reference calls fairseq with mask=False) and no LayerDrop (every layer every step, so the
    graph is the same at train and test time)."""
    from transformers import Wav2Vec2Config
    cfg = Wav2Vec2Config(**ssl_config) if ssl_config else Wav2Vec2Config.from_pretrained(name)
    cfg.apply_spec_augment = False
    cfg.mask_time_prob = 0.0
    cfg.mask_feature_prob = 0.0
    cfg.layerdrop = 0.0
    return cfg


class XLSRAASIST(nn.Module):
    """Raw 16 kHz waveform windows (B, n_samples) -> (B,) logits, higher = spoof.

    ssl: Hugging Face model id of the front-end. pretrained: load its weights (False when the
    weights come from our own checkpoint right after, e.g. in score.py). ssl_config: build a
    RANDOM front-end from this dict instead (tests, dry run; never for real results).
    normalize_input: zero-mean / unit-variance per window, as XLS-R saw in pre-training (its
    Hugging Face feature extractor has do_normalize=True); it also makes the score independent
    of input gain. freeze_feature_encoder: keep the CNN waveform encoder fixed (saves memory and
    time; the reference fine-tunes everything, so default False).

    T4 variant (E2-frozen, configs/e2f_xlsr_aasist_frozen_t4.yaml): freeze_ssl keeps the whole
    XLS-R fixed (eval mode, no gradients) and trains only AASIST; ssl_layers keeps the first N
    transformer layers (lower/middle SSL layers carry most of the spoofing cue, El Kheir et al.,
    NAACL Findings 2025, arXiv 2502.03559), which also halves the front-end compute at N = 12.
    A frozen model's state_dict holds only the trainable part (a few MB, not 1.2 GB); loading
    takes the fixed XLS-R weights from Hugging Face, so build it with pretrained=True.
    """

    def __init__(self, ssl: str = XLSR_300M, pretrained: bool = True, ssl_config: dict | None = None,
                 normalize_input: bool = True, freeze_feature_encoder: bool = False,
                 gradient_checkpointing: bool = False, proj_dim: int = 128,
                 freeze_ssl: bool = False, ssl_layers: int | None = None):
        super().__init__()
        from transformers import Wav2Vec2Model
        cfg = build_ssl_config(ssl, ssl_config)
        if ssl_layers:
            if not 1 <= int(ssl_layers) <= cfg.num_hidden_layers:
                raise ValueError(f"ssl_layers must be 1..{cfg.num_hidden_layers}, got {ssl_layers}")
            cfg.num_hidden_layers = int(ssl_layers)  # later layers' weights are simply not loaded
        if pretrained and not ssl_config:
            self.ssl = Wav2Vec2Model.from_pretrained(ssl, config=cfg)
            self.ssl.float()  # fp32 master weights whatever dtype a transformers version loads
        else:
            self.ssl = Wav2Vec2Model(cfg)
        if freeze_feature_encoder:
            self.ssl.freeze_feature_encoder()
        self.freeze_ssl = bool(freeze_ssl)
        if self.freeze_ssl:
            self.ssl.requires_grad_(False)
            self.ssl.eval()
        elif gradient_checkpointing:
            self.ssl.gradient_checkpointing_enable()
        self.normalize_input = normalize_input
        self.backend = AASISTBackend(cfg.hidden_size, proj_dim=proj_dim)

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze_ssl:
            self.ssl.eval()  # frozen front-end: no dropout, same features at train and test time
        return self

    def features(self, wav: torch.Tensor) -> torch.Tensor:
        if self.normalize_input:
            wav = wav.float()
            wav = (wav - wav.mean(-1, keepdim=True)) / torch.sqrt(wav.var(-1, keepdim=True) + 1e-7)
        if self.freeze_ssl:
            with torch.no_grad():
                h = self.ssl(wav).last_hidden_state
            return h.float()  # AASIST gets fp32 features; autocast re-casts its matmuls
        return self.ssl(wav).last_hidden_state                       # (B, frames, hidden)

    def state_dict(self, *args, **kwargs):
        sd = super().state_dict(*args, **kwargs)
        if self.freeze_ssl:  # fixed XLS-R weights come from Hugging Face, not our checkpoint
            prefix = kwargs.get("prefix", "")
            for k in [k for k in sd if k.startswith(prefix + "ssl.")]:
                del sd[k]
        return sd

    def load_state_dict(self, state_dict, strict: bool = True, assign: bool = False):
        if not self.freeze_ssl:
            return super().load_state_dict(state_dict, strict=strict, assign=assign)
        res = super().load_state_dict(state_dict, strict=False, assign=assign)
        missing = [k for k in res.missing_keys if not k.startswith("ssl.")]
        if strict and (missing or res.unexpected_keys):
            raise RuntimeError(f"checkpoint does not match the frozen model: missing {missing[:5]}, "
                               f"unexpected {res.unexpected_keys[:5]}")
        return res

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        return self.backend(self.features(wav))
