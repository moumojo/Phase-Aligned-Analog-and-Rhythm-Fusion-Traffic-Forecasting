"""PARF: Phase-Aligned Analog and Rhythm Fusion.

Temporal retrieval, shared Fourier rhythms, latent-route interaction, and
a gated forecast with residual correction. PATModel/PATLLM retain the
internal class names used by the training code; tensor keys are unchanged.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def fourier(phase, harmonics):
    """phase [...] in [0,1) -> [..., 2H] sin/cos features."""
    k = torch.arange(1, harmonics + 1, device=phase.device, dtype=phase.dtype)
    angle = 2 * math.pi * phase.unsqueeze(-1) * k
    return torch.cat((angle.sin(), angle.cos()), dim=-1)


def affine_fit(curve, target, ridge=1e-3):
    """Least-squares a, b with a*curve+b ~ target over the last axis."""
    c_mean = curve.mean(-1, keepdim=True)
    t_mean = target.mean(-1, keepdim=True)
    c0, t0 = curve - c_mean, target - t_mean
    a = (c0 * t0).sum(-1, keepdim=True) / ((c0 * c0).sum(-1, keepdim=True) + ridge)
    return a, t_mean - a * c_mean


class RhythmPrototypes(nn.Module):
    """Shared daily rhythm curves P_m(phase) and per-node soft assignment."""

    def __init__(self, num_prototypes, harmonics, history, hidden):
        super().__init__()
        self.harmonics = harmonics
        self.coef = nn.Parameter(torch.randn(num_prototypes, 2 * harmonics) * 0.1)
        self.assign = nn.Sequential(
            nn.Linear(2 * history + 4 * harmonics, hidden), nn.GELU(),
            nn.Linear(hidden, num_prototypes))

    def curves(self, phase):
        """phase [B, S] -> prototype values [B, M, S]."""
        return torch.einsum('bsf,mf->bms', fourier(phase, self.harmonics), self.coef)

    def forward(self, recent, analog_ctx, phase):
        def standardize(x):
            return (x - x.mean(-1, keepdim=True)) / (x.std(-1, keepdim=True) + 1e-3)
        shape = torch.cat((standardize(recent), standardize(analog_ctx)), dim=-1)
        phase_feat = torch.cat((fourier(phase[:, :1], self.harmonics),
                                fourier(phase[:, -1:], self.harmonics)), dim=-1)
        phase_feat = phase_feat.expand(-1, recent.size(1), -1)
        mix = torch.softmax(self.assign(torch.cat((shape, phase_feat), dim=-1)), dim=-1)
        curve = torch.einsum('bnm,bms->bns', mix, self.curves(phase))  # [B,N,L+1]
        a, b = affine_fit(curve[..., :-1], recent)
        return a * curve + b, mix  # fitted window + target forecast, mixture


class SpaceTimeAnalog(nn.Module):
    """Soft retrieval over the space-time memory of one sensor.

    Temporal candidates (same phase, previous days) keep the original
    level-correction.  With spatial=True, upstream candidates x_j(t-d-L..t-d-1)
    are affine-mapped to today's window and compete in the same softmax.
    """

    def __init__(self, num_days, history, spatial=False, neighbours=8, lags=3, level_shift=True):
        super().__init__()
        self.level_shift = level_shift  # False (ablation): use the retrieved values V as they are
        self.log_tau = nn.Parameter(torch.tensor(-4.0))
        self.day_bias = nn.Parameter(torch.zeros(num_days))
        self.step_logits = nn.Parameter(torch.linspace(-1.0, 1.0, history))
        self.spatial, self.history, self.lags = spatial, history, lags
        if spatial:
            self.space_log_tau = nn.Parameter(torch.tensor(-4.0))
            # neighbours are ranked by training correlation; one bias per (rank, lag)
            self.space_bias = nn.Parameter(torch.full((neighbours, lags), -2.0))

    def forward(self, recent, ctx, nxt, day_mask, nbr=None):
        # recent [B,N,L], ctx [B,N,K,L], nxt [B,N,K,W], day_mask [B,K], nbr [B,N,M,L+D]
        step_w = torch.softmax(self.step_logits, dim=0)
        dist = ((recent.unsqueeze(2) - ctx) ** 2 * step_w).sum(-1)  # [B,N,K]
        scores = -dist / self.log_tau.exp() + self.day_bias
        scores = scores.masked_fill(~day_mask.unsqueeze(1), -1e4)
        valid = day_mask.any(-1).view(-1, 1, 1).to(recent.dtype)
        weights = torch.softmax(scores, dim=-1) * valid
        corrected = (nxt + (recent[..., -1:].unsqueeze(2) - ctx[..., -1:])  # level-corrected
                     if self.level_shift else nxt)
        fallback = 1.0 - valid
        analog = (weights.unsqueeze(-1) * corrected).sum(2) + fallback * recent[..., -1:]  # [B,N,W]
        analog_ctx = (weights.unsqueeze(-1) * ctx).sum(2) + fallback * recent  # [B,N,L]
        raw = (weights.unsqueeze(-1) * nxt).sum(2)
        centre = analog[..., analog.size(-1) // 2]
        if not self.spatial:
            return analog, raw, analog_ctx, weights, centre, centre, torch.zeros_like(centre)

        L, D = self.history, self.lags
        # segment of sensor j ending d steps before t, and the value d-1 steps before t
        seg = torch.stack([nbr[..., D - d:D - d + L] for d in range(1, D + 1)], dim=3)  # [B,N,M,D,L]
        follow = torch.stack([nbr[..., D - d + L] for d in range(1, D + 1)], dim=3)    # [B,N,M,D]
        a = affine_fit(seg, recent[:, :, None, None, :])[0].clamp(0.0, 3.0)  # non-negative coupling
        b = recent[:, :, None, None, :].mean(-1, keepdim=True) - a * seg.mean(-1, keepdim=True)
        misfit = ((a * seg + b - recent[:, :, None, None, :]) ** 2 * step_w).sum(-1)  # [B,N,M,D]
        space_pred = (a.squeeze(-1) * follow + b.squeeze(-1))                      # [B,N,M,D]
        space_scores = -misfit / self.space_log_tau.exp() + self.space_bias
        b_, n_ = recent.shape[:2]
        joint = torch.softmax(torch.cat((scores, space_scores.reshape(b_, n_, -1)), -1), -1)
        k = scores.size(-1)
        time_w, space_w = joint[..., :k], joint[..., k:]
        time_centre = (time_w * corrected[..., corrected.size(-1) // 2]).sum(-1)
        space_centre = (space_w * space_pred.reshape(b_, n_, -1)).sum(-1)
        share = space_w.sum(-1)
        joint_centre = time_centre + space_centre + fallback.squeeze(-1) * (1 - share) * recent[..., -1]
        space_only = space_centre / share.clamp_min(1e-6)
        return analog, raw, analog_ctx, weights, joint_centre, space_only, share


class RouteTransport(nn.Module):
    """Low-rank cross-node exchange: nodes write to R routes, then read back."""

    def __init__(self, hidden, routes, heads=4, dropout=0.1):
        super().__init__()
        self.heads, self.head_dim = heads, hidden // heads
        self.routes = nn.Parameter(torch.randn(heads, routes, self.head_dim) * 0.02)
        self.write_k = nn.Linear(hidden, hidden)
        self.write_v = nn.Linear(hidden, hidden)
        self.read_q = nn.Linear(hidden, hidden)
        self.out = nn.Linear(hidden, hidden)
        self.norm = nn.LayerNorm(hidden)
        self.ffn = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, 2 * hidden),
                                 nn.GELU(), nn.Linear(2 * hidden, hidden))
        self.dropout = nn.Dropout(dropout)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def split(self, x):
        b, n, _ = x.shape
        return x.view(b, n, self.heads, self.head_dim).transpose(1, 2)  # [B,H,N,D]

    def forward(self, h):
        x = self.norm(h)
        scale = self.head_dim ** -0.5
        k, v, q = self.split(self.write_k(x)), self.split(self.write_v(x)), self.split(self.read_q(x))
        write = torch.softmax(torch.einsum('bhnd,hrd->bhrn', k, self.routes) * scale, dim=-1)
        route_state = torch.einsum('bhrn,bhnd->bhrd', write, v)
        read = torch.softmax(torch.einsum('bhnd,hrd->bhnr', q, self.routes) * scale, dim=-1)
        msg = torch.einsum('bhnr,bhrd->bhnd', read, route_state).transpose(1, 2).reshape(h.shape)
        h = h + self.dropout(self.out(msg))
        return h + self.dropout(self.ffn(h))


class PATModel(nn.Module):
    """Space-time analogs + rhythm prototypes, residual network with latent routes.

    Ablation switches: use_analogs / use_prototypes / use_transport / use_phase
    (use_analogs=False and use_phase=False: only the 12 recent steps).
    """

    def __init__(self, num_days=7, history=12, window=5, hidden=128, routes=16, layers=2,
                 prototypes=32, harmonics=8, dropout=0.1, use_prototypes=True,
                 use_analogs=True, use_transport=True, use_phase=True, neighbours=0,
                 neighbour_read='retrieve', use_level_shift=True):
        super().__init__()
        # neighbour_read (test switch): 'retrieve' = space-time analog candidates;
        # 'input' = the last 3 steps of the selected sensors are read directly.
        self.neighbour_read = neighbour_read
        self.use_phase = use_phase
        self.use_prototypes = use_prototypes and use_phase
        self.use_analogs, self.use_transport = use_analogs, use_transport
        self.spatial = neighbours > 0
        self.history, self.window, self.harmonics = history, window, harmonics
        retrieve = self.spatial and neighbour_read == 'retrieve'
        self.analog = SpaceTimeAnalog(num_days, history, retrieve, max(neighbours, 1),
                                      level_shift=use_level_shift)
        self.prototypes = RhythmPrototypes(prototypes, harmonics, history, hidden)
        features = (2 * history + 2 * window + history + history + 1 + num_days + 4 * harmonics
                    + (2 if retrieve else 0) + (3 * neighbours if self.spatial and not retrieve else 0))
        self.encoder = nn.Sequential(nn.Linear(features, hidden), nn.GELU(), nn.Linear(hidden, hidden))
        self.blocks = nn.ModuleList(RouteTransport(hidden, routes, dropout=dropout) for _ in range(layers))
        self.head = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, hidden),
                                  nn.GELU(), nn.Linear(hidden, 2))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def encode(self, batch):
        """Shared state h [B,N,H] and the memory forecasts (analog centre, rhythm)."""
        recent, phase = batch['recent'], batch['phase']
        n = recent.size(1)
        analog, raw, analog_ctx, weights, centre, space_centre, share = self.analog(
            recent, batch['ctx'], batch['nxt'], batch['day_mask'],
            batch.get('nbr') if self.neighbour_read == 'retrieve' else None)
        if not self.use_analogs:
            analog = recent[..., -1:].expand_as(analog)
            raw, analog_ctx = torch.zeros_like(raw), recent
            weights = torch.zeros_like(weights)
            centre = space_centre = recent[..., -1]
            share = torch.zeros_like(centre)
        prior, mix = self.prototypes(recent, analog_ctx, phase)
        if not self.use_prototypes:
            prior = torch.zeros_like(prior)
        diff = torch.diff(recent, dim=-1, prepend=recent[..., :1])
        phase_feat = torch.cat((fourier(phase[:, -1:], self.harmonics),
                                fourier(phase[:, :1], self.harmonics)), dim=-1)
        if not self.use_phase:
            phase_feat = torch.zeros_like(phase_feat)
        parts = [recent, diff, analog, raw, analog_ctx, prior, weights, phase_feat.expand(-1, n, -1)]
        if self.spatial and self.neighbour_read == 'retrieve':
            parts += [space_centre.unsqueeze(-1), share.unsqueeze(-1)]
        elif self.spatial:
            nbr = batch['nbr'][..., -3:]                       # x_j(t-3..t-1), [B,N,M,3]
            parts += [nbr.reshape(*nbr.shape[:2], -1)]
        h = self.encoder(torch.cat(parts, dim=-1))
        proto = prior[..., -1] if self.use_prototypes else centre
        self.last_prior, self.last_centre, self.last_share = prior, centre, share.detach()
        self.last_mix, self.last_weights = mix.detach(), weights.detach()
        return h, centre, proto

    def run_blocks(self, h):
        for block in self.blocks:
            h = block(h) if self.use_transport else h + block.ffn(h)
        return h

    def forward(self, batch):
        h, centre, proto = self.encode(batch)
        gate_logit, residual = self.head(self.run_blocks(h)).unbind(-1)
        gate = torch.sigmoid(gate_logit)
        self.last_gate = gate.detach()
        return gate * centre + (1 - gate) * proto + residual


class PATLLM(nn.Module):
    """PAT with an LLM dynamics forecaster, fused by calibrated reliability.

    Three forecasts of the same value: LLM dynamics (LLM-UTP network on the
    last 12 steps), space-time analog, rhythm prototype.  Each is trained on
    its own loss.  A reliability head (which sees the shared state but cannot
    change it) predicts each forecaster's conditional log-precision s_k by the
    Gaussian likelihood of its own error; the forecasts are combined with
    softmax(s), the minimum-variance weights for independent estimates.
    """

    def __init__(self, gpt_path, llm_lr_scale=0.1, llm_random_init=False, **pat_kwargs):
        super().__init__()
        from .llm_dynamics import LLMDynamics
        self.pat = PATModel(**pat_kwargs)
        self.utp = LLMDynamics(gpt_path, random_init=llm_random_init)
        hidden = self.pat.head[1].in_features
        self.state_proj = nn.Sequential(nn.LayerNorm(768), nn.Linear(768, hidden))
        self.router = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, hidden),
                                    nn.GELU(), nn.Linear(hidden, 1))  # residual
        nn.init.zeros_(self.router[-1].weight)
        nn.init.zeros_(self.router[-1].bias)
        self.reliability = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, hidden),
                                         nn.GELU(), nn.Linear(hidden, 3))
        nn.init.zeros_(self.reliability[-1].weight)
        nn.init.constant_(self.reliability[-1].bias, 8.0)  # ~ error std 0.02 in Min-Max units
        self.llm_lr_scale = llm_lr_scale

    def param_groups(self, lr):
        """The pretrained LLM part learns slower."""
        llm = {id(p) for p in self.utp.parameters()}
        return [{'params': list(self.utp.parameters()), 'lr': lr * self.llm_lr_scale},
                {'params': [p for p in self.parameters() if id(p) not in llm], 'lr': lr}]

    def forward(self, batch):
        state, dyn = self.utp(batch['recent'])
        h, centre, proto = self.pat.encode(batch)
        h = self.pat.run_blocks(h + self.state_proj(state))
        sources = torch.stack((dyn, centre, proto), dim=-1)  # [B,N,3]
        log_precision = self.reliability(h.detach()).clamp(-5.0, 20.0)
        weight = torch.softmax(log_precision, dim=-1)
        self.last_sources, self.last_log_precision = sources, log_precision
        self.last_route = weight.detach()
        return (weight.detach() * sources).sum(-1) + self.router(h).squeeze(-1)
