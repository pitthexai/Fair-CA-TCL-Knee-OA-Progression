
import math
import torch
from torch import nn
from torch.nn import functional as F
from .ca_tcl_loss import CATCLLoss


class CASurvivalHead(nn.Module):

    def __init__(self, feature_dim, boundaries, initial_rate):
        super().__init__()
        if not math.isfinite(initial_rate) or initial_rate <= 0:
            raise ValueError('initial_rate must be positive and training-derived')
        self.risk = nn.Linear(feature_dim, 1, bias=False)
        nn.init.normal_(self.risk.weight, std=1e-4)
        self.log_rates = nn.Parameter(torch.full((len(boundaries)+1,), math.log(initial_rate)))

    def forward(self, features):
        return self.risk(features).squeeze(-1)


class CATCLV2Loss(CATCLLoss):

    def __init__(self, temperature=0.07, alpha=1., beta=1., temporal_tau=24.,
                 survival_weight=1., variant='full',
                 boundaries=(12., 24., 36., 48., 60., 72., 84., 96.),
                 mask_near_events=True):
        nn.Module.__init__(self)
        if variant not in ('ee_only', 'ee_order', 'full'):
            raise ValueError('Unknown v2 ablation')
        values = (temperature, alpha, beta, temporal_tau, survival_weight, *boundaries)
        if not all(math.isfinite(x) for x in values) or min(alpha, beta, survival_weight) < 0 or min(temperature, temporal_tau) <= 0:
            raise ValueError('Invalid v2 hyperparameters')
        if any(b <= a for a, b in zip((0., *boundaries), boundaries)):
            raise ValueError('Baseline boundaries must be positive and increasing')
        self.temperature, self.alpha, self.beta = temperature, alpha, beta
        self.temporal_tau, self.survival_weight = temporal_tau, survival_weight
        self.variant, self.mask_near_events = variant, mask_near_events
        self.register_buffer('boundaries', torch.tensor(boundaries, dtype=torch.float64))
        self.last_stats = {}

    def exposure(self, times):
        """Exposure in (0,b1], (b1,b2], ... (bK,infinity)."""
        ends = self.boundaries.to(times.device)
        starts = torch.cat((ends.new_zeros(1), ends))
        widths = torch.cat((torch.diff(starts), ends.new_full((1,), torch.inf)))
        return torch.minimum((times.double()[:, None] - starts).clamp_min(0), widths)

    def survival_nll(self, risks, times, events, log_rates):
        if log_rates.ndim != 1 or log_rates.numel() != self.boundaries.numel()+1 or not torch.isfinite(log_rates).all():
            raise ValueError('Invalid piecewise baseline log rates')
        exposure = self.exposure(times)
        # Float64 and log-sum-exp protect scale; no clipping of risk or exposure.
        log_exposure = exposure.clamp_min(torch.finfo(torch.float64).tiny).log()
        log_exposure = log_exposure.masked_fill(exposure == 0, -torch.inf)
        has_exposure = exposure.sum(1) > 0
        # Avoid undefined derivatives of logsumexp(-inf,...,-inf) at time zero.
        safe_exposure = torch.where(has_exposure[:, None], log_exposure, torch.zeros_like(log_exposure))
        log_h0 = torch.logsumexp(safe_exposure + log_rates.double(), dim=1)
        log_h0 = log_h0.masked_fill(~has_exposure, -torch.inf)
        cumulative = torch.exp(log_h0[:, None] + risks.double())
        bins = torch.bucketize(times.double().contiguous(), self.boundaries.to(times.device), right=False)
        log_hazard = log_rates.double()[bins, None] + risks.double()
        result = (cumulative - events[:, None] * log_hazard).mean()
        if not torch.isfinite(result):
            raise FloatingPointError('Nonfinite PH likelihood; inspect scores/gradients, do not clip predictions')
        return result

    def forward(self, features, labels=None, times=None, mask=None,
                risk_scores=None, log_rates=None):
        if mask is not None or labels is None or times is None:
            raise ValueError('Training outcomes required; external masks are unsupported')
        if features.ndim != 3 or features.shape[1] != 2 or features.shape[0] < 2 or not torch.isfinite(features).all():
            raise ValueError('Require at least two instances with two finite views')
        z = F.normalize(features.float() if features.dtype in (torch.float16, torch.bfloat16) else features, dim=-1)
        batch = z.shape[0]
        e = labels.reshape(-1).to(z.device)
        t = times.reshape(-1).to(device=z.device, dtype=torch.float64)
        if e.numel() != batch or t.numel() != batch or not ((e == 0) | (e == 1)).all() or not torch.isfinite(t).all() or (t < 0).any():
            raise ValueError('Invalid training metadata')
        e = e.bool()
        flat = torch.cat((z[:, 0], z[:, 1]), dim=0)
        ids = torch.arange(batch, device=z.device).repeat(2)
        eye = torch.eye(2*batch, dtype=torch.bool, device=z.device)
        same = ids[:, None] == ids[None, :]
        ev, tt = e.repeat(2), t.repeat(2)
        dt = (tt[:, None] - tt[None, :]).abs()
        ee = ev[:, None] & ev[None, :] & ~same
        logits = flat @ flat.T / self.temperature
        near = ee & (dt <= self.temporal_tau) if self.mask_near_events else torch.zeros_like(eye)
        target = (torch.arange(2*batch, device=z.device) + batch) % (2*batch)
        instance = F.cross_entropy(logits.masked_fill(eye | near, -torch.inf), target)

        zero = z.sum() * 0.
        temporal = zero
        event_views = torch.where(ev)[0]
        if e.sum() >= 2:
            # Conditional event-only contrast: no censored time appears here.
            sub_logits = logits[event_views][:, event_views]
            sub_eye = eye[event_views][:, event_views]
            sub_dt = dt[event_views][:, event_views]
            q_logits = (-sub_dt / self.temporal_tau).masked_fill(sub_eye, -torch.inf)
            q = torch.softmax(q_logits, dim=1).to(z.dtype).detach()
            logp = F.log_softmax(sub_logits.masked_fill(sub_eye, -torch.inf), dim=1)
            # Self-pairs have zero target mass; avoid 0 * -inf.
            temporal = -(q * logp.masked_fill(sub_eye, 0.)).sum(1).mean()

        comparable = e[:, None] & ~e[None, :] & (t[:, None] < t[None, :])
        ordering, likelihood = zero, zero
        needs_risk = ((self.variant != 'ee_only' and self.beta > 0 and comparable.any()) or
                      (self.variant == 'full' and self.survival_weight > 0))
        if needs_risk:
            if risk_scores is None or risk_scores.shape != (batch, 2) or not torch.isfinite(risk_scores).all():
                raise ValueError('V2 requires a differentiable risk score for EACH view')
            r = risk_scores.float() if risk_scores.dtype in (torch.float16, torch.bfloat16) else risk_scores
            if self.variant != 'ee_only' and self.beta > 0 and comparable.any():
                gaps = r[:, None, :, None] - r[None, :, None, :]
                pair_loss = F.softplus(-gaps).mean(dim=(2, 3))
                counts = comparable.sum(1)
                per_anchor = (pair_loss * comparable).sum(1) / counts.clamp_min(1)
                ordering = per_anchor[counts > 0].mean()
            if self.variant == 'full' and self.survival_weight > 0:
                if log_rates is None:
                    raise ValueError('Full v2 requires a trainable PH baseline')
                likelihood = self.survival_nll(r, t, e, log_rates)
        total = instance + self.alpha*temporal + self.beta*ordering + self.survival_weight*likelihood
        self.last_stats = {name: float(value.detach()) for name, value in
                           [('instance', instance), ('ee', temporal), ('ec', ordering), ('nll', likelihood)]}
        self.last_stats.update(events=int(e.sum()), ee_pairs=int(e.sum()*(e.sum()-1)),
                               ec_pairs=int(comparable.sum()), ec_anchors=int(comparable.any(1).sum()),
                               masked_instance_pairs=int(near.sum()))
        return total
