
import torch
from torch import nn
from torch.nn import functional as F

class CATCLLoss(nn.Module):
    def __init__(self, temperature=0.07, alpha=1.1, beta=0.7, variant='full',
                 ranking_weight=0.1, censored_weight=0.1, censor_tau=24.):
        super().__init__()
        if variant not in ('ee_only','ee_order','full'): raise ValueError(variant)
        import math
        if not all(math.isfinite(x) for x in (temperature, alpha, beta, ranking_weight, censored_weight, censor_tau)) or temperature <= 0 or censor_tau <= 0 or not alpha >= beta >= 0 or min(ranking_weight,censored_weight) < 0: raise ValueError('Require finite parameters, alpha >= beta >= 0 and positive temperature/tau')
        self.temperature=temperature;self.alpha=alpha;self.beta=beta
        self.variant=variant;self.ranking_weight=ranking_weight
        self.censored_weight=censored_weight;self.censor_tau=censor_tau

    def instance_loss(self, features):
        """Outcome-free validation surrogate; no validation temporal weights."""
        if features.ndim != 3 or features.shape[0] < 2 or features.shape[1] != 2 or not torch.isfinite(features).all():
            raise ValueError('Validation needs finite two-view features and at least two instances')
        z = F.normalize(features.float() if features.dtype in (torch.float16, torch.bfloat16) else features, dim=-1)
        batch = z.shape[0]
        flat = torch.cat((z[:, 0], z[:, 1]), dim=0)
        logits = flat @ flat.T / self.temperature
        eye = torch.eye(2*batch, dtype=torch.bool, device=z.device)
        target = (torch.arange(2*batch, device=z.device) + batch) % (2*batch)
        return F.cross_entropy(logits.masked_fill(eye, -torch.inf), target)

    def forward(self, features, labels=None, times=None, mask=None, risk_scores=None):
        if labels is None or times is None: raise ValueError('Event indicators and observed times required')
        if mask is not None: raise ValueError('Custom masks are not supported by CA-TCL')
        if features.ndim != 3 or features.shape[0] == 0 or not torch.isfinite(features).all(): raise ValueError('Expected finite nonempty [batch, views, dimensions] features')
        B,V,D=features.shape
        if V!=2: raise ValueError('Exactly two augmented views required')
        # Accumulate similarities in float32 when callers supply half precision.
        z=F.normalize(features.float() if features.dtype in (torch.float16, torch.bfloat16) else features,dim=-1)
        raw_e=labels.reshape(-1).to(z.device)
        if not ((raw_e == 0) | (raw_e == 1)).all(): raise ValueError('Events must be binary')
        e=raw_e.bool();t=times.reshape(-1).to(device=z.device,dtype=torch.float32)
        if e.numel()!=B or t.numel()!=B or not torch.isfinite(t).all() or (t<0).any(): raise ValueError('Invalid metadata')
        flat=torch.cat((z[:,0],z[:,1]),dim=0)
        ids=torch.arange(B,device=z.device).repeat(2)
        n=2*B
        same=ids[:,None]==ids[None,:]
        eye=torch.eye(n,device=z.device,dtype=torch.bool)
        ev=e.repeat(2);tt=t.repeat(2)
        ee=ev[:,None]&ev[None,:]&(~same)
        dt=(tt[:,None]-tt[None,:]).abs()
        # Positive weights decay with observed event-time separation.
        ee_w=self.beta+(self.alpha-self.beta)*torch.exp(-dt/self.censor_tau)
        w=(same&(~eye)).float()+ee.float()*ee_w
        logits=flat@flat.T/self.temperature
        logits=logits-logits.max(dim=1,keepdim=True).values.detach()
        logits=logits.masked_fill(eye,-1e9)
        logp=logits-torch.logsumexp(logits,dim=1,keepdim=True)
        loss=(-(w*logp).sum(dim=1)/w.sum(dim=1).clamp_min(1e-8)).mean()
        if self.variant=='ee_only':return loss
        event_idx=torch.where(e)[0];censor_idx=torch.where(~e)[0]
        if self.ranking_weight > 0 and event_idx.numel() and censor_idx.numel():
            comparable=t[event_idx,None]<t[censor_idx][None,:]
            if comparable.any():
                if risk_scores is None:raise ValueError('A trained risk head is mandatory for comparable EC pairs')
                r=risk_scores.reshape(-1)
                if r.numel()!=B or not torch.isfinite(r).all():raise ValueError('Invalid risk scores')
                gap=r[event_idx,None]-r[censor_idx][None,:]
                loss=loss+self.ranking_weight*F.softplus(-gap[comparable]).mean()
        if self.variant=='ee_order':return loss
        # Full-only term: two-view invariance for each censored observation.
        # Exposure-based bounded weight is a heuristic reliability choice, NOT
        # a claim that longer censoring implies smaller latent risk.
        if censor_idx.numel() and self.censored_weight>0:
            c=t[censor_idx]
            weight=(c/(c+self.censor_tau)).detach()
            d=1-(z[censor_idx,0]*z[censor_idx,1]).sum(dim=1)
            loss=loss+self.censored_weight*(weight*d).sum()/weight.sum().clamp_min(1e-8)
        return loss
