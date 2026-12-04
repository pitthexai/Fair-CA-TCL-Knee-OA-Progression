import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch import Tensor
from torch.autograd import Variable
from .utils import pad_col

print("LOSS FILE:", __file__)

class CoxLoss(nn.Module):

    def __init__(self):
        super(CoxLoss, self).__init__()
    
    def forward(self, hazard_pred, survtime, censor):
        theta = hazard_pred.reshape(-1)
        t = survtime.reshape(-1).to(theta.device)
        e = censor.reshape(-1).to(theta.device)
        if not (theta.numel() == t.numel() == e.numel()) or not theta.numel():
            raise ValueError('Cox inputs must have equal nonzero lengths')
        if not torch.isfinite(theta).all() or not torch.isfinite(t).all() or (t < 0).any() or not ((e == 0) | (e == 1)).all():
            raise ValueError('Invalid Cox scores, times, or event indicators')
        # Breslow ties: every tied event uses the same inclusive risk set.
        risk_set = t[None, :] >= t[:, None]
        log_denom = torch.logsumexp(theta[None, :].expand(theta.numel(), -1).masked_fill(~risk_set, -torch.inf), dim=1)
        # Preserve the historical per-observation normalization for all methods.
        return -((theta - log_denom) * e).mean()



class DeepHitSingleLoss(nn.Module):

    def __init__(self, alpha=0.5, sigma=0.1, reduction='mean', device='cuda'):
        super(DeepHitSingleLoss, self).__init__()

        self.alpha = alpha
        self.sigma = sigma
        self.reduction = reduction
        self.device = device

    def _pair_rank_mat(self, mat, idx_durations, events, dtype='float32'):
        n = len(idx_durations)
        for i in range(n):
            dur_i = idx_durations[i]
            ev_i = events[i]
            if ev_i == 0:
                continue
            for j in range(n):
                dur_j = idx_durations[j]
                ev_j = events[j]
                if (dur_i < dur_j) or ((dur_i == dur_j) and (ev_j == 0)):
                    mat[i, j] = 1
        return mat

    def pair_rank_mat(self, idx_durations, events, dtype='float32'):

        idx_durations = idx_durations.reshape(-1)
        events = events.reshape(-1)
        n = len(idx_durations)
        mat = np.zeros((n, n), dtype=dtype)
        mat = self._pair_rank_mat(mat, idx_durations, events, dtype)
        return mat  

    def _reduction(self, loss: Tensor, reduction: str = 'mean') -> Tensor:
        if reduction == 'none':
            return loss
        elif reduction == 'mean':
            return loss.mean()
        elif reduction == 'sum':
            return loss.sum()
        raise ValueError(f"`reduction` = {reduction} is not valid. Use 'none', 'mean' or 'sum'.")

    def _diff_cdf_at_time_i(self, pmf: Tensor, y: Tensor) -> Tensor:

        n = pmf.shape[0]
        ones = torch.ones((n, 1), device=pmf.device)
        r = pmf.cumsum(1).matmul(y.transpose(0, 1))
        diag_r = r.diag().view(1, -1)
        r = ones.matmul(diag_r) - r
        return r.transpose(0, 1)

    def nll_pmf(self, phi: Tensor, idx_durations: Tensor, events: Tensor, reduction: str = 'mean',
            epsilon: float = 1e-7) -> Tensor:

        if phi.shape[1] <= idx_durations.max():
            raise ValueError(f"Network output `phi` is too small for `idx_durations`."+
                            f" Need at least `phi.shape[1] = {idx_durations.max().item()+1}`,"+
                            f" but got `phi.shape[1] = {phi.shape[1]}`")
        if events.dtype is torch.bool:
            events = events.float()
        events = events.view(-1)
        idx_durations = idx_durations.view(-1, 1)
        phi = pad_col(phi)
        gamma = phi.max(1)[0]
        cumsum = phi.sub(gamma.view(-1, 1)).exp().cumsum(1)
        sum_ = cumsum[:, -1]
        part1 = phi.gather(1, idx_durations).view(-1).sub(gamma).mul(events)
        part2 = - sum_.relu().add(epsilon).log()
        part3 = sum_.sub(cumsum.gather(1, idx_durations).view(-1)).relu().add(epsilon).log().mul(1. - events)
        loss = - part1.add(part2).add(part3)
        return self._reduction(loss, reduction)

    def _rank_loss_deephit(self, pmf: Tensor, y: Tensor, rank_mat: Tensor, sigma: float,
                        reduction: str = 'mean') -> Tensor:

        r = self._diff_cdf_at_time_i(pmf, y)
        loss = rank_mat * torch.exp(-r/sigma)
        loss = loss.mean(1, keepdim=True)
        return self._reduction(loss, reduction)

    def rank_loss_deephit_single(self, phi: Tensor, idx_durations: Tensor, events: Tensor, rank_mat: Tensor,
                             sigma: Tensor, reduction: str = 'mean') -> Tensor:

        idx_durations = idx_durations.view(-1, 1)

        pmf = pad_col(phi).softmax(1)
        y = torch.zeros_like(pmf).scatter(1, idx_durations, 1.) 
        rank_loss = self._rank_loss_deephit(pmf, y, rank_mat, sigma, reduction)
        return rank_loss


    def forward(self, phi: Tensor, idx_durations: Tensor, events: Tensor) -> Tensor:

            idx_durations = [t / 6 for t in idx_durations] 
            idx_durations = torch.tensor(idx_durations).type(torch.int64).to(self.device)
            rank_mat = torch.tensor(self.pair_rank_mat(idx_durations, events)).to(self.device)

            nll = self.nll_pmf(phi, idx_durations, events, self.reduction)
            rank_loss = self.rank_loss_deephit_single(phi, idx_durations, events, rank_mat, self.sigma,
                                                self.reduction)
            return self.alpha * nll + (1. - self.alpha) * rank_loss

class SupConLoss(nn.Module):

    def __init__(self, temperature=0.07, contrast_mode='all',
                 base_temperature=0.07):
        super(SupConLoss, self).__init__()
        self.temperature = temperature
        self.contrast_mode = contrast_mode
        self.base_temperature = base_temperature

    def forward(self, features, labels=None, mask=None):

        device = (torch.device('cuda')
                  if features.is_cuda
                  else torch.device('cpu'))

        if len(features.shape) < 3:
            raise ValueError('`features` needs to be [bsz, n_views, ...],'
                             'at least 3 dimensions are required')
        if len(features.shape) > 3:
            features = features.view(features.shape[0], features.shape[1], -1)

        batch_size = features.shape[0]
        if labels is not None and mask is not None:
            raise ValueError('Cannot define both `labels` and `mask`')
        elif labels is None and mask is None:
            mask = torch.eye(batch_size, dtype=torch.float32).to(device)
        elif labels is not None:
            labels = labels.contiguous().view(-1, 1)
            if labels.shape[0] != batch_size:
                raise ValueError('Num of labels does not match num of features')
            mask = torch.eq(labels, labels.T).float().to(device)
        else:
            mask = mask.float().to(device)

        contrast_count = features.shape[1]
        contrast_feature = torch.cat(torch.unbind(features, dim=1), dim=0)
        if self.contrast_mode == 'one':
            anchor_feature = features[:, 0]
            anchor_count = 1
        elif self.contrast_mode == 'all':
            anchor_feature = contrast_feature
            anchor_count = contrast_count
        else:
            raise ValueError('Unknown mode: {}'.format(self.contrast_mode))


        anchor_dot_contrast = torch.div(
            torch.matmul(anchor_feature, contrast_feature.T),
            self.temperature)

        logits_max, _ = torch.max(anchor_dot_contrast, dim=1, keepdim=True)
        logits = anchor_dot_contrast - logits_max.detach()


        mask = mask.repeat(anchor_count, contrast_count)
        logits_mask = torch.scatter(
            torch.ones_like(mask),
            1,
            torch.arange(batch_size * anchor_count).view(-1, 1).to(device),
            0
        )
        mask = mask * logits_mask


        exp_logits = torch.exp(logits) * logits_mask
        

        denom = exp_logits.sum(1, keepdim=True)
        denom = torch.clamp(denom, min=1e-12)
        log_prob = logits - torch.log(denom)


        mask_pos_pairs = mask.sum(1)
        mask_pos_pairs = torch.where(mask_pos_pairs < 1e-6, 1, mask_pos_pairs)
        mean_log_prob_pos = (mask * log_prob).sum(1) / mask_pos_pairs

        
        loss = - (self.temperature / self.base_temperature) * mean_log_prob_pos
        loss = loss.view(anchor_count, batch_size).mean()

        return loss

class RegularizedCoxLoss(nn.Module):

    def __init__(self, alpha=1, beta=0.5, temperature=0.07, contrast_mode='all', do_supcon=False):
        super(RegularizedCoxLoss, self).__init__()

        self.alpha = alpha
        self.beta = beta
        self.coxloss = CoxLoss()
        self.reg = SupConLoss(temperature=temperature, contrast_mode=contrast_mode)
        self.do_supcon = do_supcon
    
    def forward(self, pred, t, e, features, mask=None):

        if type(pred) is tuple:
            hazard = pred[0]  
            cox = self.coxloss(hazard, t, e)
        elif type(pred) is torch.Tensor:
            cox = self.coxloss(pred, t, e) 
        else: 
            raise TypeError(f'Expected pred to be of type torch.Tensor or Tuple of tensors, got {type(pred)}')


        if not self.do_supcon: e = None

        reg = self.reg(features, labels=e, mask=mask)
        return self.alpha*cox + self.beta*reg

class TESSL_Loss(nn.Module):

    def __init__(self, temperature=0.07, contrast_mode='all',
                 base_temperature=0.07, alpha=1, beta=0.5, compare_time_with_self=False):
        super(TESSL_Loss, self).__init__()
        self.temperature = temperature
        self.contrast_mode = contrast_mode
        self.base_temperature = base_temperature
        self.alpha = alpha
        self.beta = beta
        self.compare_time_with_self = compare_time_with_self

    def forward(self, features, labels=None, mask=None, times=None):

        device = (torch.device('cuda')
                  if features.is_cuda
                  else torch.device('cpu'))

        if len(features.shape) < 3:
            raise ValueError('`features` needs to be [bsz, n_views, ...],'
                             'at least 3 dimensions are required')
        if len(features.shape) > 3:
            features = features.view(features.shape[0], features.shape[1], -1)

        batch_size = features.shape[0]
        if labels is not None and mask is not None:
            raise ValueError('Cannot define both `labels` and `mask`')
        elif times is not None and labels is None:
            raise ValueError('Cannot define "times" without defining "labels"')
        elif labels is None and mask is None:
            mask = torch.eye(batch_size, dtype=torch.float32).to(device)
        elif labels is not None:
            labels = labels.contiguous().view(-1, 1)
            if labels.shape[0] != batch_size:
                raise ValueError('Num of labels does not match num of features')
            mask = torch.eq(labels, labels.T).float().to(device)
        else:
            mask = mask.float().to(device)

        if times is not None:

            a = times.tile((batch_size, 1))
            b = times.contiguous().view(-1, 1).tile(1, batch_size)
            deltas = torch.abs(a - b)

            inverted_mask = ((~torch.eq(labels, labels.T)).float())
            if self.compare_time_with_self:
                _min = torch.min(deltas + inverted_mask*1e10)
                _max = torch.max(deltas - inverted_mask*1e10)
            else:
                eye = torch.eye(batch_size).to(device)
                _mask = (inverted_mask + eye)*1e10
                _min = torch.min(deltas*mask + _mask)
                _max = torch.max(deltas*mask - _mask)



            den = (_min - _max)
            eps = torch.tensor(1e-8, device=device, dtype=den.dtype)

            if torch.abs(den) < eps:
                
                all_weights = torch.ones_like(deltas, device=device, dtype=deltas.dtype)
            else:
                m = (self.alpha - self.beta) / den
                b0 = (((self.beta - self.alpha) / den) * _min) + self.alpha
                all_weights = (m * deltas) + b0

            all_weights = torch.clamp(all_weights, min=0.0)   
            

            mask = all_weights * mask

        contrast_count = features.shape[1]
        contrast_feature = torch.cat(torch.unbind(features, dim=1), dim=0)
        if self.contrast_mode == 'one':
            anchor_feature = features[:, 0]
            anchor_count = 1
        elif self.contrast_mode == 'all':
            anchor_feature = contrast_feature
            anchor_count = contrast_count
        else:
            raise ValueError('Unknown mode: {}'.format(self.contrast_mode))

     
        anchor_dot_contrast = torch.div(
            torch.matmul(anchor_feature, contrast_feature.T),
            self.temperature)

        logits_max, _ = torch.max(anchor_dot_contrast, dim=1, keepdim=True)
        logits = anchor_dot_contrast - logits_max.detach()


        mask = mask.repeat(anchor_count, contrast_count)
        

        logits_mask = torch.scatter(
            torch.ones_like(mask),
            1,
            torch.arange(batch_size * anchor_count).view(-1, 1).to(device),
            0
        )
        mask = mask * logits_mask
        log_prob_mask = logits_mask

        if times is not None:
            unmasked_weights = all_weights.repeat(anchor_count, contrast_count)
            log_prob_mask = unmasked_weights * logits_mask 

       
        exp_logits = torch.exp(logits) * log_prob_mask
  

        denom = exp_logits.sum(1, keepdim=True)
        denom = torch.clamp(denom, min=1e-12)
        log_prob = logits - torch.log(denom)

        mask_pos_pairs = (mask != 0).float().sum(1)
        mask_pos_pairs = torch.where(mask_pos_pairs < 1e-6, 1, mask_pos_pairs)
        mean_log_prob_pos = (mask * log_prob).sum(1) / mask_pos_pairs


        loss = - (self.temperature / self.base_temperature) * mean_log_prob_pos
        loss = loss.view(anchor_count, batch_size).mean()

        return loss
