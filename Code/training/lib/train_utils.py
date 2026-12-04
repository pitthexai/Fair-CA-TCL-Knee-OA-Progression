import torch
import numpy as np
import pandas as pd
from tqdm import tqdm
from datasets.augmentations2d import BatchedAugment2D
from lib.Loss import CoxLoss, DeepHitSingleLoss


def _downstream_loss(loss_fn, hazard, proj, t, e, features):
    if isinstance(hazard, (tuple, list)):
        hazard = hazard[0]
    if isinstance(loss_fn, (CoxLoss, DeepHitSingleLoss)):
        return loss_fn(hazard, t, e)
    return loss_fn((hazard, proj), t, e, features)


def _accumulation_divisor(batch_idx, batches, accum_iter):
    if accum_iter < 1:
        raise ValueError('accum_iter must be positive')
    start = (batch_idx // accum_iter) * accum_iter
    return min(accum_iter, batches - start)


def _validation_views(augmenter, img, batch_idx):
    # CPU augmentation RNG is restored, so validation cannot alter training RNG.
    # Fixed independent views make the consistency term observable at selection.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(2027 + batch_idx)
        return augmenter(img, mode='train'), augmenter(img, mode='train')


def _step_schedulers(lr_scheduler, warmup_scheduler, warmup_period):
    if warmup_scheduler is None:
        if lr_scheduler is not None:
            lr_scheduler.step()
    else:
        with warmup_scheduler.dampening():
            if lr_scheduler is not None and warmup_scheduler.last_step + 1 >= warmup_period:
                lr_scheduler.step()

print("TRAIN_UTILS FILE:", __file__)


try:
    from sksurv.metrics import concordance_index_censored
    HAS_SKSURV = True
except Exception:
    HAS_SKSURV = False
    concordance_index_censored = None

try:
    from pycox.evaluation import EvalSurv
    HAS_PYCOX = True
except Exception:
    HAS_PYCOX = False
    EvalSurv = None

try:
    from lib.utils import get_survival_curves_deephit
    HAS_DEEPHIT_UTILS = True
except Exception:
    HAS_DEEPHIT_UTILS = False
    get_survival_curves_deephit = None



class IdentityAugment:
    def __call__(self, x, mode="train"):
        return x



def _parse_batch(batch):
    if not isinstance(batch, (list, tuple)):
        raise ValueError("Batch is not a tuple/list.")

    if len(batch) == 4:
        img, label, e, t = batch
        extra = {}
    elif len(batch) == 5:
        img, label, e, t, extra = batch
        if extra is None:
            extra = {}
    else:
        raise ValueError(f"Unexpected batch length: {len(batch)}. Expected 4 or 5.")

 
    if not isinstance(extra, dict):
        if isinstance(extra, (list, tuple)) and len(extra) > 0 and isinstance(extra[0], dict):
            keys = extra[0].keys()
            extra = {
                k: torch.tensor([d.get(k, float("nan")) for d in extra], dtype=torch.float32)
                for k in keys
            }
        else:
            extra = {"extra": extra}

    return img, label, e, t, extra




def _fix_input_shape(x: torch.Tensor) -> torch.Tensor:

    if not torch.is_tensor(x):
        return x

    return x


def _to_5d_if_4d(x: torch.Tensor) -> torch.Tensor:
 
    if not torch.is_tensor(x):
        return x

    if x.dim() == 4:
        return x.unsqueeze(2)

    if x.dim() == 5:
        if x.size(0) == 1 and x.size(2) == 1 and x.size(1) > 1:
            x = x.permute(1, 0, 2, 3, 4).contiguous()
        return x

    return x


def update_optim_deepsurv(optim, epoch, lr_decay):

    cur_lr = optim.param_groups[0]["lr"]
    new_lr = cur_lr / (1 + (epoch * lr_decay))
    optim.param_groups[0]["lr"] = new_lr




def train_step(
    model,
    dataloader,
    optim,
    loss_fn,
    lr_scheduler,
    accum_iter=1,
    warmup_scheduler=None,
    warmup_period=1000,
    device="cuda",
    force_5d=False,   
):
    model.train()
    running_loss = 0.0
    augmenter = BatchedAugment2D(image_size=224, use_hflip=True)
    lrs = []

    optim.zero_grad()

    for batch_idx, batch in enumerate(tqdm(dataloader)):
        img, label, e, t, extra = _parse_batch(batch)

        img = augmenter(img, mode="train").to(device)

        if force_5d:
            img = _to_5d_if_4d(img)

        if torch.is_tensor(e):
            e = e.to(device)
        if torch.is_tensor(t):
            t = t.to(device)

 

        hazard = model(img, return_type="hazard_ratio", extra=extra)
        features = model(img, return_type="features", extra=extra)
        proj = model(img, return_type="proj", extra=extra)   

        pred = (hazard, proj)                 
        loss = _downstream_loss(loss_fn, hazard, proj, t, e, features)
        running_loss += float(loss.item())

        loss = loss / _accumulation_divisor(batch_idx, len(dataloader), accum_iter)
        loss.backward()



        if (batch_idx + 1) % max(1, accum_iter) == 0 or (batch_idx + 1) == len(dataloader):
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)  # Add
            optim.step()
            optim.zero_grad()

        if (batch_idx + 1) % max(1, accum_iter) == 0 or (batch_idx + 1) == len(dataloader):
            _step_schedulers(lr_scheduler, warmup_scheduler, warmup_period)

        for pg in optim.param_groups:
            lrs.append(pg.get("lr", 0.0))


    return running_loss / max(1, len(dataloader)), lrs


def test_step(
    model,
    dataloader,
    loss_fn,
    device,
    evaluation="none",  
    return_surv=False,
    force_5d=False,      
):
    model.eval()
    running_loss = 0.0
    predictions = []
    events = []
    times = []


    augmenter = BatchedAugment2D(image_size=224, use_hflip=False)
    with torch.no_grad():


        printed = False

        for batch in tqdm(dataloader):
            img, label, e, t, extra = _parse_batch(batch)

            if (not printed) and isinstance(extra, dict):
                for k in ["baseline_kl", "age", "sex_male", "bmi"]:
                    if k in extra and torch.is_tensor(extra[k]):
                        b = extra[k].float()
                        print(f"[DEBUG] {k} stats | mean:", b.mean().item(), "min:", b.min().item(), "max:", b.max().item())
                printed = True

            if torch.is_tensor(e):
                events += e.detach().cpu().tolist()
            if torch.is_tensor(t):
                times += t.detach().cpu().tolist()

            img = augmenter(img, mode="eval").to(device)

            if force_5d:
                img = _to_5d_if_4d(img)

            if torch.is_tensor(e):
                e = e.to(device)
            if torch.is_tensor(t):
                t = t.to(device)

            
            out = model(img, return_type="hazard_ratio", extra=extra)

            if isinstance(out, (tuple, list)) and len(out) == 2:
                hazard = out[0]
            else:
                hazard = out

            predictions += hazard.detach().cpu().view(-1).tolist()


            proj = model(img, return_type="proj", extra=extra)
            features = proj.unsqueeze(1).repeat(1, 2, 1)

            pred = (hazard, proj)
            loss = _downstream_loss(loss_fn, hazard, proj, t, e, features)
            running_loss += float(loss.item())





    avg_loss = running_loss / max(1, len(dataloader))

    if evaluation == "none":
        return avg_loss, float("nan"), float("nan")

    if evaluation == "sksurv":
        if not HAS_SKSURV:
            print("[WARN] sksurv not installed -> returning NaN metrics.")
            return avg_loss, float("nan"), float("nan")
        

        pred = np.array(predictions, dtype=float)          # add
        if not np.isfinite(pred).all():
            print("[WARN] NaN/Inf in predictions -> skip C-index this epoch")
            return avg_loss, float("nan"), -1.0

        C, _, _, _, _ = concordance_index_censored(
            np.array(events, dtype=bool),
            np.array(times, dtype=float),
            pred,
        )



        #C, _, _, _, _ = concordance_index_censored(
         #   np.array(events, dtype=bool),
          #  np.array(times, dtype=float),
           # np.array(predictions, dtype=float),
        #)
        ibs = -1
        return avg_loss, float(C), float(ibs)

    if evaluation == "pycox":
        if (not HAS_PYCOX) or (not HAS_DEEPHIT_UTILS):
            print("[WARN] pycox or deephit utils not available -> returning NaN metrics.")
            return avg_loss, float("nan"), float("nan")

        surv = get_survival_curves_deephit(torch.tensor(predictions))
        time_range = np.arange(0, 66, 6)
        ev = EvalSurv(pd.DataFrame(surv.T, time_range), np.array(times), np.array(events), censor_surv="km")

        C = ev.concordance_td("antolini")
        ibs = ev.integrated_brier_score(time_range)

        if return_surv:
            return avg_loss, float(C), float(ibs), surv, events, times
        return avg_loss, float(C), float(ibs)

    raise NotImplementedError(f'Evaluation method "{evaluation}" not implemented. Use "none", "sksurv", or "pycox".')


def train_step_contrastive(
    model,
    dataloader,
    optim,
    loss_fn,
    lr_scheduler,
    accum_iter=1,
    device="cuda",
    warmup_scheduler=None,
    warmup_period=1000,
    method="self",     
    force_5d=False,    
):
    assert method in ["self", "supervised", "TESSL", "CATCL", "CATCL_V2"], \
        f'Expected method in ["self","supervised","TESSL"], got {method}'

    model.train()
    running_loss = 0.0
    augmenter = BatchedAugment2D(image_size=224, use_hflip=False)
    lrs = []
    v2_stats = {}

    optim.zero_grad()

    for batch_idx, batch in enumerate(tqdm(dataloader)):
        img, label, e, t, extra = _parse_batch(batch)

        X_1 = augmenter(img, mode="train").to(device)
        X_2 = augmenter(img, mode="train").to(device)

        if force_5d:
            X_1 = _to_5d_if_4d(X_1)
            X_2 = _to_5d_if_4d(X_2)

        e = e.to(device) if torch.is_tensor(e) else e
        t = t.to(device) if torch.is_tensor(t) else t



        if method == 'CATCL_V2':
            proj_1, emb_1 = model(X_1, return_type='ca_pretrain', extra=extra)
            proj_2, emb_2 = model(X_2, return_type='ca_pretrain', extra=extra)
        else:
            proj_1 = model(X_1, return_type="proj", extra=extra)
            proj_2 = model(X_2, return_type="proj", extra=extra)

        if method == "self":
            e_use = None
            t_use = None
        elif method == "supervised":
            e_use = e
            t_use = None
        else:
            e_use = e
            t_use = t

        views = torch.cat([proj_1.unsqueeze(1), proj_2.unsqueeze(1)], dim=1)
        core = model.module if hasattr(model, 'module') else model
        risk_scores = core.ca_risk_head((proj_1+proj_2)*0.5).squeeze(-1) if method == 'CATCL' else None
        if method == 'CATCL_V2':
            risk_scores = core.ca_survival_head(torch.stack((emb_1, emb_2), dim=1))
            loss = loss_fn(views, labels=e_use, times=t_use, risk_scores=risk_scores,
                           log_rates=core.ca_survival_head.log_rates)
            for key, value in loss_fn.last_stats.items():
                v2_stats[key] = v2_stats.get(key, 0.) + value
            v2_stats['batches_without_ec'] = v2_stats.get('batches_without_ec', 0.) + (loss_fn.last_stats['ec_pairs'] == 0)
        else:
            loss = loss_fn(features=views, labels=e_use, times=t_use, mask=None, risk_scores=risk_scores) if method == 'CATCL' else loss_fn(features=views, labels=e_use, times=t_use, mask=None)
        running_loss += float(loss.item())

        loss = loss / _accumulation_divisor(batch_idx, len(dataloader), accum_iter)
        loss.backward()

        if (batch_idx + 1) % accum_iter == 0 or (batch_idx + 1) == len(dataloader):
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)  #add
            optim.step()
            optim.zero_grad()

            _step_schedulers(lr_scheduler, warmup_scheduler, warmup_period)

            lrs.append(optim.param_groups[0]["lr"])

    if v2_stats:
        print('[CA-TCL v2 mean per-batch diagnostics]', {k: v/max(1, len(dataloader)) for k, v in v2_stats.items()})
    return running_loss / max(1, len(dataloader)), lrs


def test_step_contrastive(
    model,
    dataloader,
    loss_fn,
    device,
    method="self",
    force_5d=False,   
):
    assert method in ["self", "supervised", "TESSL", "CATCL", "CATCL_V2"], \
        f'Expected method in ["self","supervised","TESSL"], got {method}'

    model.eval()
    running_loss = 0.0
    augmenter = BatchedAugment2D(image_size=224, use_hflip=False)

    with torch.no_grad():
        for batch_idx, batch in enumerate(tqdm(dataloader)):
            img, label, e, t, extra = _parse_batch(batch)

            X_1, X_2 = _validation_views(augmenter, img, batch_idx)
            X_1, X_2 = X_1.to(device), X_2.to(device)

            if force_5d:
                X_1 = _to_5d_if_4d(X_1)
                X_2 = _to_5d_if_4d(X_2)

            e = e.to(device) if torch.is_tensor(e) else e
            t = t.to(device) if torch.is_tensor(t) else t

  

            proj_1 = model(X_1, return_type="proj", extra=extra)
            proj_2 = model(X_2, return_type="proj", extra=extra)

            if method == "self":
                e_use = None
                t_use = None
            elif method == "supervised":
                e_use = e
                t_use = None
            else:
                e_use = e
                t_use = t

            views = torch.cat([proj_1.unsqueeze(1), proj_2.unsqueeze(1)], dim=1)
            # The supervisor restricts censoring-aware weights to training.
            # CA checkpoint selection uses this fixed outcome-free surrogate;
            # downstream validation C/IBS assess survival performance separately.
            loss = loss_fn.instance_loss(views) if method in ('CATCL', 'CATCL_V2') else loss_fn(features=views, labels=e_use, times=t_use, mask=None)
            running_loss += float(loss.item())

    return running_loss / max(1, len(dataloader))


def train_step_with_reg(
    model,
    dataloader,
    optim,
    loss_fn,
    lr_scheduler,
    accum_iter=1,
    device="cuda",
    warmup_scheduler=None,
    warmup_period=1000,
    force_5d=False,
):

    model.train()
    running_loss = 0.0
    lrs = []


    augmenter = BatchedAugment2D(image_size=224, use_hflip=False)
    optim.zero_grad()

    for batch_idx, batch in enumerate(tqdm(dataloader)):
        img, label, e, t, extra = _parse_batch(batch)

        img = augmenter(img, mode="train").to(device)
        if force_5d:
            img = _to_5d_if_4d(img)

        if torch.is_tensor(e):
            e = e.to(device)
        if torch.is_tensor(t):
            t = t.to(device)

        out = model(img, return_type="hazard_ratio", extra=extra)

        
        if isinstance(out, (tuple, list)) and len(out) == 2:
        
            pred, proj = out
            pred = pred.squeeze()

            
            features = proj.unsqueeze(1).repeat(1, 2, 1)

            loss = loss_fn((pred, proj), t, e, features)

        else:
            pred = out.squeeze()

            emb = model(img, return_type="features", extra=extra)
            emb = emb.view(emb.size(0), -1)

            features = emb.unsqueeze(1).repeat(1, 2, 1)

            loss = loss_fn(pred, t, e, features)

        running_loss += float(loss.item())

        loss = loss / _accumulation_divisor(batch_idx, len(dataloader), accum_iter)
        loss.backward()

        is_update_step = (
            (batch_idx + 1) % max(1, accum_iter) == 0
            or (batch_idx + 1) == len(dataloader)
        )
        if is_update_step:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)  # add
            optim.step()
            optim.zero_grad()

            _step_schedulers(lr_scheduler, warmup_scheduler, warmup_period)

            # log lr
            for param_group in optim.param_groups:
                lrs.append(param_group.get("lr", 0.0))

    avg_loss = running_loss / max(1, len(dataloader))
    return avg_loss, lrs


def test_step_with_reg(
    model,
    dataloader,
    loss_fn,
    device,
    force_5d=False,
):

    avg_loss, C, ibs = test_step(
        model=model,
        dataloader=dataloader,
        loss_fn=loss_fn,
        device=device,
        evaluation="sksurv",
        force_5d=force_5d,
    )
    return avg_loss, C


def collect_cox_predictions(model, dataloader, device):
    """Deterministic full-split Cox log-risk predictions, no labels inferred."""
    model.eval()
    augmenter = BatchedAugment2D(image_size=224, use_hflip=False)
    predictions, events, times = [], [], []
    with torch.no_grad():
        for batch in dataloader:
            img, label, e, t, extra = _parse_batch(batch)
            img = augmenter(img, mode="eval").to(device)
            out = model(img, return_type="hazard_ratio", extra=extra)
            if isinstance(out, (tuple, list)): out = out[0]
            predictions.extend(out.detach().cpu().reshape(-1).tolist())
            events.extend(e.detach().cpu().reshape(-1).tolist())
            times.extend(t.detach().cpu().reshape(-1).tolist())
    return np.asarray(times, float), np.asarray(events, bool), np.asarray(predictions, float)
