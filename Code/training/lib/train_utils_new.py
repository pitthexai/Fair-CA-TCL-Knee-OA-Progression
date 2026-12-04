import torch
import numpy as np
import pandas as pd
from tqdm import tqdm
from datasets.augmentations2d import BatchedAugment2D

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




def _nanmin(t: torch.Tensor) -> torch.Tensor:
    finite = t[torch.isfinite(t)]
    return finite.min() if finite.numel() > 0 else torch.tensor(float("nan"))


def _nanmax(t: torch.Tensor) -> torch.Tensor:
    finite = t[torch.isfinite(t)]
    return finite.max() if finite.numel() > 0 else torch.tensor(float("nan"))


def _nanmean(t: torch.Tensor) -> float:
    finite = t[torch.isfinite(t)]
    return finite.mean().item() if finite.numel() > 0 else float("nan")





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

    # If extra is not a dict, try to convert list-of-dicts -> dict of tensors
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


def _to_5d_if_4d(x: torch.Tensor) -> torch.Tensor:
    if not torch.is_tensor(x):
        return x

    if x.dim() == 4:
        return x.unsqueeze(2)

    if x.dim() == 5:
        # handle weird (1,B,1,H,W) case
        if x.size(0) == 1 and x.size(2) == 1 and x.size(1) > 1:
            x = x.permute(1, 0, 2, 3, 4).contiguous()
        return x

    return x


def _extra_to_device(extra, device: str):
    """
    Make sure extra covariates are on the same device as images.
    This is a common source of NaNs / device mismatch in models that mix img + extra.
    """
    if not isinstance(extra, dict):
        return extra
    out = {}
    for k, v in extra.items():
        if torch.is_tensor(v):
            out[k] = v.to(device, non_blocking=True)
        else:
            out[k] = v
    return out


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

        img = augmenter(img, mode="train").to(device, non_blocking=True)
        if force_5d:
            img = _to_5d_if_4d(img)

        extra = _extra_to_device(extra, device)

        if torch.is_tensor(e):
            e = e.to(device, non_blocking=True)
        if torch.is_tensor(t):
            t = t.to(device, non_blocking=True)

        hazard = model(img, return_type="hazard_ratio", extra=extra)
        features = model(img, return_type="features", extra=extra)
        proj = model(img, return_type="proj", extra=extra)

        pred = (hazard, proj)
        loss = loss_fn(pred, t, e, features)
        running_loss += float(loss.item())

        loss = loss / max(1, accum_iter)
        loss.backward()



        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        if (batch_idx + 1) % max(1, accum_iter) == 0 or (batch_idx + 1) == len(dataloader):
            optim.step()
            optim.zero_grad()

        if warmup_scheduler is not None:
            with warmup_scheduler.dampening():
                if warmup_scheduler.last_step + 1 >= warmup_period:
                    lr_scheduler.step()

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

        for batch_idx, batch in enumerate(tqdm(dataloader)):
            img, label, e, t, extra = _parse_batch(batch)

            # debug extra stats (CPU ok)
            if (not printed) and isinstance(extra, dict):
                for k in ["baseline_kl", "age", "sex_male", "bmi"]:
                    if k in extra and torch.is_tensor(extra[k]):
                        b = extra[k].float()
                        print(
                            f"[DEBUG] {k} stats | mean:",
                            b.mean().item(),
                            "min:",
                            b.min().item(),
                            "max:",
                            b.max().item(),
                        )
                printed = True

            # store gt on CPU
            if torch.is_tensor(e):
                events += e.detach().cpu().tolist()
            if torch.is_tensor(t):
                times += t.detach().cpu().tolist()

            img = augmenter(img, mode="eval").to(device, non_blocking=True)
            if force_5d:
                img = _to_5d_if_4d(img)

            extra = _extra_to_device(extra, device)

            if torch.is_tensor(e):
                e = e.to(device, non_blocking=True)
            if torch.is_tensor(t):
                t = t.to(device, non_blocking=True)

            out = model(img, return_type="hazard_ratio", extra=extra)
            hazard = out[0] if (isinstance(out, (tuple, list)) and len(out) == 2) else out
            hazard = hazard.detach().view(-1)

            # catch NaN/Inf early (so you see which batch breaks)
            if not torch.isfinite(hazard).all():
                bad = torch.where(~torch.isfinite(hazard))[0][:20].cpu().tolist()
                print(f"[NaN/Inf] Non-finite hazard at batch {batch_idx}. bad idx={bad}")

                h_cpu = hazard.detach().cpu()
                print(
                    "[NaN/Inf] hazard stats:",
                    "min", _nanmin(h_cpu).item(),
                    "max", _nanmax(h_cpu).item(),
                    "mean", _nanmean(h_cpu),
                    "n_nan", torch.isnan(h_cpu).sum().item(),
                    "n_inf", torch.isinf(h_cpu).sum().item(),
                )

                if torch.is_tensor(t):
                    tt_cpu = t.detach().view(-1).cpu()
                    print(
                        "[NaN/Inf] t stats:",
                        "min", _nanmin(tt_cpu).item(),
                        "max", _nanmax(tt_cpu).item(),
                        "mean", _nanmean(tt_cpu),
                    )

                if torch.is_tensor(e):
                    print("[NaN/Inf] e unique:", torch.unique(e.detach().view(-1)).cpu().tolist())

                # diagnose which model weights have gone infinite
                for name, param in model.named_parameters():
                    if not torch.isfinite(param).all():
                        print(
                            f"[NaN/Inf] BAD WEIGHT: {name}  "
                            f"nan={torch.isnan(param).sum().item()}  "
                            f"inf={torch.isinf(param).sum().item()}"
                        )

                raise RuntimeError("Non-finite hazard produced in test_step")

            predictions += hazard.cpu().tolist()

            # loss for logging
            proj = model(img, return_type="proj", extra=extra)
            features = proj.unsqueeze(1).repeat(1, 2, 1)
            pred = (hazard, proj)
            loss = loss_fn(pred, t, e, features)
            running_loss += float(loss.item())

    avg_loss = running_loss / max(1, len(dataloader))

    if evaluation == "none":
        return avg_loss, float("nan"), float("nan")

    if evaluation == "sksurv":
        if not HAS_SKSURV:
            print("[WARN] sksurv not installed -> returning NaN metrics.")
            return avg_loss, float("nan"), float("nan")

        pred_np = np.array(predictions, dtype=float)
        if not np.isfinite(pred_np).all():
            bad = np.where(~np.isfinite(pred_np))[0][:50]
            print("[NaN/Inf] final predictions contain non-finite values at:", bad.tolist())
            print("[NaN/Inf] example values:", pred_np[bad[:10]])
            raise RuntimeError("Non-finite predictions before concordance_index_censored")

        C, _, _, _, _ = concordance_index_censored(
            np.array(events, dtype=bool),
            np.array(times, dtype=float),
            pred_np,
        )
        ibs = -1
        return avg_loss, float(C), float(ibs)

    if evaluation == "pycox":
        if (not HAS_PYCOX) or (not HAS_DEEPHIT_UTILS):
            print("[WARN] pycox or deephit utils not available -> returning NaN metrics.")
            return avg_loss, float("nan"), float("nan")

        pred_np = np.array(predictions, dtype=float)
        if not np.isfinite(pred_np).all():
            bad = np.where(~np.isfinite(pred_np))[0][:50]
            print("[NaN/Inf] final predictions contain non-finite values at:", bad.tolist())
            print("[NaN/Inf] example values:", pred_np[bad[:10]])
            raise RuntimeError("Non-finite predictions before pycox EvalSurv")

        surv = get_survival_curves_deephit(torch.tensor(pred_np))
        time_range = np.arange(0, 66, 6)
        ev = EvalSurv(
            pd.DataFrame(surv.T, time_range),
            np.array(times),
            np.array(events),
            censor_surv="km",
        )

        C = ev.concordance_td("antolini")
        ibs = ev.integrated_brier_score(time_range)

        if return_surv:
            return avg_loss, float(C), float(ibs), surv, events, times
        return avg_loss, float(C), float(ibs)

    raise NotImplementedError(
        f'Evaluation method "{evaluation}" not implemented. Use "none", "sksurv", or "pycox".'
    )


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
    assert method in ["self", "supervised", "TESSL", "CATCL"], \
        f'Expected method in ["self","supervised","TESSL"], got {method}'

    model.train()
    running_loss = 0.0
    augmenter = BatchedAugment2D(image_size=224, use_hflip=False)
    lrs = []

    optim.zero_grad()

    for batch_idx, batch in enumerate(tqdm(dataloader)):
        img, label, e, t, extra = _parse_batch(batch)

        X_1 = augmenter(img, mode="train").to(device, non_blocking=True)
        X_2 = augmenter(img, mode="train").to(device, non_blocking=True)

        if force_5d:
            X_1 = _to_5d_if_4d(X_1)
            X_2 = _to_5d_if_4d(X_2)

        extra = _extra_to_device(extra, device)

        e = e.to(device, non_blocking=True) if torch.is_tensor(e) else e
        t = t.to(device, non_blocking=True) if torch.is_tensor(t) else t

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
        loss = loss_fn(features=views, labels=e_use, times=t_use, mask=None, risk_scores=risk_scores) if method == 'CATCL' else loss_fn(features=views, labels=e_use, times=t_use, mask=None)
        running_loss += float(loss.item())

        loss = loss / max(1, accum_iter)
        loss.backward()

        # gradient clipping to prevent weight explosion
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        if (batch_idx + 1) % max(1, accum_iter) == 0 or (batch_idx + 1) == len(dataloader):
            optim.step()
            optim.zero_grad()

            if warmup_scheduler is not None:
                with warmup_scheduler.dampening():
                    if warmup_scheduler.last_step + 1 >= warmup_period:
                        lr_scheduler.step()

            lrs.append(optim.param_groups[0]["lr"])

    return running_loss / max(1, len(dataloader)), lrs


def test_step_contrastive(
    model,
    dataloader,
    loss_fn,
    device,
    method="self",
    force_5d=False,
):
    assert method in ["self", "supervised", "TESSL", "CATCL"], \
        f'Expected method in ["self","supervised","TESSL"], got {method}'

    model.eval()
    running_loss = 0.0
    augmenter = BatchedAugment2D(image_size=224, use_hflip=False)

    with torch.no_grad():
        for batch in tqdm(dataloader):
            img, label, e, t, extra = _parse_batch(batch)

            X_1 = augmenter(img, mode="eval").to(device, non_blocking=True)
            X_2 = augmenter(img, mode="eval").to(device, non_blocking=True)

            if force_5d:
                X_1 = _to_5d_if_4d(X_1)
                X_2 = _to_5d_if_4d(X_2)

            extra = _extra_to_device(extra, device)

            e = e.to(device, non_blocking=True) if torch.is_tensor(e) else e
            t = t.to(device, non_blocking=True) if torch.is_tensor(t) else t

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
            loss = loss_fn(features=views, labels=e_use, times=t_use, mask=None, risk_scores=risk_scores) if method == 'CATCL' else loss_fn(features=views, labels=e_use, times=t_use, mask=None)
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

        img = augmenter(img, mode="train").to(device, non_blocking=True)
        if force_5d:
            img = _to_5d_if_4d(img)

        extra = _extra_to_device(extra, device)

        if torch.is_tensor(e):
            e = e.to(device, non_blocking=True)
        if torch.is_tensor(t):
            t = t.to(device, non_blocking=True)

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

        loss = loss / max(1, accum_iter)
        loss.backward()

        # gradient clipping to prevent weight explosion
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        is_update_step = (
            (batch_idx + 1) % max(1, accum_iter) == 0
            or (batch_idx + 1) == len(dataloader)
        )
        if is_update_step:
            optim.step()
            optim.zero_grad()

            if warmup_scheduler is not None:
                if batch_idx < warmup_period:
                    warmup_scheduler.dampen()
            if lr_scheduler is not None:
                lr_scheduler.step()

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
