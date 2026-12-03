import torch
import yaml
import os
import shutil
import argparse
from pathlib import Path
import matplotlib.pyplot as plt
import pytorch_warmup as warmup
import random
import numpy as np   
from lib.Loss import CoxLoss
from torch import nn
from torch.optim import SGD, Adam
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from lib.train_utils import (
    train_step,
    test_step as val_step,
    train_step_with_reg,
    test_step_with_reg as val_step_with_reg,
    train_step_contrastive,
    test_step_contrastive as val_step_contrastive,
)
from datasets.oai_2d import OAI_2D   
from models.build_model import *
from lib.utils import create_exp_folder
from lib.Loss import RegularizedCoxLoss, SupConLoss, DeepHitSingleLoss, TESSL_Loss
from lib.ca_tcl_loss import CATCLLoss
from lib.ca_tcl_v2 import CATCLV2Loss, CASurvivalHead
from lib.ca_batch_sampler import EventStratifiedBatchSampler
from models.models import weights_init
from lib.train_utils import *
from survival_metrics import evaluate_survival, breslow_survival, DEFAULT_TIME_GRID
from lib.train_utils import collect_cox_predictions
import json
from models.modules import OutputHead
from lib.v2_pipeline_state import (PROTOCOL as PIPELINE_PROTOCOL, checkpoint_generation,
                                   latest_checkpoint, atomic_json, digest, workspace_lock)

print("TRAIN FILE:", __file__)


def _safe_stage_name(name):
    return (
        name.lower()
        .replace(" ", "_")
        .replace("/", "_")
        .replace("-", "_")
    )


def _checkpoint_paths():
    root = os.environ.get("JAMIA_CHECKPOINT_DIR")
    stage = os.environ.get("JAMIA_STAGE_NAME")

    if not root or not stage:
        return None

    stage_path = Path(root) / _safe_stage_name(stage)
    stage_path.mkdir(parents=True, exist_ok=True)

    return {
        "stage_dir": stage_path,
        "best": stage_path / "best_model.pt",
        "current": stage_path / "current_checkpoint.pt",
        "completed": stage_path / "COMPLETED",
    }


def _save_current_checkpoint(
    path,
    epoch,
    model,
    optim,
    best_loss,
    best_C,
    epochs_without_improvement,
    all_train_loss,
    all_val_loss,
    C_indexes,
    ibs_scores,
    ctd_scores,
    lrs,
    train_generator,
    cosine_scheduler=None,
    warmup_scheduler=None,
):
    checkpoint = {
        "epoch": int(epoch),
        "protocol_version": getattr(model.module if isinstance(model, nn.DataParallel) else model, 'ca_protocol', 'MIDL_AUDIT_V3'),
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optim.state_dict(),
        "best_loss": list(best_loss),
        "best_C": list(best_C),
        "epochs_without_improvement": int(epochs_without_improvement),
        "all_train_loss": list(all_train_loss),
        "all_val_loss": list(all_val_loss),
        "C_indexes": list(C_indexes),
        "ibs_scores": list(ibs_scores),
        "ctd_scores": list(ctd_scores),
        "lrs": list(lrs),
        "torch_rng_state": torch.get_rng_state(),
        "numpy_rng_state": np.random.get_state(),
        "python_rng_state": random.getstate(),
        "train_generator_state": train_generator.get_state(),
    }

    if torch.cuda.is_available():
        checkpoint["cuda_rng_state_all"] = torch.cuda.get_rng_state_all()

    if cosine_scheduler is not None:
        checkpoint["cosine_scheduler_state_dict"] = cosine_scheduler.state_dict()

    if (
        warmup_scheduler is not None
        and hasattr(warmup_scheduler, "state_dict")
    ):
        checkpoint["warmup_scheduler_state_dict"] = warmup_scheduler.state_dict()

    managed = os.environ.get('CA_V2_PIPELINE_ID')
    if managed:
        checkpoint['pipeline_identity'] = managed
        # One transaction includes the best model, so interruption between best
        # selection and last-checkpoint saving cannot mix different epochs.
        checkpoint['best_model_state_dict'] = torch.load(Path(path).parent/'best_model.pt',
                                                         map_location='cpu', weights_only=True)
        checkpoint_generation(Path(path).parent, managed,
                              lambda dest: torch.save(checkpoint, dest), int(epoch))
    else:
        tmp = Path(str(path) + ".tmp")
        torch.save(checkpoint, tmp)
        os.replace(tmp, path)


def _copy_best_to_drive(local_best, persistent_best):
    persistent_best.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(persistent_best) + ".tmp")
    shutil.copy2(local_best, tmp)
    os.replace(tmp, persistent_best)


def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % (2 ** 32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def train_model(cfg):
    print("Manual seed:", cfg['seed'])
    torch.manual_seed(cfg['seed'])
    if torch.cuda.is_available():
        torch.cuda.manual_seed(cfg['seed'])
        torch.cuda.manual_seed_all(cfg['seed'])
    random.seed(cfg['seed'])
    np.random.seed(cfg['seed'])
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)

    train_generator = torch.Generator()
    train_generator.manual_seed(cfg['seed'])

    managed_exp = os.environ.get('CA_V2_PIPELINE_EXP_DIR')
    if managed_exp:
        Path(managed_exp).mkdir(parents=True, exist_ok=False)
        exp_id = managed_exp
    else:
        exp_id = create_exp_folder(f'figures/{cfg["output_folder"]}')
    with open(os.path.join(exp_id, 'config.yaml'), 'w') as f:
        f.write(yaml.dump(cfg))

    checkpoint_paths = _checkpoint_paths()
    if checkpoint_paths is not None:
        print("Persistent checkpoint directory:", checkpoint_paths["stage_dir"])

    
    print(f"Batch size: {cfg['data']['batch_size']}")
    print(f"--> Gradient Accumulation: {cfg['training_parameters']['accum_iter']} batches")
    print('--> Simulated batch size:', cfg['data']['batch_size'] * cfg['training_parameters']['accum_iter'])

    dataset_name = cfg["data"].get("dataset", "OAI_2D")

    if dataset_name == "OAI_2D":
        train_csv = cfg["data"].get("train_csv", None)
        val_csv   = cfg["data"].get("val_csv", None)

        if (train_csv is None or val_csv is None) and ("csv_path" in cfg["data"]):
            train_csv = cfg["data"]["csv_path"]
            val_csv   = cfg["data"]["csv_path"]

        assert train_csv is not None and val_csv is not None, (
            "For OAI_2D you must set data.train_csv and data.val_csv "
            "(or data.csv_path as a fallback)."
        )

        train_dataset = OAI_2D(
            csv_path=train_csv,
            mode="Train",
            image_size=cfg["data"].get("image_size", 224),
            seed=cfg.get("seed", 42)
        )
        val_dataset = OAI_2D(
            csv_path=val_csv,
            mode="Val",
            image_size=cfg["data"].get("image_size", 224),
            seed=cfg.get("seed", 42)
        )
        if 'id' not in train_dataset.df or 'id' not in val_dataset.df:
            raise ValueError('Participant id is required to verify separation')
        if set(train_dataset.df.id) & set(val_dataset.df.id):
            raise ValueError('Training and validation participants overlap')

    else:
        raise NotImplementedError(f"Dataset {dataset_name} not supported in this adaptation.")

    ca_v2 = (cfg['training_parameters']['paradigm'] == 'Contrastive' and
             cfg['training_parameters'].get('contrastive_type') == 'CATCL_V2')
    ca_sampler = None
    loader_options = dict(num_workers=cfg['data'].get('workers', 0), pin_memory=True,
                          generator=train_generator, worker_init_fn=seed_worker)
    if ca_v2 and cfg['training_parameters'].get('event_stratified_batches', True):
        ca_sampler = EventStratifiedBatchSampler(train_dataset.df.event_indicator.tolist(),
                                                 cfg['data']['batch_size'], cfg['seed'])
        train_dataloader = DataLoader(train_dataset, batch_sampler=ca_sampler, **loader_options)
    else:
        train_dataloader = DataLoader(train_dataset, batch_size=cfg['data']['batch_size'],
                                      shuffle=True, **loader_options)

    train_eval_dataset = OAI_2D(csv_path=train_csv, mode="Val", image_size=cfg["data"].get("image_size", 224), seed=cfg.get("seed", 42))
    train_eval_dataloader = DataLoader(train_eval_dataset, batch_size=cfg["data"]["batch_size"], shuffle=False, num_workers=cfg["data"].get("workers", 0), pin_memory=True)

    val_dataloader = DataLoader(
        val_dataset,
        batch_size=cfg['data']['batch_size'],
        shuffle=False,
        num_workers=cfg['data'].get('workers', 0),
        drop_last=False,
        generator=train_generator,
        worker_init_fn=seed_worker,
    )


   
    model = prepare_model(
        mri_out=cfg['model']['mri_out'],
        expansion=cfg['model']['expansion'],
        activation=cfg['model']['activation'],
        head_out=cfg['model']['head_out'],
        head_hid=cfg['model']['head_hid'],
        head_type=cfg['model']['head_type'],
        dropout=cfg['model']['dropout'],
        encoder_type=cfg["model"].get("encoder_type", "mri"),
        use_clinical=cfg["model"].get("use_clinical", True),
    )

    # Identical fresh head/clinical initialization for every downstream method.
    # Only the encoder is subsequently replaced by pretrained weights.
    model.apply(weights_init)
    if cfg['training_parameters']['pretrain'] is None:
        print("Intializing untrained model")
    else:
        # print('Loading pretrained model:', cfg['training_parameters']['pretrain'])
        # model = load_weights(model, cfg['training_parameters']['pretrain'])

        print('Loading pretrained model (encoder-only):', cfg['training_parameters']['pretrain'])

        ckpt = torch.load(cfg['training_parameters']['pretrain'], map_location="cpu")

        
        state_dict = ckpt if isinstance(ckpt, dict) and "state_dict" not in ckpt else ckpt["state_dict"]

       
        new_state = {}
        for k, v in state_dict.items():
            if k.startswith("module."):
                k = k.replace("module.", "")
            new_state[k] = v

   
        filtered = {
            k: v for k, v in new_state.items()
            if k.startswith("image_embedding_model.")
        }

        expected_encoder_state = {
            k: v for k, v in model.state_dict().items()
            if k.startswith("image_embedding_model.")
        }
        missing_encoder_keys = sorted(
            set(expected_encoder_state) - set(filtered)
        )
        unexpected_encoder_keys = sorted(
            set(filtered) - set(expected_encoder_state)
        )
        shape_mismatches = sorted(
            k for k in set(expected_encoder_state) & set(filtered)
            if expected_encoder_state[k].shape != filtered[k].shape
        )

        if missing_encoder_keys or unexpected_encoder_keys or shape_mismatches:
            details = []
            if missing_encoder_keys:
                details.append(f"missing encoder keys: {missing_encoder_keys}")
            if unexpected_encoder_keys:
                details.append(f"unexpected encoder keys: {unexpected_encoder_keys}")
            if shape_mismatches:
                details.append(f"shape-mismatched encoder keys: {shape_mismatches}")
            raise RuntimeError(
                "Pretrained checkpoint does not contain the complete expected "
                "encoder state; " + "; ".join(details)
            )

        missing, unexpected = model.load_state_dict(filtered, strict=False)
        print("[ENCODER-ONLY LOAD] missing keys:", len(missing))
        print("[ENCODER-ONLY LOAD] unexpected keys:", len(unexpected))
        print("[ENCODER-ONLY LOAD] validated encoder keys:", len(filtered))
        

 
    device = cfg.get('primary_device', 'cuda')
    device = device if torch.cuda.is_available() and device.startswith('cuda') else 'cpu'
    model.to(device)

    if device != 'cpu':
        n_gpu = torch.cuda.device_count()
        if n_gpu > 1:
            devices = list(range(n_gpu))
            model = nn.DataParallel(model, device_ids=devices)
            print(f"Using cuda devices: {devices}")
        else:
            print("Using single GPU")
    else:
        print("Using CPU")

    # CA-TCL trainable risk head is part of model.state_dict and optimizer.
    if cfg['training_parameters']['paradigm']=='Contrastive' and cfg['training_parameters'].get('contrastive_type')=='CATCL':
        core = model.module if isinstance(model, nn.DataParallel) else model
        # Attach to underlying model, not the loss object, so existing best/last
        # checkpoint and resume logic saves/restores the head automatically.
        core.ca_risk_head = nn.Linear(cfg['model']['head_out'],1).to(device)
    if ca_v2:
        core = model.module if isinstance(model, nn.DataParallel) else model
        options = cfg['training_parameters']
        boundaries = options.get('baseline_boundaries', [12.,24.,36.,48.,60.,72.,84.,96.])
        exposure = float(train_dataset.df.time_to_event_m.sum())
        events = int(train_dataset.df.event_indicator.sum())
        if events <= 0 or exposure <= 0:
            raise ValueError('CA-TCL v2 requires observed events and exposure in training')
        core.ca_survival_head = CASurvivalHead(cfg['model']['mri_out'], boundaries, events/exposure).to(device)
        # Distinct resume identity includes the revised objective/configuration.
        import hashlib
        core.ca_protocol = 'CA_TCL_V2_' + hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()
    if os.environ.get('CA_V2_PIPELINE_ID'):
        core = model.module if isinstance(model, nn.DataParallel) else model
        core.ca_protocol = PIPELINE_PROTOCOL + '_' + os.environ['CA_V2_PIPELINE_ID']
        

    # loss
    paradigm = cfg['training_parameters']['paradigm']
    print("Training paradigm:", paradigm)

    print("DEBUG paradigm repr:", repr(paradigm))


    if paradigm == 'Cox':
        loss_fn = CoxLoss()
    elif paradigm == 'CoxReg':
        loss_fn = RegularizedCoxLoss(
            alpha=cfg['training_parameters']['alpha'],
            beta=cfg['training_parameters']['beta'],
            do_supcon=cfg['training_parameters']['do_supcon']
        )
        print('Alpha =', cfg['training_parameters']['alpha'], ", Beta =", cfg['training_parameters']['beta'])
    elif paradigm == 'Contrastive':
        print(f"--> Method: {cfg['training_parameters']['contrastive_type']}")
        print(f"--> Alpha: {cfg['training_parameters']['alpha']}, Beta: {cfg['training_parameters']['beta']}")
        if ca_v2:
            options = cfg['training_parameters']
            loss_fn = CATCLV2Loss(temperature=options.get('temperature', .07),
                                 alpha=options['alpha'], beta=options['beta'],
                                 temporal_tau=options.get('temporal_tau', 24.),
                                 survival_weight=options.get('survival_weight', 1.),
                                 variant=options['ca_variant'], boundaries=boundaries,
                                 mask_near_events=options.get('mask_near_events', True))
        else:
            loss_fn = CATCLLoss(temperature=0.07, alpha=cfg['training_parameters']['alpha'], beta=cfg['training_parameters']['beta'], variant=cfg['training_parameters']['ca_variant'], ranking_weight=cfg['training_parameters'].get('ranking_weight',0.1), censored_weight=cfg['training_parameters'].get('censored_weight',0.1), censor_tau=cfg['training_parameters'].get('censor_tau',24.)) if cfg['training_parameters']['contrastive_type']=='CATCL' else TESSL_Loss(
            temperature=0.07,
            base_temperature=0.07,
            alpha=cfg['training_parameters']['alpha'],
            beta=cfg['training_parameters']['beta']
        )
    elif paradigm == 'DeepHit':
        loss_fn = DeepHitSingleLoss(device=device)
    else:
        raise NotImplementedError(f"Unknown paradigm: {paradigm}")

    
    print("Optimizer:", cfg['optimizer']['optim'])
    selected_optim = cfg['optimizer']['optim']

    if selected_optim == 'SGD':
        optim = SGD(model.parameters(), lr=cfg['optimizer']['lr'], momentum=cfg['optimizer'].get('momentum', 0.9))
    elif selected_optim == 'LARS':
        print("LARS requested but torchlars not installed -> falling back to SGD")
        optim = SGD(
            model.parameters(),
            lr=cfg['optimizer']['lr'],
            momentum=cfg['optimizer']['momentum']
        )
    elif selected_optim == 'Adam':
        optim = Adam(model.parameters(), lr=cfg['optimizer']['lr'], weight_decay=cfg['optimizer'].get('weight_decay', 0.0))
    else:
        raise NotImplementedError("Optimizer not implemented!")

    warmup_scheduler = None
    warmup_period = None
    cosine_scheduler = None

    if cfg['optimizer']['scheduled']:
        print("Executing with scheduled learning rate")
        import math
        iter_per_epoch = math.ceil(len(train_dataloader) / cfg['training_parameters']['accum_iter'])
        warmup_period = iter_per_epoch * 10
        cosine_scheduler = CosineAnnealingLR(optim, T_max=iter_per_epoch * 40)
        warmup_scheduler = warmup.LinearWarmup(optim, warmup_period=warmup_period)

    
    best_loss = [10000, -1]
    best_C = [float("-inf"), -1]
    epochs = cfg['training_parameters']['epochs']
    accum_iter = cfg['training_parameters']['accum_iter']
    method = cfg['training_parameters']['contrastive_type']

    patience = cfg["training_parameters"].get(
        "early_stopping_patience",
        15
    )

    min_delta = cfg["training_parameters"].get(
        "early_stopping_min_delta",
        1e-4
    )

    epochs_without_improvement = 0

    all_train_loss = []
    all_val_loss = []
    C_indexes = []
    ibs_scores = []
    ctd_scores = []
    lrs = []

    start_epoch = 0

    if checkpoint_paths is not None:
        persistent_best = checkpoint_paths["best"]
        current_checkpoint = checkpoint_paths["current"]

        # Keep the best model available in the fresh local experiment folder.
        managed = os.environ.get('CA_V2_PIPELINE_ID')
        if persistent_best.exists() and not managed:
            shutil.copy2(persistent_best, Path(exp_id) / "best_model.pt")

        if managed:
            committed, _ = latest_checkpoint(checkpoint_paths['stage_dir'], managed)
            if committed is not None:
                current_checkpoint = committed

        if current_checkpoint.exists():
            print("Resuming from:", current_checkpoint)
            resume_ckpt = torch.load(
                current_checkpoint,
                map_location=device,
                weights_only=False
            )

            core = model.module if isinstance(model, nn.DataParallel) else model
            if resume_ckpt.get("protocol_version") != getattr(core, 'ca_protocol', 'MIDL_AUDIT_V3'):
                raise RuntimeError("Incompatible old checkpoint protocol; use a fresh MIDL_RESULTS directory")
            if managed:
                if resume_ckpt.get('pipeline_identity') != managed:
                    raise RuntimeError('Managed checkpoint identity mismatch')
                tmp_best = persistent_best.with_suffix('.restore.tmp')
                torch.save(resume_ckpt['best_model_state_dict'], tmp_best)
                os.replace(tmp_best, persistent_best)
                shutil.copy2(persistent_best, Path(exp_id)/'best_model.pt')
            model.load_state_dict(
                resume_ckpt["model_state_dict"],
                strict=True
            )
            optim.load_state_dict(
                resume_ckpt["optimizer_state_dict"]
            )

            best_loss = resume_ckpt.get("best_loss", best_loss)
            best_C = resume_ckpt.get("best_C", best_C)
            epochs_without_improvement = resume_ckpt.get(
                "epochs_without_improvement",
                0
            )

            all_train_loss = resume_ckpt.get("all_train_loss", [])
            all_val_loss = resume_ckpt.get("all_val_loss", [])
            C_indexes = resume_ckpt.get("C_indexes", [])
            ibs_scores = resume_ckpt.get("ibs_scores", [])
            ctd_scores = resume_ckpt.get("ctd_scores", [])
            lrs = resume_ckpt.get("lrs", [])

            if (
                cosine_scheduler is not None
                and "cosine_scheduler_state_dict" in resume_ckpt
            ):
                cosine_scheduler.load_state_dict(
                    resume_ckpt["cosine_scheduler_state_dict"]
                )

            if (
                warmup_scheduler is not None
                and "warmup_scheduler_state_dict" in resume_ckpt
                and hasattr(warmup_scheduler, "load_state_dict")
            ):
                warmup_scheduler.load_state_dict(
                    resume_ckpt["warmup_scheduler_state_dict"]
                )

            if "torch_rng_state" in resume_ckpt:
                torch.set_rng_state(resume_ckpt["torch_rng_state"].cpu())

            if (
                torch.cuda.is_available()
                and "cuda_rng_state_all" in resume_ckpt
            ):
                torch.cuda.set_rng_state_all(
                    [state.cpu() for state in resume_ckpt["cuda_rng_state_all"]]
                )

            if "numpy_rng_state" in resume_ckpt:
                np.random.set_state(
                    resume_ckpt["numpy_rng_state"]
                )

            if "python_rng_state" in resume_ckpt:
                random.setstate(
                    resume_ckpt["python_rng_state"]
                )

            if "train_generator_state" in resume_ckpt:
                train_generator.set_state(
                    resume_ckpt["train_generator_state"].cpu()
                )

            start_epoch = int(resume_ckpt["epoch"]) + 1
            print(f"Resuming at epoch {start_epoch}")

    stop_epoch = start_epoch if os.environ.get('CA_V2_PIPELINE_ID') and epochs_without_improvement >= patience else epochs
    for epoch in range(start_epoch, stop_epoch):
        if ca_sampler is not None:
            ca_sampler.set_epoch(epoch)
        print(f'\nStarting epoch {epoch}')

        if paradigm == 'Cox' or paradigm == 'DeepHit':
            train_loss, epoch_lrs = train_step(
                model, train_dataloader, optim, loss_fn,
                lr_scheduler=cosine_scheduler,
                accum_iter=accum_iter,
                warmup_scheduler=warmup_scheduler,
                warmup_period=warmup_period,
                device=device
            )
            val_loss, _, _ = val_step(model, val_dataloader, loss_fn, device, evaluation='none')
            train_times, train_events, train_risk = collect_cox_predictions(model, train_eval_dataloader, device)
            val_times, val_events, val_risk = collect_cox_predictions(model, val_dataloader, device)
            val_surv = breslow_survival(train_times, train_events, train_risk, val_risk)
            metrics = evaluate_survival(train_times, train_events, val_times, val_events, val_risk, val_surv)
            C, ctd, ibs = metrics['cindex'], metrics['ctd'], metrics['ibs']
            if not np.isfinite([C, ctd, ibs]).all():
                raise RuntimeError(f'Nonfinite survival validation metrics: {metrics}')

        elif paradigm == 'CoxReg':
            train_loss, epoch_lrs = train_step_with_reg(
                model, train_dataloader, optim, loss_fn,
                accum_iter=accum_iter, device=device,
                warmup_scheduler=warmup_scheduler, warmup_period=warmup_period,
                lr_scheduler=cosine_scheduler
            )
            val_loss, C = val_step_with_reg(model, val_dataloader, loss_fn, device)
            train_times, train_events, train_risk = collect_cox_predictions(model, train_eval_dataloader, device)
            val_times, val_events, val_risk = collect_cox_predictions(model, val_dataloader, device)
            val_surv = breslow_survival(train_times, train_events, train_risk, val_risk)
            metrics = evaluate_survival(train_times, train_events, val_times, val_events, val_risk, val_surv)
            C, ctd, ibs = metrics['cindex'], metrics['ctd'], metrics['ibs']

        elif paradigm == 'Contrastive':
            train_loss, epoch_lrs = train_step_contrastive(
                model, train_dataloader, optim, loss_fn,
                accum_iter=accum_iter, device=device,
                warmup_scheduler=warmup_scheduler, warmup_period=warmup_period,
                lr_scheduler=cosine_scheduler, method=method
            )
            val_loss = val_step_contrastive(model, val_dataloader, loss_fn, device, method=method)
            C = float("nan")
            ctd = float("nan")
            ibs = float("nan")


            print("DEBUG Contrastive val_loss =", val_loss, " type=", type(val_loss))

        improved = False

        if os.environ.get('CA_V2_PIPELINE_ID'):
            required_metrics = [train_loss, val_loss] if paradigm == 'Contrastive' else [train_loss, val_loss, C, ctd, ibs]
            if not np.isfinite(required_metrics).all():
                raise RuntimeError('Nonfinite managed training/validation output; refusing completion')

        if paradigm == "Contrastive":
            print("DEBUG save-check | val_loss:", val_loss, "best_loss:", best_loss[0])

            if val_loss < best_loss[0] - min_delta:
                print("DEBUG SAVING best_model.pt at epoch", epoch)
                best_loss[0] = val_loss
                best_loss[1] = epoch
                local_best = Path(exp_id) / "best_model.pt"
                torch.save(model.state_dict(), local_best)
                if checkpoint_paths is not None:
                    _copy_best_to_drive(
                        local_best,
                        checkpoint_paths["best"]
                    )
                improved = True

        else:
            selection_score = ctd if paradigm in ("Cox", "DeepHit") else C
            if not np.isfinite(selection_score):
                raise RuntimeError("Invalid validation selection metric; refusing to save checkpoint")
            if selection_score > best_C[0] + min_delta:
                best_C[0] = selection_score
                best_C[1] = epoch
                local_best = Path(exp_id) / "best_model.pt"
                torch.save(model.state_dict(), local_best)
                if checkpoint_paths is not None:
                    _copy_best_to_drive(
                        local_best,
                        checkpoint_paths["best"]
                    )
                improved = True

        if improved:
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1




        all_train_loss.append(train_loss)
        all_val_loss.append(val_loss)
        C_indexes.append(C)
        ibs_scores.append(ibs)
        ctd_scores.append(ctd)
        lrs += epoch_lrs

        print('Train loss:', train_loss)
        print('Val loss :', val_loss)
        print('Val C    :', C)
        print('Val C-td :', ctd)
        print('Val IBS  :', ibs)
        if len(lrs) > 0:
            print('LR        :', lrs[-1])

        # Plotting
        plt.figure()
        plt.plot(all_train_loss, label='Train', color='blue')
        plt.plot(all_val_loss, label='Val', color='red')
        plt.legend()
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.title('Model loss')
        plt.savefig(f'{exp_id}/loss.png')
        plt.close()

        plt.figure()
        plt.plot(C_indexes, label='C (higher is better)', color='green')
        plt.plot(ibs_scores, label='IBS (lower is better)', color='purple')
        plt.xlabel('Epoch')
        plt.ylabel('Score')
        plt.legend()
        plt.title('Evaluation metrics')
        plt.savefig(f'{exp_id}/scores.png')
        plt.close()

        plt.figure()
        plt.plot(lrs, label='lr', color='orange')
        plt.xlabel('Iteration')
        plt.ylabel('LR')
        plt.title('Learning rate')
        plt.savefig(f'{exp_id}/lr.png')
        plt.close()

        with open(f'{exp_id}/best.txt', 'w') as f:
            f.write(f'Best Loss: {best_loss[0]} at epoch {best_loss[1]}\n')
            f.write(f'Best validation selection score (C-td for Cox): {best_C[0]} at epoch {best_C[1]}')

        # Keep one lightweight local last-model file.
        torch.save(
            model.state_dict(),
            f"{exp_id}/last_model.pt"
        )

        # Keep exactly one resumable checkpoint for this stage on Drive.
        # It is overwritten after every epoch.
        if checkpoint_paths is not None:
            _save_current_checkpoint(
                checkpoint_paths["current"],
                epoch,
                model,
                optim,
                best_loss,
                best_C,
                epochs_without_improvement,
                all_train_loss,
                all_val_loss,
                C_indexes,
                ibs_scores,
                ctd_scores,
                lrs,
                train_generator,
                cosine_scheduler=cosine_scheduler,
                warmup_scheduler=warmup_scheduler,
            )

        if epochs_without_improvement >= patience:
            print(
                f"Early stopping at epoch {epoch + 1}. "
                f"No meaningful validation improvement for "
                f"{patience} consecutive epochs."
            )
            break

    # The marker is written only if training exits normally.
    # If the runtime crashes, it is not created and the next run resumes
    # from current_checkpoint.pt.
    if checkpoint_paths is not None:
        managed = os.environ.get('CA_V2_PIPELINE_ID')
        if managed:
            committed, receipt = latest_checkpoint(checkpoint_paths['stage_dir'], managed)
            if committed is None or not checkpoint_paths['best'].exists():
                raise RuntimeError('No committed epoch/best model; refusing completion')
            atomic_json(checkpoint_paths['stage_dir']/'training_complete.json',
                        {'protocol': PIPELINE_PROTOCOL, 'stage_identity': managed,
                         'epoch': receipt['epoch'], 'checkpoint_sha256': receipt['sha256'],
                         'best_sha256': digest(checkpoint_paths['best'])})
        checkpoint_paths["completed"].write_text(
            "completed\n"
        )
        print(
            "Stage completed. Persistent best:",
            checkpoint_paths["best"]
        )
        print(
            "Persistent current checkpoint:",
            checkpoint_paths["current"]
        )


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="config", required=False, help="config")
    arguments = parser.parse_args()

    with open(arguments.config, 'r') as f:
        cfg = yaml.load(f, yaml.Loader)

    if os.environ.get('CA_V2_PIPELINE_ID'):
        managed_stage = Path(os.environ['JAMIA_CHECKPOINT_DIR']) / _safe_stage_name(os.environ['JAMIA_STAGE_NAME'])
        with workspace_lock(managed_stage):
            train_model(cfg)
    else:
        train_model(cfg)
