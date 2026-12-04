import os
import argparse
import json
import random
import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader
from scipy.stats import gaussian_kde
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from datasets.oai_2d import OAI_2D
from models.build_model import prepare_model, load_weights
from lib.Loss import CoxLoss
import lib.train_utils as train_utils
from sksurv.metrics import concordance_index_censored
from pycox.evaluation import EvalSurv
from survival_metrics import evaluate_survival, breslow_survival
import scipy.integrate




if not hasattr(scipy.integrate, "simps") and hasattr(
    scipy.integrate, "simpson"
):
    def simps(y, x=None, dx=1.0, axis=-1, even="avg"):
        return scipy.integrate.simpson(
            y,
            x=x,
            dx=dx,
            axis=axis
        )

    scipy.integrate.simps = simps




DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
PIN_MEMORY = DEVICE.startswith("cuda")




def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % (2 ** 32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)




def save_metrics_json(out_path, metrics):
    os.makedirs(
        os.path.dirname(out_path),
        exist_ok=True
    )

    with open(out_path, "w") as f:
        json.dump(
            metrics,
            f,
            indent=2
        )




def build_dataset(
    csv_path,
    image_size,
    seed=42
):

    last_error = None

    for mode in [
        "Train",
        "Val",
        "Test"
    ]:

        try:

            ds = OAI_2D(
                csv_path=csv_path,
                mode=mode,
                image_size=image_size,
                seed=seed
            )

            return ds, mode

        except Exception as ex:

            last_error = ex
            continue

    raise RuntimeError(
        f"Cannot build OAI_2D for csv={csv_path}. "
        f"Tried Train/Val/Test. "
        f"Last error: {last_error}"
    )



# Utility: extract log-risk from model output
#
# IMPORTANT:
# FullModel calls this output "hazard_ratio", but the CoxLoss
# treats it as theta / log-risk and applies exp(theta).
#
# Therefore:
#   model output = log-risk
#   hazard ratio = exp(log-risk)

def extract_log_risk(out):

    if isinstance(out, (tuple, list)):

        if len(out) == 0:
            raise RuntimeError(
                "Model returned an empty tuple/list."
            )

        out = out[0]

    return out




@torch.no_grad()
def collect_log_risk_times_events(
    model,
    loader,
    image_size
):

    model.eval()

    augmenter = train_utils.BatchedAugment2D(
        image_size=image_size,
        use_hflip=False
    )

    risks = []
    times = []
    events = []

    for batch in loader:

        img, label, e, t, extra = (
            train_utils._parse_batch(batch)
        )



        if torch.is_tensor(e):
            events += (
                e.detach()
                .cpu()
                .view(-1)
                .tolist()
            )
        else:
            events += list(
                np.asarray(e).reshape(-1)
            )

        if torch.is_tensor(t):
            times += (
                t.detach()
                .cpu()
                .view(-1)
                .tolist()
            )
        else:
            times += list(
                np.asarray(t).reshape(-1)
            )


        img = augmenter(
            img,
            mode="eval"
        ).to(DEVICE)


        out = model(
            img,
            return_type="hazard_ratio",
            extra=extra
        )

        log_risk = extract_log_risk(out)

        risks += (
            log_risk
            .detach()
            .cpu()
            .view(-1)
            .tolist()
        )

    return (
        np.asarray(risks, dtype=float),
        np.asarray(times, dtype=float),
        np.asarray(events, dtype=int)
    )


def breslow_baseline_survival(
    times,
    events,
    hazard_ratio
):

    times = np.asarray(
        times,
        dtype=float
    )

    events = np.asarray(
        events,
        dtype=int
    )

    hazard_ratio = np.asarray(
        hazard_ratio,
        dtype=float
    )

    event_times = np.sort(
        np.unique(
            times[events == 1]
        )
    )

    if event_times.size == 0:

        grid = np.array(
            [
                np.max(times)
                if times.size
                else 1.0
            ],
            dtype=float
        )

        return (
            grid,
            np.ones_like(
                grid,
                dtype=float
            )
        )

    H0 = 0.0
    H0_values = []
    kept_times = []

    for tj in event_times:

        dj = np.sum(
            (times == tj)
            &
            (events == 1)
        )

        if dj == 0:
            continue

        at_risk = (
            times >= tj
        )

        denominator = np.sum(
            hazard_ratio[at_risk]
        )

        if denominator <= 0:
            continue

        H0 += (
            dj / denominator
        )

        kept_times.append(tj)
        H0_values.append(H0)

    kept_times = np.asarray(
        kept_times,
        dtype=float
    )

    H0_values = np.asarray(
        H0_values,
        dtype=float
    )

    S0 = np.exp(
        -H0_values
    )

    return (
        kept_times,
        S0
    )


def make_survival_dataframe(
    hazard_ratio,
    base_grid,
    S0_grid
):

    base_grid = np.asarray(
        base_grid,
        dtype=float
    )

    S0 = np.asarray(
        S0_grid,
        dtype=float
    ).reshape(-1, 1)

    hazard_ratio = np.asarray(
        hazard_ratio,
        dtype=float
    ).reshape(1, -1)

    S0 = np.clip(
        S0,
        1e-12,
        1.0
    )

    hazard_ratio = np.clip(
        hazard_ratio,
        1e-12,
        1e12
    )

    survival = np.power(
        S0,
        hazard_ratio
    )

    return pd.DataFrame(
        survival,
        index=base_grid
    )



@torch.no_grad()
def compute_test_loss(
    model,
    loader,
    image_size
):

    model.eval()

    augmenter = train_utils.BatchedAugment2D(
        image_size=image_size,
        use_hflip=False
    )

    criterion = CoxLoss()

    running_loss = 0.0

    for batch in loader:

        img, label, e, t, extra = (
            train_utils._parse_batch(batch)
        )

        img = augmenter(
            img,
            mode="eval"
        ).to(DEVICE)

        if torch.is_tensor(e):
            e = e.to(DEVICE)

        if torch.is_tensor(t):
            t = t.to(DEVICE)

        out = model(
            img,
            return_type="hazard_ratio",
            extra=extra
        )

        log_risk = extract_log_risk(out)

        loss = criterion(
            log_risk,
            t,
            e
        )

        running_loss += float(
            loss.item()
        )

    return (
        running_loss
        /
        max(1, len(loader))
    )



def enable_mc_dropout(model):

    model.eval()

    for module in model.modules():

        if isinstance(
            module,
            torch.nn.Dropout
        ):
            module.train()


@torch.no_grad()
def collect_mc_statistics(
    model,
    loader,
    image_size,
    T=30
):

    enable_mc_dropout(model)

    augmenter = train_utils.BatchedAugment2D(
        image_size=image_size,
        use_hflip=False
    )

    all_means = []
    all_sds = []

    for batch in loader:

        img, label, e, t, extra = (
            train_utils._parse_batch(batch)
        )

        img = augmenter(
            img,
            mode="eval"
        ).to(DEVICE)

        predictions = []

        for _ in range(T):

            out = model(
                img,
                return_type="hazard_ratio",
                extra=extra
            )

            log_risk = extract_log_risk(out)

            predictions.append(
                log_risk
                .detach()
                .cpu()
                .view(-1)
                .numpy()
            )

        predictions = np.stack(
            predictions,
            axis=0
        )

        mean_prediction = (
            predictions.mean(axis=0)
        )

        sd_prediction = (
            predictions.std(
                axis=0,
                ddof=0
            )
        )

        all_means.append(
            mean_prediction
        )

        all_sds.append(
            sd_prediction
        )

    # restore deterministic evaluation mode
    model.eval()

    return (
        np.concatenate(
            all_means,
            axis=0
        ),
        np.concatenate(
            all_sds,
            axis=0
        )
    )


def plot_sd_hist(
    sds,
    out_png,
    color="green",
    title="MC Dropout Uncertainty"
):

    sds = np.asarray(
        sds,
        dtype=float
    )

    sds = sds[
        np.isfinite(sds)
    ]

    plt.figure(
        figsize=(7, 5)
    )

    plt.hist(
        sds,
        bins=30,
        alpha=0.85,
        color=color,
        edgecolor="black",
        density=True
    )

    # KDE only if there is enough variation
    if (
        len(sds) > 2
        and
        np.std(sds) > 0
    ):

        kde = gaussian_kde(
            sds
        )

        x = np.linspace(
            sds.min(),
            sds.max(),
            300
        )

        plt.plot(
            x,
            kde(x),
            linewidth=2
        )

    plt.title(title)

    plt.xlabel(
        "MC Dropout SD of predicted log-risk"
    )

    plt.ylabel(
        "Density"
    )

    plt.tight_layout()

    plt.savefig(
        out_png,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()



@torch.no_grad()
def collect_embeddings(
    model,
    loader,
    image_size
):

    model.eval()

    augmenter = train_utils.BatchedAugment2D(
        image_size=image_size,
        use_hflip=False
    )

    embeddings = []
    times = []
    events = []

    for batch in loader:

        img, label, e, t, extra = (
            train_utils._parse_batch(batch)
        )

        img = augmenter(
            img,
            mode="eval"
        ).to(DEVICE)

        z = model(
            img,
            # Fused representation immediately before the survival head.
            return_type="features",
            extra=extra
        )

        if isinstance(
            z,
            (tuple, list)
        ):
            z = z[0]

        embeddings.append(
            z.detach()
            .cpu()
            .numpy()
        )

        if torch.is_tensor(e):
            events.append(
                e.detach()
                .cpu()
                .view(-1)
                .numpy()
            )
        else:
            events.append(
                np.asarray(e)
                .reshape(-1)
            )

        if torch.is_tensor(t):
            times.append(
                t.detach()
                .cpu()
                .view(-1)
                .numpy()
            )
        else:
            times.append(
                np.asarray(t)
                .reshape(-1)
            )

    return (
        np.concatenate(embeddings),
        np.concatenate(times),
        np.concatenate(events)
    )


def plot_tsne(
    embeddings,
    events,
    out_png,
    seed=42
):

    tsne = TSNE(
        n_components=2,
        perplexity=30,
        init="pca",
        learning_rate="auto",
        random_state=seed
    )

    X = tsne.fit_transform(
        embeddings
    )

    plt.figure(
        figsize=(7, 6)
    )

    event_mask = (
        events == 1
    )

    plt.scatter(
        X[~event_mask, 0],
        X[~event_mask, 1],
        s=8,
        alpha=0.6,
        label="Censored"
    )

    plt.scatter(
        X[event_mask, 0],
        X[event_mask, 1],
        s=8,
        alpha=0.6,
        label="Event"
    )

    plt.legend()

    plt.title(
        "t-SNE of learned representations"
    )

    plt.tight_layout()

    plt.savefig(
        out_png,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


def find_last_conv2d(module):

    last_layer = None

    for m in module.modules():

        if isinstance(
            m,
            torch.nn.Conv2d
        ):
            last_layer = m

    return last_layer


def slice_extra(
    extra,
    index
):

    if not isinstance(
        extra,
        dict
    ):
        return None

    sliced = {}

    for key, value in extra.items():

        if torch.is_tensor(value):

            if value.dim() == 0:
                sliced[key] = value
            else:
                sliced[key] = (
                    value[index:index + 1]
                )

        else:

            try:
                sliced[key] = value[
                    index:index + 1
                ]

            except Exception:
                sliced[key] = value

    return sliced


class ModelForGradCAM(torch.nn.Module):

    def __init__(self, base_model):

        super().__init__()

        self.base_model = (
            base_model
        )

        self.extra = None

    def set_extra(self, extra):

        self.extra = extra

    def forward(self, x):

        out = self.base_model(
            x,
            return_type="hazard_ratio",
            extra=self.extra
        )

        return extract_log_risk(out)


class RiskTarget:

    def __call__(
        self,
        model_output
    ):

        if model_output.ndim == 2:
            model_output = (
                model_output[:, 0]
            )

        return model_output


def make_gradcam_grid(
    model,
    loader,
    out_png,
    image_size,
    n=6
):

    try:

        from pytorch_grad_cam import (
            GradCAMPlusPlus
        )

        from pytorch_grad_cam.utils.image import (
            show_cam_on_image
        )

    except Exception as ex:

        raise RuntimeError(
            "pytorch-grad-cam is not installed."
        ) from ex

    model.eval()

    augmenter = train_utils.BatchedAugment2D(
        image_size=image_size,
        use_hflip=False
    )


    target_layer = None

    if (
        hasattr(
            model,
            "image_embedding_model"
        )
        and
        hasattr(
            model.image_embedding_model,
            "conv"
        )
    ):

        target_layer = (
            find_last_conv2d(
                model
                .image_embedding_model
                .conv
            )
        )

    if target_layer is None:

        target_layer = (
            find_last_conv2d(
                model
            )
        )

    if target_layer is None:

        raise RuntimeError(
            "Could not locate Conv2d layer "
            "for Grad-CAM++."
        )

    print(
        "[GradCAM++] target layer:",
        target_layer
    )

    cam_model = (
        ModelForGradCAM(model)
    )

    cam = GradCAMPlusPlus(
        model=cam_model,
        target_layers=[
            target_layer
        ]
    )

    def to_rgb01(img_1ch):

        x = (
            img_1ch
            .detach()
            .cpu()
            .float()
        )

        x = (
            x - x.min()
        ) / (
            x.max()
            - x.min()
            + 1e-8
        )

        x = x.squeeze(0)

        x = (
            x.unsqueeze(-1)
            .repeat(
                1,
                1,
                3
            )
        )

        return x.numpy()

    images = []

    count = 0

    for batch in loader:

        img, label, e, t, extra = (
            train_utils._parse_batch(batch)
        )

        img = augmenter(
            img,
            mode="eval"
        ).to(DEVICE)

        batch_size = img.shape[0]

        for i in range(batch_size):

            xi = img[
                i:i + 1
            ]

            # IMPORTANT:
            # For multimodal models Grad-CAM++
            # now uses the clinical covariates of
            # the same patient.
            extra_i = slice_extra(
                extra,
                i
            )

            cam_model.set_extra(
                extra_i
            )

            grayscale_cam = cam(
                input_tensor=xi,
                targets=[
                    RiskTarget()
                ]
            )[0]

            rgb = to_rgb01(
                xi[0]
            )

            visualization = (
                show_cam_on_image(
                    rgb,
                    grayscale_cam,
                    use_rgb=True
                )
            )

            images.append(
                visualization
            )

            count += 1

            if count >= n:
                break

        if count >= n:
            break

    cols = min(
        3,
        len(images)
    )

    rows = int(
        np.ceil(
            len(images)
            /
            cols
        )
    )

    plt.figure(
        figsize=(
            4 * cols,
            4 * rows
        )
    )

    for k, image in enumerate(
        images
    ):

        plt.subplot(
            rows,
            cols,
            k + 1
        )

        plt.imshow(
            image
        )

        plt.axis(
            "off"
        )

    plt.tight_layout()

    plt.savefig(
        out_png,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()



def create_age_group_code(age):

    age = pd.to_numeric(
        age,
        errors="coerce"
    )

    conditions = [
        age <= 50,
        (age > 50) & (age <= 64),
        (age >= 65) & (age <= 79),
        age >= 80
    ]

    choices = [
        0,
        1,
        2,
        3
    ]

    return np.select(
        conditions,
        choices,
        default=-1
    )




def main():

    parser = argparse.ArgumentParser()


    parser.add_argument(
        "--exp",
        type=str,
        required=True,
        help=(
            "Experiment directory containing "
            "best_model.pt"
        )
    )

    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help=(
            "YAML config used for this experiment."
        )
    )


    parser.add_argument(
        "--train_csv",
        type=str,
        default=None
    )

    parser.add_argument(
        "--test_csv",
        type=str,
        default=None
    )

    parser.add_argument(
        "--out_dir",
        type=str,
        default=None
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42
    )


    parser.add_argument(
        "--uncertainty",
        action="store_true"
    )

    parser.add_argument(
        "--mc_T",
        type=int,
        default=30
    )

    parser.add_argument(
        "--hist_color",
        type=str,
        default="green"
    )

    parser.add_argument(
        "--tsne",
        action="store_true"
    )

    parser.add_argument(
        "--save_embeddings",
        action="store_true",
        help="Save pre-survival-head features and aligned metadata (no dimensionality reduction)."
    )
    parser.add_argument("--method_name", type=str, default="", help="Method label stored with embedding exports.")

    parser.add_argument(
        "--gradcam",
        action="store_true"
    )

    parser.add_argument(
        "--cam_n",
        type=int,
        default=6
    )

    args = parser.parse_args()



    set_seed(
        args.seed
    )

 

    with open(
        args.config,
        "r"
    ) as f:

        cfg = yaml.safe_load(
            f
        )

    use_clinical = bool(
        cfg["model"].get(
            "use_clinical",
            True
        )
    )

    image_size = int(
        cfg["data"].get(
            "image_size",
            224
        )
    )

    batch_size = int(
        cfg["data"].get(
            "batch_size",
            32
        )
    )

    num_workers = int(
        cfg["data"].get(
            "workers",
            0
        )
    )

    train_csv = (
        args.train_csv
        if args.train_csv is not None
        else cfg["data"]["train_csv"]
    )

    test_csv = (
        args.test_csv
        if args.test_csv is not None
        else cfg["data"]["test_csv"]
    )

    print(
        "\n====================================="
    )

    print(
        "UNIFIED TEST EVALUATION"
    )

    print(
        "====================================="
    )

    print(
        f"Config        : {args.config}"
    )

    print(
        f"use_clinical  : {use_clinical}"
    )

    print(
        f"Image size    : {image_size}"
    )

    print(
        f"Batch size    : {batch_size}"
    )

    print(
        f"Workers       : {num_workers}"
    )

    print(
        f"Device        : {DEVICE}"
    )

    print(
        f"Seed          : {args.seed}"
    )

    print(
        "=========\n"
    )



    exp_dir = args.exp

    weights = os.path.join(
        exp_dir,
        "best_model.pt"
    )

    if not os.path.exists(
        weights
    ):

        raise FileNotFoundError(
            f"Weight file not found: {weights}"
        )

    out_dir = (
        args.out_dir
        if args.out_dir is not None
        else exp_dir
    )

    for filename in (f'test_predictions_seed{args.seed}.csv', f'test_survival_probabilities_seed{args.seed}.csv', f'metrics_seed{args.seed}.json'):
        if os.path.exists(os.path.join(out_dir, filename)):
            raise FileExistsError(f'Refusing to overwrite evaluation artifact: {filename}; choose a fresh --out_dir')

    os.makedirs(
        out_dir,
        exist_ok=True
    )


    train_ds, train_mode = (
        build_dataset(
            train_csv,
            image_size,
            seed=args.seed
        )
    )

    test_ds, test_mode = (
        build_dataset(
            test_csv,
            image_size,
            seed=args.seed
        )
    )

    eval_generator = torch.Generator()
    eval_generator.manual_seed(args.seed)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        drop_last=False,
        pin_memory=PIN_MEMORY,
        generator=eval_generator,
        worker_init_fn=seed_worker
    )

    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        drop_last=False,
        pin_memory=PIN_MEMORY,
        generator=eval_generator,
        worker_init_fn=seed_worker
    )

 

    model = prepare_model(

        mri_out=cfg["model"]["mri_out"],

        expansion=cfg["model"][
            "expansion"
        ],

        activation=cfg["model"][
            "activation"
        ],

        head_out=cfg["model"][
            "head_out"
        ],

        head_hid=cfg["model"][
            "head_hid"
        ],

        head_type=cfg["model"][
            "head_type"
        ],

        dropout=cfg["model"][
            "dropout"
        ],

        encoder_type=cfg[
            "model"
        ].get(
            "encoder_type",
            "mri"
        ),

        use_clinical=use_clinical
    )

    model = load_weights(
        model,
        weights
    )

    model.to(
        DEVICE
    )

    model.eval()

    

    (
        train_log_risk,
        train_times,
        train_events
    ) = collect_log_risk_times_events(
        model,
        train_loader,
        image_size
    )

    (
        test_log_risk,
        test_times,
        test_events
    ) = collect_log_risk_times_events(
        model,
        test_loader,
        image_size
    )


    train_hazard_ratio = np.exp(
        np.clip(
            train_log_risk,
            -50,
            50
        )
    )

    test_hazard_ratio = np.exp(
        np.clip(
            test_log_risk,
            -50,
            50
        )
    )

    # C-index


    (
        C,
        _,
        _,
        _,
        _
    ) = concordance_index_censored(

        test_events.astype(
            bool
        ),

        test_times.astype(
            float
        ),

        test_log_risk.astype(
            float
        )
    )


    surv_df = breslow_survival(train_times, train_events, train_log_risk, test_log_risk)


    surv_path = os.path.join(
        out_dir,
        f"test_survival_probabilities_seed{args.seed}.csv"
    )

    surv_df.to_csv(
        surv_path
    )

    print(
        f"[Saved] {surv_path}"
    )



    audited_metrics = evaluate_survival(
        train_times, train_events, test_times, test_events,
        test_log_risk, surv_df
    )
    # One shared implementation is used by every neural model. IPCW censoring
    # is fitted on the training cohort and the prespecified grid is 1--95 months.
    C = audited_metrics["cindex"]
    ctd = audited_metrics["ctd"]
    ibs = audited_metrics["ibs"]


    test_loss = float(
        compute_test_loss(
            model,
            test_loader,
            image_size
        )
    )



    print(
        f"Train CSV     : "
        f"{train_csv} "
        f"(mode={train_mode})"
    )

    print(
        f"Test CSV      : "
        f"{test_csv} "
        f"(mode={test_mode})"
    )

    print(
        f"Weights       : {weights}"
    )

    print(
        f"Out dir       : {out_dir}"
    )

    print(
        f"use_clinical  : {use_clinical}"
    )

    print(
        "-----"
    )

    print(
        "Test C-index  :",
        float(C)
    )

    print(
        "Test C-td     :",
        float(ctd)
    )

    print(
        "Test IBS      :",
        float(ibs)
    )

    print(
        "Test loss     :",
        float(test_loss)
    )



    test_meta = (
        test_ds.df
        .reset_index(drop=True)
        .copy()
    )

    if len(test_meta) != len(
        test_log_risk
    ):

        raise RuntimeError(
            "Prediction count mismatch: "
            f"{len(test_log_risk)} predictions "
            f"vs {len(test_meta)} test rows."
        )

    pred_df = pd.DataFrame()



    if "id" in test_meta.columns:
        pred_df["id"] = (
            test_meta["id"].values
        )

    if "knee" in test_meta.columns:
        pred_df["knee"] = (
            test_meta["knee"].values
        )



    pred_df[
        "time_to_event_m"
    ] = test_times

    pred_df[
        "event_indicator"
    ] = test_events

 

    for col in [
        "baseline_kl",
        "age",
        "bmi",
        "sex_male"
    ]:

        if col in test_meta.columns:

            pred_df[col] = (
                test_meta[col]
                .values
            )

  

    if (
        "age_group_code"
        in test_meta.columns
    ):

        pred_df[
            "age_group_code"
        ] = (
            test_meta[
                "age_group_code"
            ].values
        )

    elif "age" in pred_df.columns:

        pred_df[
            "age_group_code"
        ] = create_age_group_code(
            pred_df["age"]
        )

 

    pred_df[
        "log_risk"
    ] = test_log_risk

    pred_df[
        "hazard_ratio"
    ] = test_hazard_ratio



    if args.uncertainty:

        print(
            "\nRunning MC Dropout..."
        )

        (
            mc_mean,
            mc_sd
        ) = collect_mc_statistics(

            model,

            test_loader,

            image_size,

            T=int(
                args.mc_T
            )
        )

        if len(mc_sd) != len(
            pred_df
        ):

            raise RuntimeError(
                "MC Dropout prediction count "
                "does not match test set."
            )

        pred_df[
            "mc_mean_log_risk"
        ] = mc_mean

        pred_df[
            "mc_sd_log_risk"
        ] = mc_sd

        uncertainty_png = (
            os.path.join(
                out_dir,
                "uncertainty_sd_hist.png"
            )
        )

        plot_sd_hist(
            mc_sd,
            uncertainty_png,
            color=args.hist_color
        )

        print(
            f"[Saved] {uncertainty_png}"
        )


    prediction_path = (
        os.path.join(
            out_dir,
            f"test_predictions_seed"
            f"{args.seed}.csv"
        )
    )

    pred_df.to_csv(
        prediction_path,
        index=False
    )

    print(
        f"[Saved] {prediction_path}"
    )


    metrics = {

        "seed":
            int(args.seed),

        "config":
            str(args.config),

        "use_clinical":
            bool(use_clinical),

        "n_train":
            int(len(train_ds)),

        "n_test":
            int(len(test_ds)),

        "n_test_events":
            int(
                np.sum(
                    test_events
                )
            ),

        "test_event_rate":
            float(
                np.mean(
                    test_events
                )
            ),

        "cindex":
            float(C),

        "ctd":
            float(ctd),

        "ibs":
            float(ibs),

        "loss":
            float(test_loss)
    }

    metrics_path = (
        os.path.join(
            out_dir,
            f"metrics_seed"
            f"{args.seed}.json"
        )
    )

    save_metrics_json(
        metrics_path,
        metrics
    )

    print(
        f"[Saved] {metrics_path}"
    )


    # t-SNE
    if args.tsne or args.save_embeddings:

        print(
            "\nGenerating t-SNE..."
        )

        embeddings, tt, ee = (
            collect_embeddings(
                model,
                test_loader,
                image_size
            )
        )

        embedding_meta = pred_df.copy()
        embedding_meta.insert(0, "method", args.method_name)
        embedding_meta["censoring_status"] = 1 - embedding_meta["event_indicator"].astype(int)
        embedding_meta["time_bin"] = pd.cut(
            embedding_meta["time_to_event_m"], bins=[-np.inf, 24, 48, 72, np.inf],
            labels=["<=24", "25-48", "49-72", ">72"]
        ).astype(str)
        feature_columns = [f"embedding_{i:04d}" for i in range(embeddings.shape[1])]
        embedding_df = pd.concat([
            embedding_meta.reset_index(drop=True),
            pd.DataFrame(embeddings, columns=feature_columns)
        ], axis=1)
        embedding_csv = os.path.join(out_dir, f"test_embeddings_seed{args.seed}.csv")
        embedding_npz = os.path.join(out_dir, f"test_embeddings_seed{args.seed}.npz")
        embedding_df.to_csv(embedding_csv, index=False)
        np.savez_compressed(embedding_npz, embeddings=embeddings,
                            method=np.asarray([args.method_name] * len(embedding_meta)),
                            id=embedding_meta.get("id", pd.Series(range(len(embedding_meta)))).to_numpy(),
                            knee=embedding_meta.get("knee", pd.Series([""]*len(embedding_meta))).to_numpy(),
                            event=test_events, time=test_times, risk=test_log_risk)
        print(f"[Saved] {embedding_csv}")
        print(f"[Saved] {embedding_npz}")

    if args.tsne:
        tsne_png = (
            os.path.join(
                out_dir,
                "tsne.png"
            )
        )

        plot_tsne(
            embeddings,
            ee,
            tsne_png,
            seed=args.seed
        )

        print(
            f"[Saved] {tsne_png}"
        )

    
    # Grad-CAM++

    if args.gradcam:

        print(
            "\nGenerating Grad-CAM++..."
        )

        gradcam_png = (
            os.path.join(
                out_dir,
                "gradcamplusplus_grid.png"
            )
        )

        make_gradcam_grid(

            model,

            test_loader,

            gradcam_png,

            image_size=image_size,

            n=int(
                args.cam_n
            )
        )

        print(
            f"[Saved] {gradcam_png}"
        )

    print(
        "\n======"
    )

    print(
        "Evaluation completed successfully."
    )

    print(
        "======="
    )


if __name__ == "__main__":
    main()
