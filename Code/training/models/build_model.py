import torch
from collections import OrderedDict

from .modules import OutputHead, DualHeadedProjection, FullModel
from .models import MRIEncoder, XRayEncoder2D


def prepare_model(
    mri_out=128,
    head_hid=200,
    dropout=0.5,
    head_out=3,
    expansion=8,
    norm_type='Instance',
    activation='relu',
    head_type='Dual',
    encoder_type='mri',
    use_clinical=True,
):

    assert head_type in ['Dual', 'Single'], (
    f'Expected head_type in [Dual, Single], got {head_type}'
    )

    assert encoder_type in ['mri', 'xray2d'], (
        f'Expected encoder_type in [mri, xray2d], got {encoder_type}'
    )

    if encoder_type == 'xray2d':
        image_embedding_model = XRayEncoder2D(
            in_channel=1,
            feat_dim=mri_out,
            expansion=max(1, expansion),
            norm_type=norm_type,
            activation=activation,
            dropout=dropout
        )
    else:
        image_embedding_model = MRIEncoder(
            in_channel=1,
            feat_dim=mri_out,
            expansion=expansion,
            norm_type=norm_type,
            activation=activation,
            dropout=dropout
        )

    if head_type == 'Single':
        head = OutputHead(
            in_dim=mri_out,
            n_hid=head_hid,
            out_dim=head_out
        )
    else:
        head = DualHeadedProjection(
            in_dim=mri_out,
            n_hid=head_hid,
            proj_dim=head_out
        )

    return FullModel(
        image_embedding_model,
        head,
        feat_dim=mri_out,
        use_clinical=use_clinical,
    )


def load_weights(model, weights_path, strict=True):
    state_dict = torch.load(weights_path, map_location="cpu")
    new_dict = OrderedDict()

    for key, value in state_dict.items():
        if key.startswith("module."):
            key = key.replace("module.", "")
        new_dict[key] = value

    model.load_state_dict(new_dict, strict=strict)
    return model
