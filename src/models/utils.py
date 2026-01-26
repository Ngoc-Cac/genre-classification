import yaml

from torch import nn

from .structs import ACT_FN as _VALID_ACT_FNS, POOLING_TYPES
from .blocks import Bottleneck, Conv1D, Conv2D, MLP

from typing import get_args, Iterable, Literal, TypeAlias


_BACKBONE_TYPES: TypeAlias = Literal['cnn', 'resnet']
_VALID_BACKBONES = get_args(_BACKBONE_TYPES)

_VALID_ACT_FNS = tuple(_VALID_ACT_FNS.keys())
_ACT_FN: TypeAlias = Literal[*_VALID_ACT_FNS]


def parse_model(
    config_file: str,
    input_channel: int,
    num_classes: int,
    use_1d_conv: bool = False,
) -> tuple[nn.Module, nn.Module]:
    with open(config_file, encoding='utf-8') as config_file:
        model_config = yaml.safe_load(config_file)

    backbone_conf, head_conf = model_config['backbone'], model_config['head']

    n_layers = len(backbone_conf['inner_channels'])
    if not isinstance(backbone_conf['kernel_size'], list):
        backbone_conf['kernel_size'] = [backbone_conf['kernel_size']] * n_layers
    elif not use_1d_conv and len(backbone_conf['kernel_size']) == 2:
        backbone_conf['kernel_size'] = [backbone_conf['kernel_size']] * n_layers

    if not isinstance(backbone_conf['stride'], list):
        backbone_conf['stride'] = [backbone_conf['stride']] * n_layers
    elif not use_1d_conv and len(backbone_conf['stride']) == 2:
        backbone_conf['stride'] = [backbone_conf['stride']] * n_layers

    if not isinstance(backbone_conf['padding'], list):
        backbone_conf['padding'] = [backbone_conf['padding']] * n_layers
    elif not use_1d_conv and len(backbone_conf['padding']) == 2:
        backbone_conf['padding'] = [backbone_conf['padding']] * n_layers

    _validate_model_config(model_config)

    return (
        build_backbone_net(
            backbone_conf['type'], input_channel,
            backbone_conf['inner_channels'], backbone_conf['is_downsampled'],
            backbone_conf['kernel_size'],
            backbone_conf['stride'], backbone_conf['padding'],
            use_1d_conv=use_1d_conv,
            activation_fn=backbone_conf['activation'],
            pooling_type=backbone_conf['pooling_type']
        ),
        MLP(
            backbone_conf['inner_channels'][-1],
            num_classes, head_conf['hidden_dims'],
            head_conf['dropout_probs'],
            activation_fn=head_conf['activation']
        )
    )


def build_backbone_net(
    backbone_type: _BACKBONE_TYPES,
    in_channels: int,
    inner_channels: Iterable[int],
    downsampling_rates: Iterable[int],
    kernel_sizes: Iterable[int],
    strides: Iterable[int],
    paddings: Iterable[int | str],
    *,
    use_1d_conv: bool = False,
    activation_fn: _ACT_FN = 'relu',
    pooling_type: Literal['max', 'average'] = 'average',
) -> nn.Module:
    backbone = nn.Sequential()
    conv = Conv1D if use_1d_conv else Conv2D
    pooling = POOLING_TYPES[pooling_type][1 if use_1d_conv else 2]
    layer_iter = zip(
        inner_channels, downsampling_rates,
        kernel_sizes, strides, paddings,
        strict=True
    )
    for layer, configs in enumerate(layer_iter):
        out_channels, downsample, kern_size, stride, pad = configs

        if backbone_type == 'cnn':
            block_name = f'conv_{layer}'
            block = conv(
                in_channels, out_channels, kern_size, stride, pad,
                activation_fn=activation_fn
            )
        elif backbone_type == 'resnet':
            block_name = f'bottleneck_{layer}'
            block = Bottleneck(
                in_channels, out_channels // in_channels,
                kern_size, stride=(2 if downsample else 1),
                activation_fn=activation_fn
            )

        backbone.add_module(block_name, block)
        if downsample and backbone_type == 'cnn':
            backbone.add_module(
                f"{pooling_type}_pooling_{layer}",
                pooling(2)
            )

        in_channels = out_channels
    return backbone


def _validate_positive_int(item, item_name: str):
    if not isinstance(item, int):
        type_ = type(item)
        raise TypeError(
            f"Found invalid type {type_} for the {item_name}! "
            f"{item_name.capitalize()} must be a positive interger."
        )
    elif item <= 0:
        raise ValueError(
            f"Found non-positive value for the {item_name}! "
            f"{item_name.capitalize()} must be a positive interger."
        )


def _validate_proba(item, item_name: str):
    if not isinstance(item, int | float):
        type_ = type(item)
        raise TypeError(
            f"Found invalid type {type_} for the {item_name} probability! "
            "Must be a number between 0 and 1."
        )
    elif not 0 <= item <= 1:
        raise ValueError(
            f"Found invalid value for the {item_name} probability! "
            "Must be a number between 0 and 1."
        )


def _validate_model_config(model_config: dict):
    if 'backbone' not in model_config:
        raise KeyError("Config file is missing the backbone configuration!")
    elif 'head' not in model_config:
        raise KeyError("Config file is missing the head configuration!")

    backbone = model_config['backbone']
    if backbone['type'] not in _VALID_BACKBONES:
        raise ValueError(
            f"Found invalid backbone type '{backbone['type']}'! "
            f"Backbone type must be one of {_VALID_BACKBONES}."
        )
    if backbone['activation'] not in _VALID_ACT_FNS:
        raise ValueError(
            f"Found invalid activation function '{backbone['activation']}'! "
            f"Activation function must be one of {_VALID_ACT_FNS}."
        )

    lens = (
        len(backbone['inner_channels']),
        len(backbone['is_downsampled']),
        len(backbone['kernel_size']),
        len(backbone['stride']),
        len(backbone['padding'])
    )
    if not all(i == lens[0] for i in lens):
        raise ValueError(
            "inner_channels, is_downsampled, kernel_size, stride and padding"
            f"must have the same length! Found lengths: {lens}"
        )

    head = model_config['head']
    if head['activation'] not in _VALID_ACT_FNS:
        raise ValueError(
            f"Found invalid activation function {head['activation']}! "
            f"Activation function must be one of {_VALID_ACT_FNS}."
        )

    if not len(head['hidden_dims']) == len(head['dropout_probs']):
        lens = (len(head['hidden_dims']), len(head['dropout_probs']))
        raise ValueError(
            "hidden_dims and dropout_probs must have "
            f"the same length! Found lengths: {lens}"
        )

    for dim, prob in zip(head['hidden_dims'], head['dropout_probs']):
        _validate_positive_int(dim, 'hidden dimension of linear layers')
        _validate_proba(prob, "dropout")
