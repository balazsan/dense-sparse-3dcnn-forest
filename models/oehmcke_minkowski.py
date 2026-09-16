"""
oehmcke_minkowski.py
====================
Self-contained extraction of Oehmcke et al.'s MinkowskiEngine SE-ResNet
architecture for forest biomass/volume regression.

Original code from:
    Oehmcke et al. (2024) "Deep point cloud regression for above-ground
    forest biomass estimation from airborne LiDAR."
    Remote Sensing of Environment, 302, 113968.
    https://github.com/DPCR-AGB

Adapted for integration into train.py:
  - Removed torch-points3d framework dependencies
  - Replaced SeparateLinear with 6-head output structure matching DenseIV3:
    [V_tot, H, D, V_pine, V_spruce, V_decid]
  - Species volumes predicted via softmax(logits) * V_tot
  - Input: ME.SparseTensor with coords (B,X,Y,Z) and feats (N,1)
  - Output: (B, 6) tensor in the same format as SparseIV3

Dependencies:
    pip install MinkowskiEngine
    (see Roihu/Mahti installation notes for HPC setup)

Usage in train.py:
    from oehmcke_minkowski import OehmckeMinkowskiSENet50
    model = OehmckeMinkowskiSENet50(in_channels=1).to(device)
"""

import random
from functools import partial

import MinkowskiEngine as ME
import torch
import torch.nn as nn
import torch.nn.functional as F
from MinkowskiEngine import MinkowskiNonlinearity as NL
from MinkowskiEngine import SparseTensor


# =============================================================================
# common.py extracts — MinkowskiDropPath, ConvNormActivation, helpers
# =============================================================================

class MinkowskiDropPath(nn.Module):
    """Drop Path for sparse tensors."""
    def __init__(self, drop_prob: float = 0., scale_by_keep: bool = True):
        super().__init__()
        self.drop_prob = drop_prob
        self.scale_by_keep = scale_by_keep

    def forward(self, x):
        if not self.training:
            return x
        keep_prob = 1 - self.drop_prob
        mask = torch.cat([
            torch.ones(len(_)) if random.uniform(0, 1) > self.drop_prob
            else torch.zeros(len(_)) for _ in x.decomposed_coordinates
        ]).view(-1, 1).to(x.device)
        if keep_prob > 0.0 and self.scale_by_keep:
            mask.div_(keep_prob)
        return SparseTensor(
            x.F * mask,
            coordinate_map_key=x.coordinate_map_key,
            coordinate_manager=x.coordinate_manager)


class MinkowskiLayerNorm(nn.Module):
    """Channel-wise layer normalization for sparse tensors."""
    def __init__(self, normalized_shape, eps=1e-6):
        super().__init__()
        self.ln = nn.LayerNorm(normalized_shape, eps=eps)

    def forward(self, x):
        return SparseTensor(
            self.ln(x.F),
            coordinate_map_key=x.coordinate_map_key,
            coordinate_manager=x.coordinate_manager)


ACTIVATIONS = {
    "relu":    partial(NL.MinkowskiReLU,  inplace=True),
    "elu":     partial(NL.MinkowskiELU,   inplace=True, alpha=0.54),
    "silu":    partial(NL.MinkowskiSiLU,  inplace=True),
    "gelu":    partial(NL.MinkowskiGELU),
}

GLOBAL_POOL = {
    "max":  ME.MinkowskiGlobalMaxPooling,
    "mean": ME.MinkowskiGlobalAvgPooling,
    "sum":  ME.MinkowskiGlobalSumPooling,
}


class ConvNormActivation(nn.Module):
    def __init__(self, input_channels, out_channels, kernel_size, stride,
                 norm_layer, activation_layer, bias, D):
        super().__init__()
        self.conv = ME.MinkowskiConvolution(
            input_channels, out_channels, kernel_size=kernel_size,
            stride=stride, dimension=D, bias=bias)
        self.norm = norm_layer(out_channels)
        self.act  = nn.Identity() if activation_layer is None else activation_layer

    def forward(self, x):
        return self.act(self.norm(self.conv(x)))


# =============================================================================
# resnet_block.py extracts
# =============================================================================

class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, inplanes, planes, act_fn, norm_layer, stride=1,
                 dilation=1, downsample=None, drop_path=0.0, bias=True, dimension=-1):
        super().__init__()
        self.conv1 = ME.MinkowskiConvolution(
            inplanes, planes, kernel_size=3, stride=stride,
            dilation=dilation, dimension=dimension, bias=bias)
        self.norm1 = norm_layer(planes)
        self.conv2 = ME.MinkowskiConvolution(
            planes, planes, kernel_size=3, stride=1,
            dilation=dilation, dimension=dimension, bias=bias)
        self.norm2    = norm_layer(planes)
        self.relu     = act_fn
        self.downsample = downsample if downsample is not None else nn.Identity()
        self.drop_path  = MinkowskiDropPath(drop_path) if drop_path > 0. else nn.Identity()

    def forward(self, x):
        residual = x
        out = self.relu(self.norm1(self.conv1(x)))
        out = self.norm2(self.conv2(out))
        residual = self.downsample(residual)
        out = self.relu(self.drop_path(out) + residual)
        return out


class Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, inplanes, planes, act_fn, norm_layer, stride=1,
                 dilation=1, downsample=None, drop_path=0.0, bias=True, dimension=-1):
        super().__init__()
        self.conv1 = ME.MinkowskiConvolution(
            inplanes, planes, kernel_size=1, dimension=dimension, bias=bias)
        self.norm1 = norm_layer(planes)
        self.conv2 = ME.MinkowskiConvolution(
            planes, planes, kernel_size=3, stride=stride,
            dilation=dilation, dimension=dimension, bias=bias)
        self.norm2 = norm_layer(planes)
        self.conv3 = ME.MinkowskiConvolution(
            planes, planes * self.expansion, kernel_size=1,
            dimension=dimension, bias=bias)
        self.norm3    = norm_layer(planes * self.expansion)
        self.relu     = act_fn
        self.downsample = downsample if downsample is not None else nn.Identity()
        self.drop_path  = MinkowskiDropPath(drop_path) if drop_path > 0. else nn.Identity()

    def forward(self, x):
        residual = x
        out = self.relu(self.norm1(self.conv1(x)))
        out = self.relu(self.norm2(self.conv2(out)))
        out = self.norm3(self.conv3(out))
        residual = self.downsample(residual)
        out = self.relu(self.drop_path(out) + residual)
        return out


# =============================================================================
# senet_block.py extracts
# =============================================================================

class SELayer(nn.Module):
    def __init__(self, channel, act_fn, reduction=16, dimension=-1):
        super().__init__()
        self.fc = nn.Sequential(
            ME.MinkowskiLinear(channel, channel // reduction),
            act_fn,
            ME.MinkowskiLinear(channel // reduction, channel),
            ME.MinkowskiSigmoid())
        self.pooling       = ME.MinkowskiGlobalPooling()
        self.broadcast_mul = ME.MinkowskiBroadcastMultiplication()

    def forward(self, x):
        y = self.pooling(x)
        y = self.fc(y)
        return self.broadcast_mul(x, y)


class SEBasicBlock(BasicBlock):
    def __init__(self, inplanes, planes, act_fn, norm_layer, stride=1,
                 dilation=1, downsample=None, reduction=16, drop_path=0.0,
                 bias=True, dimension=-1):
        super().__init__(inplanes, planes, act_fn, norm_layer, stride=stride,
                         dilation=dilation, downsample=downsample,
                         drop_path=drop_path, bias=bias, dimension=dimension)
        self.se = SELayer(planes, act_fn, reduction=reduction, dimension=dimension)

    def forward(self, x):
        residual = x
        out = self.relu(self.norm1(self.conv1(x)))
        out = self.norm2(self.conv2(out))
        out = self.se(out)
        residual = self.downsample(residual)
        out = self.relu(self.drop_path(out) + residual)
        return out


class SEBottleneck(Bottleneck):
    def __init__(self, inplanes, planes, act_fn, norm_layer, stride=1,
                 dilation=1, downsample=None, dimension=-1, drop_path=0.0,
                 bias=True, reduction=16):
        super().__init__(inplanes, planes, act_fn, norm_layer, stride=stride,
                         dilation=dilation, downsample=downsample,
                         drop_path=drop_path, bias=bias, dimension=dimension)
        self.se = SELayer(planes * self.expansion, act_fn,
                          reduction=reduction, dimension=dimension)

    def forward(self, x):
        residual = x
        out = self.relu(self.norm1(self.conv1(x)))
        out = self.relu(self.norm2(self.conv2(out)))
        out = self.norm3(self.conv3(out))
        out = self.se(out)
        residual = self.downsample(residual)
        out = self.relu(self.drop_path(out) + residual)
        return out


# =============================================================================
# SENet_orig.py extract — ResNetBase backbone
# =============================================================================

class ResNetBase(nn.Module):
    BLOCK    = None
    LAYERS   = ()
    STRIDES  = ()
    INIT_DIM = 64
    PLANES   = (64, 128, 256, 512)

    def __init__(self, in_channels, out_channels, activation="relu", D=3,
                 first_stride=2, dropout=0.0, drop_path=0.0, bn_momentum=0.1,
                 norm_type="bn", global_pool="mean", bias=True, **kwargs):
        nn.Module.__init__(self)
        self.D    = D
        self.bias = bias
        self.drop_path   = drop_path
        self.bn_momentum = bn_momentum

        self.act_fn = ACTIVATIONS[activation]()
        if norm_type == "bn":
            self.norm_layer = partial(ME.MinkowskiBatchNorm, momentum=bn_momentum)
        elif norm_type == "ln":
            self.norm_layer = MinkowskiLayerNorm
        else:
            raise NotImplementedError(f"norm_type '{norm_type}' not supported; use 'bn' or 'ln'")

        self.inplanes = self.INIT_DIM
        self.blocks = [
            nn.Sequential(
                ConvNormActivation(
                    in_channels, self.inplanes, kernel_size=7,
                    stride=first_stride, D=D, bias=bias,
                    activation_layer=self.act_fn,
                    norm_layer=self.norm_layer),
                ME.MinkowskiMaxPooling(kernel_size=3, stride=2, dimension=D)
            )
        ]
        for planes, n_layers, stride in zip(self.PLANES, self.LAYERS, self.STRIDES):
            self.blocks.append(self._make_layer(self.BLOCK, planes, n_layers, stride=stride))
        self.blocks = nn.ModuleList(self.blocks)

        pool_cls = GLOBAL_POOL[global_pool]
        self.glob_avg = pool_cls()
        if dropout > 0:
            self.glob_avg = nn.Sequential(self.glob_avg, ME.MinkowskiDropout(dropout))

        self.final = ME.MinkowskiLinear(self.inplanes, out_channels, bias=True)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m):
        if isinstance(m, ME.MinkowskiBatchNorm):
            nn.init.constant_(m.bn.weight, 1)
            nn.init.constant_(m.bn.bias,   0)
        if isinstance(m, ME.MinkowskiConvolution):
            nn.init.trunc_normal_(m.kernel, std=.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        if isinstance(m, ME.MinkowskiLinear):
            nn.init.trunc_normal_(m.linear.weight, std=.02)
            if m.linear.bias is not None:
                nn.init.constant_(m.linear.bias, 0)

    def _make_layer(self, block, planes, n_blocks, stride=1, dilation=1):
        downsample = None
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                ME.MinkowskiConvolution(
                    self.inplanes, planes * block.expansion,
                    kernel_size=1, stride=stride, dimension=self.D,
                    dilation=1, bias=self.bias),
                self.norm_layer(planes * block.expansion),
            )
        layers = [block(
            self.inplanes, planes, self.act_fn, self.norm_layer,
            stride=stride, dilation=dilation, downsample=downsample,
            dimension=self.D, drop_path=self.drop_path, bias=self.bias)]
        self.inplanes = planes * block.expansion
        for _ in range(1, n_blocks):
            layers.append(block(
                self.inplanes, planes, self.act_fn, self.norm_layer,
                stride=1, dilation=dilation, dimension=self.D,
                drop_path=self.drop_path, bias=self.bias))
        return nn.Sequential(*layers)

    def forward(self, x):
        for block in self.blocks:
            x = block(x)
        x = self.glob_avg(x)
        return x.F  # (B, C) dense — not used directly; OehmckeMinkowskiSENet50 has its own forward


# =============================================================================
# OehmckeMinkowskiSENet50 — drop-in replacement for SparseIV3 in train.py
# =============================================================================

class OehmckeMinkowskiSENet50(nn.Module):
    """
    Oehmcke et al. SE-ResNet50 sparse CNN adapted for forest inventory regression.

    Backbone: SENet50 (SE-ResNet50 with MinkowskiEngine sparse convolutions)
    Output heads match DenseIV3 / SparseIV3:
        [V_tot, H, D, V_pine, V_spruce, V_decid]
    Species volumes use softmax × V_tot constraint (tau=1.0 by default).

    Input:  ME.SparseTensor with coords (batch, X, Y, Z) and feats (N, in_channels)
    Output: (B, 6) dense tensor
    """

    # SENet50 config
    BLOCK   = SEBottleneck
    LAYERS  = (3, 4, 6, 3)
    STRIDES = (1, 2, 2, 2)
    PLANES  = (64, 128, 256, 512)

    def __init__(self, in_channels=1, activation="relu", D=3,
                 first_stride=2, bn_momentum=0.1, norm_type="bn",
                 global_pool="mean", bias=True, dropout=0.0, drop_path=0.0):
        super().__init__()

        # Build backbone up to global pool (no final linear)
        self._backbone_cfg = dict(
            in_channels=in_channels,
            out_channels=512 * SEBottleneck.expansion,  # placeholder, replaced below
            activation=activation, D=D, first_stride=first_stride,
            dropout=dropout, drop_path=drop_path, bn_momentum=bn_momentum,
            norm_type=norm_type, global_pool=global_pool, bias=bias)

        act_fn = ACTIVATIONS[activation]()
        if norm_type == "bn":
            norm_layer = partial(ME.MinkowskiBatchNorm, momentum=bn_momentum)
        else:
            norm_layer = MinkowskiLayerNorm

        inplanes = 64
        # stem
        self.stem = nn.Sequential(
            ConvNormActivation(
                in_channels, inplanes, kernel_size=7, stride=first_stride,
                D=D, bias=bias, activation_layer=act_fn, norm_layer=norm_layer),
            ME.MinkowskiMaxPooling(kernel_size=3, stride=2, dimension=D)
        )

        # 4 residual stages
        self.layer1, inplanes = self._make_layer(
            SEBottleneck, inplanes, 64,  3, stride=1, act_fn=act_fn,
            norm_layer=norm_layer, D=D, drop_path=drop_path, bias=bias)
        self.layer2, inplanes = self._make_layer(
            SEBottleneck, inplanes, 128, 4, stride=2, act_fn=act_fn,
            norm_layer=norm_layer, D=D, drop_path=drop_path, bias=bias)
        self.layer3, inplanes = self._make_layer(
            SEBottleneck, inplanes, 256, 6, stride=2, act_fn=act_fn,
            norm_layer=norm_layer, D=D, drop_path=drop_path, bias=bias)
        self.layer4, inplanes = self._make_layer(
            SEBottleneck, inplanes, 512, 3, stride=2, act_fn=act_fn,
            norm_layer=norm_layer, D=D, drop_path=drop_path, bias=bias)

        pool_cls = GLOBAL_POOL[global_pool]
        self.glob_avg = pool_cls()
        if dropout > 0:
            self.glob_avg = nn.Sequential(self.glob_avg, ME.MinkowskiDropout(dropout))

        feat_dim = inplanes  # 512 * 4 = 2048

        # output heads — same structure as SparseIV3
        self.fc_v   = nn.Linear(feat_dim, 1)
        self.fc_h   = nn.Linear(feat_dim, 1)
        self.fc_d   = nn.Linear(feat_dim, 1)
        self.fc_vma = nn.Linear(feat_dim, 1)
        self.fc_vku = nn.Linear(feat_dim, 1)
        self.fc_vle = nn.Linear(feat_dim, 1)

        self._tau = 1.0

        for fc in [self.fc_v, self.fc_h, self.fc_d,
                   self.fc_vma, self.fc_vku, self.fc_vle]:
            nn.init.trunc_normal_(fc.weight, std=0.05)
            nn.init.constant_(fc.bias, 0.1)

        # initialise backbone weights
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m):
        if isinstance(m, ME.MinkowskiBatchNorm):
            nn.init.constant_(m.bn.weight, 1)
            nn.init.constant_(m.bn.bias,   0)
        if isinstance(m, ME.MinkowskiConvolution):
            nn.init.trunc_normal_(m.kernel, std=.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

    @staticmethod
    def _make_layer(block, inplanes, planes, n_blocks, stride, act_fn,
                    norm_layer, D, drop_path, bias):
        downsample = None
        if stride != 1 or inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                ME.MinkowskiConvolution(
                    inplanes, planes * block.expansion, kernel_size=1,
                    stride=stride, dimension=D, dilation=1, bias=bias),
                norm_layer(planes * block.expansion),
            )
        layers = [block(
            inplanes, planes, act_fn, norm_layer, stride=stride,
            downsample=downsample, dimension=D, drop_path=drop_path, bias=bias)]
        inplanes = planes * block.expansion
        for _ in range(1, n_blocks):
            layers.append(block(
                inplanes, planes, act_fn, norm_layer, stride=1,
                dimension=D, drop_path=drop_path, bias=bias))
        return nn.Sequential(*layers), inplanes

    def set_tau(self, tau: float):
        self._tau = float(tau)

    def forward(self, x: ME.SparseTensor) -> torch.Tensor:
        """
        x: ME.SparseTensor  (coords: B×X×Y×Z, feats: N×in_channels)
        returns: (B, 6) tensor [V_tot, H, D, V_pine, V_spruce, V_decid]
        """
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        # global average pool → (B, feat_dim) dense
        pooled = self.glob_avg(x).F   # ME global pool returns SparseTensor with one entry/batch

        v_tot   = self.fc_v(pooled)
        h       = self.fc_h(pooled)
        d       = self.fc_d(pooled)
        logits  = torch.cat([self.fc_vma(pooled),
                              self.fc_vku(pooled),
                              self.fc_vle(pooled)], dim=1)
        props   = F.softmax(logits / self._tau, dim=1)
        v_spec  = props * v_tot
        return torch.cat([v_tot, h, d, v_spec], dim=1)  # (B, 6)
