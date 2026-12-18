# SPDX-License-Identifier: MIT
"""Project-owned PyTorch network for the Reader V3 checkpoint (3D depth stem + 2D residual U-Net).

Inference only. Only the original, pinned checkpoint is accepted.

    model = load_v3(path, device)          # SHA-256 checked before loading, weights_only=True
    prob = model(x)                         # x: float B,1,17,384,384, already normalized
                                            # prob: B,384,384, sigmoid probability
"""
import hashlib
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F

DEPTH = 17
SIZE = 384
STEM_CHANNELS = 16
FEATURES = (32, 64, 128, 256, 320, 320)
BLOCKS = (1, 3, 4, 6, 6, 6)
SLOPE = 1e-2
EPS = 1e-5


def _act():
    return nn.LeakyReLU(SLOPE, inplace=True)


class ConvNorm(nn.Module):
    """Conv2d -> InstanceNorm2d(affine) -> optional LeakyReLU. Attribute names match the checkpoint."""

    def __init__(self, cin, cout, kernel, stride=1, bias=True, act=True):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, kernel, stride, padding=(kernel - 1) // 2, bias=bias)
        self.norm = nn.InstanceNorm2d(cout, eps=EPS, affine=True)
        self.act = _act() if act else nn.Identity()

    def forward(self, x):
        return self.act(self.norm(self.conv(x)))


class ResBlock(nn.Module):
    """Residual block, ResNet-D style shortcut: avg-pool on stride, then 1x1 conv+norm on width change."""

    def __init__(self, cin, cout, stride):
        super().__init__()
        self.conv1 = ConvNorm(cin, cout, 3, stride)
        self.conv2 = ConvNorm(cout, cout, 3, 1, act=False)
        self.act = _act()
        if stride != 1 or cin != cout:
            shortcut = [nn.AvgPool2d(stride, stride) if stride != 1 else nn.Identity()]
            if cin != cout:
                shortcut.append(ConvNorm(cin, cout, 1, 1, bias=False, act=False))
            self.skip = nn.Sequential(*shortcut)
        else:
            self.skip = nn.Identity()

    def forward(self, x):
        return self.act(self.conv2(self.conv1(x)) + self.skip(x))


class Stage(nn.Module):
    def __init__(self, cin, cout, n, stride):
        super().__init__()
        self.blocks = nn.Sequential(*[ResBlock(cin if i == 0 else cout, cout, stride if i == 0 else 1)
                                      for i in range(n)])

    def forward(self, x):
        return self.blocks(x)


class ConvStack(nn.Module):
    """One ConvNorm with activation, kept under `.convs.0` for checkpoint naming."""

    def __init__(self, cin, cout):
        super().__init__()
        self.convs = nn.Sequential(ConvNorm(cin, cout, 3, 1))

    def forward(self, x):
        return self.convs(x)


class Encoder(nn.Module):
    def __init__(self, cin):
        super().__init__()
        self.stem = ConvStack(cin, FEATURES[0])
        stages, prev = [], FEATURES[0]
        for i, (width, n) in enumerate(zip(FEATURES, BLOCKS)):
            stages.append(Stage(prev, width, n, 1 if i == 0 else 2))
            prev = width
        self.stages = nn.Sequential(*stages)

    def forward(self, x):
        x = self.stem(x)
        skips = []
        for stage in self.stages:
            x = stage(x)
            skips.append(x)
        return skips


class Decoder(nn.Module):
    """Transposed-conv upsampling, concat [upsampled, skip], one ConvNorm per level."""

    def __init__(self):
        super().__init__()
        ups, convs = [], []
        for level in range(len(FEATURES) - 1, 0, -1):
            below, skip = FEATURES[level], FEATURES[level - 1]
            ups.append(nn.ConvTranspose2d(below, skip, 2, 2, bias=True))
            convs.append(ConvStack(2 * skip, skip))
        self.transpconvs = nn.ModuleList(ups)
        self.stages = nn.ModuleList(convs)

    def forward(self, skips):
        x = skips[-1]
        for i, (up, conv) in enumerate(zip(self.transpconvs, self.stages)):
            x = conv(torch.cat((up(x), skips[-(i + 2)]), dim=1))
        return x


class UNet2D(nn.Module):
    def __init__(self, cin):
        super().__init__()
        self.shared_encoder = Encoder(cin)
        self.shared_decoder = Decoder()
        self.task_heads = nn.ModuleDict({"ink": nn.Conv2d(FEATURES[0], 1, 1, bias=True)})

    def forward(self, x):
        return self.task_heads["ink"](self.shared_decoder(self.shared_encoder(x)))


class DepthFusion(nn.Module):
    """3D features over the depth axis, collapsed by softmax-attention sum and max, concatenated."""

    def __init__(self, channels=STEM_CHANNELS):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv3d(1, channels, 3, padding=1, bias=False),
            nn.InstanceNorm3d(channels, eps=EPS, affine=True),
            _act(),
            nn.Conv3d(channels, channels, 3, padding=1, bias=False),
            nn.InstanceNorm3d(channels, eps=EPS, affine=True),
            _act(),
        )
        self.attention_logits = nn.Conv3d(channels, 1, 1, bias=True)

    def forward(self, x):
        f = self.features(x)                                              # B,C,Z,Y,X
        w = torch.softmax(self.attention_logits(f).float(), dim=2).to(f.dtype)
        return torch.cat(((f * w).sum(dim=2), f.amax(dim=2)), dim=1)     # B,2C,Y,X


class DepthNet(nn.Module):
    """Input B,1,17,384,384 normalized float. Output B,384,384 sigmoid probability."""

    def __init__(self):
        super().__init__()
        self.depth_fusion = DepthFusion(STEM_CHANNELS)
        self.network = UNet2D(2 * STEM_CHANNELS)

    def forward(self, x):
        if x.ndim != 5 or tuple(x.shape[1:]) != (1, DEPTH, SIZE, SIZE):
            raise ValueError(f"expected B,1,{DEPTH},{SIZE},{SIZE}, got {tuple(x.shape)}")
        logits = self.network(self.depth_fusion(x))                      # B,1,Y,X
        return torch.sigmoid(logits.float())[:, 0]


# ------------------------------------------------------------------------------------ loading

_EXPECTED_CONFIG = {
    "model_type": "vesuvius_unet_3d_stem_2d",
    "in_channels": 1,
    "crop_size": [DEPTH, SIZE, SIZE],
}
_EXPECTED_MODEL_CONFIG = {
    "basic_encoder_block": "BasicBlockD",
    "basic_decoder_block": "ConvBlock",
    "stem_channels": STEM_CHANNELS,
    "features_per_stage": list(FEATURES),
    "n_blocks_per_stage": list(BLOCKS),
    "n_conv_per_stage_decoder": [1] * (len(FEATURES) - 1),
    "strides": [[1, 1]] + [[2, 2]] * (len(FEATURES) - 1),
}
# Defaults this implementation hard-codes; a checkpoint config overriding them is rejected.
_ALLOWED_OPTIONAL = {
    "norm_op": {"nn.InstanceNorm3d", "nn.InstanceNorm2d", "InstanceNorm3d", "InstanceNorm2d", "instance"},
    "nonlin": {"nn.LeakyReLU", "LeakyReLU"},
    "conv_bias": {True},
    "upsample_mode": {"transpconv"},
    "pool_type": {"conv"},
    "do_stem": {True},
    "squeeze_excitation": {False},
    "z_projection_mode": {"none"},
}


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _plain(value):
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return value


def _check_config(cfg):
    if not isinstance(cfg, dict):
        raise ValueError("checkpoint has no config dict")
    for key, want in _EXPECTED_CONFIG.items():
        if key in cfg and _plain(cfg[key]) != want:
            raise ValueError(f"config {key}={cfg[key]!r}, expected {want!r}")
    mc = cfg.get("model_config", {})
    for key, want in _EXPECTED_MODEL_CONFIG.items():
        if key in mc and _plain(mc[key]) != want:
            raise ValueError(f"model_config {key}={mc[key]!r}, expected {want!r}")
    for key, allowed in _ALLOWED_OPTIONAL.items():
        if key in mc and mc[key] not in allowed:
            raise ValueError(f"model_config {key}={mc[key]!r} not supported")
    for key in ("norm_op_kwargs", "nonlin_kwargs"):
        kw = mc.get(key) or {}
        if kw.get("eps", EPS) != EPS or kw.get("affine", True) is not True \
                or kw.get("negative_slope", SLOPE) != SLOPE:
            raise ValueError(f"model_config {key}={kw!r} not supported")
    act = cfg.get("targets", {}).get("ink", {}).get("activation", "none")
    if act not in ("none", None):
        raise ValueError(f"ink activation {act!r}: expected logits ('none')")


def _clean_state(state):
    out = {}
    for key, value in state.items():
        for prefix in ("_orig_mod.", "module."):
            if key.startswith(prefix):
                key = key[len(prefix):]
        out[key] = value
    # ConvNorm parameters are saved twice: as .conv/.norm and as .all_modules.0/.1 (same tensors).
    # Keep one copy after checking they are identical.
    clean = {}
    for key, value in out.items():
        if ".all_modules." in key:
            head, tail = key.split(".all_modules.", 1)
            index, param = tail.split(".", 1)
            twin = f"{head}.{'conv' if index == '0' else 'norm'}.{param}"
            if twin not in out or not torch.equal(out[twin], value):
                raise ValueError(f"{key} does not match {twin}")
            continue
        clean[key] = value
    return clean


def load_v3(path, device):
    """Verify the frozen SHA-256, load with weights_only=True and return the eval-mode DepthNet."""
    path = Path(path)
    want = "ea405417450abd8ace1b8ff79ebce3adb646c5e48ab95da46844d77efe984d8a"
    got = _sha256(path)
    if got != want:
        raise ValueError(f"V3 checkpoint SHA-256 {got} differs from {want}")
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(ckpt, dict) or "model" not in ckpt:
        raise ValueError("checkpoint lacks 'model'")
    _check_config(ckpt.get("config"))
    model = DepthNet()
    model.load_state_dict(_clean_state(ckpt["model"]), strict=True)
    return model.to(device).eval()
