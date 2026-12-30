"""Masked Autoencoder (MAE) with a ViT encoder.

Pipeline for one image (He et al., "Masked Autoencoders Are Scalable Vision Learners", 2021):

1. Split the image into P x P patches and embed each one linearly.
2. Add fixed 2-D sin-cos position embeddings.
3. Randomly keep only (1 - mask_ratio) of the patches (per-sample shuffle).
4. The encoder (a ViT) processes **only the visible patches** + a [CLS] token.
5. A small decoder receives the encoded visible tokens plus a shared, learned
   [MASK] token for every missing position, and predicts pixel values.
6. The loss is mean-squared error on the **masked patches only**, with each
   target patch normalised by its own mean and variance ("norm_pix_loss").

After pre-training, the decoder is discarded and the encoder is reused for
classification (linear probe or fine-tuning).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn


def sincos_2d(dim: int, grid: int, cls_token: bool = True) -> torch.Tensor:
    """Fixed 2-D sine-cosine position embedding, shape [1, grid*grid (+1), dim]."""
    assert dim % 4 == 0
    y, x = torch.meshgrid(torch.arange(grid, dtype=torch.float32),
                          torch.arange(grid, dtype=torch.float32), indexing="ij")
    omega = 1.0 / 10000 ** (torch.arange(dim // 4, dtype=torch.float32) / (dim // 4))
    out = [torch.sin(x.flatten()[:, None] * omega), torch.cos(x.flatten()[:, None] * omega),
           torch.sin(y.flatten()[:, None] * omega), torch.cos(y.flatten()[:, None] * omega)]
    pe = torch.cat(out, 1)
    if cls_token:
        pe = torch.cat([torch.zeros(1, dim), pe], 0)
    return pe.unsqueeze(0)


class Block(nn.Module):
    """Pre-norm transformer block."""

    def __init__(self, dim: int, heads: int, mlp_ratio: float = 4.0, drop_path: float = 0.0):
        super().__init__()
        self.n1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.n2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, int(dim * mlp_ratio)), nn.GELU(),
                                 nn.Linear(int(dim * mlp_ratio), dim))
        self.drop_path = drop_path

    def _dp(self, x):
        if not self.training or self.drop_path == 0:
            return x
        keep = torch.rand(x.shape[0], 1, 1, device=x.device) >= self.drop_path
        return x * keep / (1 - self.drop_path)

    def forward(self, x):
        h = self.n1(x)
        x = x + self._dp(self.attn(h, h, h, need_weights=False)[0])
        return x + self._dp(self.mlp(self.n2(x)))


@dataclass
class MAEConfig:
    image_size: int = 32
    patch_size: int = 4
    in_chans: int = 3
    dim: int = 192
    depth: int = 6
    heads: int = 3
    dec_dim: int = 128
    dec_depth: int = 2
    dec_heads: int = 4
    mask_ratio: float = 0.75
    norm_pix_loss: bool = True

    @property
    def grid(self) -> int:
        assert self.image_size % self.patch_size == 0, "patch size must divide image size"
        return self.image_size // self.patch_size

    @property
    def num_patches(self) -> int:
        return self.grid ** 2


def patchify(imgs: torch.Tensor, p: int) -> torch.Tensor:
    """[B, C, H, W] -> [B, L, p*p*C]"""
    b, c, h, w = imgs.shape
    x = imgs.reshape(b, c, h // p, p, w // p, p)
    return torch.einsum("bchpwq->bhwpqc", x).reshape(b, (h // p) * (w // p), p * p * c)


def unpatchify(x: torch.Tensor, p: int, c: int) -> torch.Tensor:
    """[B, L, p*p*C] -> [B, C, H, W]"""
    b, l, _ = x.shape
    g = int(math.isqrt(l))
    x = x.reshape(b, g, g, p, p, c)
    return torch.einsum("bhwpqc->bchpwq", x).reshape(b, c, g * p, g * p)


def random_masking(x: torch.Tensor, mask_ratio: float):
    """Keep a random subset of tokens per sample.

    Returns the kept tokens, a binary mask (1 = removed) in the original
    order, and the indices that restore the original order.
    """
    b, l, d = x.shape
    keep = max(1, int(round(l * (1 - mask_ratio))))
    noise = torch.rand(b, l, device=x.device)
    ids_shuffle = noise.argsort(1)
    ids_restore = ids_shuffle.argsort(1)
    ids_keep = ids_shuffle[:, :keep]
    x_kept = torch.gather(x, 1, ids_keep[..., None].expand(-1, -1, d))
    mask = torch.ones(b, l, device=x.device)
    mask[:, :keep] = 0
    mask = torch.gather(mask, 1, ids_restore)
    return x_kept, mask, ids_restore


class ViTEncoder(nn.Module):
    def __init__(self, cfg: MAEConfig, drop_path: float = 0.0):
        super().__init__()
        self.cfg = cfg
        self.patch_embed = nn.Conv2d(cfg.in_chans, cfg.dim, cfg.patch_size, cfg.patch_size)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, cfg.dim))
        self.register_buffer("pos", sincos_2d(cfg.dim, cfg.grid), persistent=False)
        dpr = [drop_path * i / max(1, cfg.depth - 1) for i in range(cfg.depth)]
        self.blocks = nn.ModuleList(Block(cfg.dim, cfg.heads, drop_path=r) for r in dpr)
        self.norm = nn.LayerNorm(cfg.dim)
        nn.init.normal_(self.cls_token, std=0.02)
        w = self.patch_embed.weight.data
        nn.init.xavier_uniform_(w.view(w.shape[0], -1))

    def tokens(self, imgs):
        x = self.patch_embed(imgs).flatten(2).transpose(1, 2)        # [B, L, D]
        return x + self.pos[:, 1:]

    def forward(self, imgs, mask_ratio: float = 0.0):
        x = self.tokens(imgs)
        mask = ids_restore = None
        if mask_ratio > 0:
            x, mask, ids_restore = random_masking(x, mask_ratio)
        cls = (self.cls_token + self.pos[:, :1]).expand(x.shape[0], -1, -1)
        x = torch.cat([cls, x], 1)
        for blk in self.blocks:
            x = blk(x)
        return self.norm(x), mask, ids_restore


class MAE(nn.Module):
    def __init__(self, cfg: MAEConfig = MAEConfig()):
        super().__init__()
        self.cfg = cfg
        self.encoder = ViTEncoder(cfg)
        self.dec_embed = nn.Linear(cfg.dim, cfg.dec_dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, cfg.dec_dim))
        self.register_buffer("dec_pos", sincos_2d(cfg.dec_dim, cfg.grid), persistent=False)
        self.dec_blocks = nn.ModuleList(Block(cfg.dec_dim, cfg.dec_heads) for _ in range(cfg.dec_depth))
        self.dec_norm = nn.LayerNorm(cfg.dec_dim)
        self.dec_pred = nn.Linear(cfg.dec_dim, cfg.patch_size ** 2 * cfg.in_chans)
        nn.init.normal_(self.mask_token, std=0.02)
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight); nn.init.zeros_(m.bias)

    def decode(self, latent, ids_restore):
        x = self.dec_embed(latent)
        b, l = ids_restore.shape
        n_mask = l + 1 - x.shape[1]
        x_ = torch.cat([x[:, 1:], self.mask_token.expand(b, n_mask, -1)], 1)
        x_ = torch.gather(x_, 1, ids_restore[..., None].expand(-1, -1, x.shape[2]))  # unshuffle
        x = torch.cat([x[:, :1], x_], 1) + self.dec_pos
        for blk in self.dec_blocks:
            x = blk(x)
        return self.dec_pred(self.dec_norm(x))[:, 1:]                     # drop CLS

    def loss(self, imgs, pred, mask):
        target = patchify(imgs, self.cfg.patch_size)
        if self.cfg.norm_pix_loss:
            mean, var = target.mean(-1, keepdim=True), target.var(-1, keepdim=True)
            target = (target - mean) / (var + 1e-6) ** 0.5
        per_patch = ((pred - target) ** 2).mean(-1)
        return (per_patch * mask).sum() / mask.sum()

    def forward(self, imgs, mask_ratio: float | None = None):
        r = self.cfg.mask_ratio if mask_ratio is None else mask_ratio
        latent, mask, ids_restore = self.encoder(imgs, r)
        pred = self.decode(latent, ids_restore)
        return self.loss(imgs, pred, mask), pred, mask

    @torch.no_grad()
    def reconstruct(self, imgs, mask_ratio: float | None = None):
        """Return (masked input, reconstruction with visible patches pasted back)."""
        _, pred, mask = self.forward(imgs, mask_ratio)
        p, c = self.cfg.patch_size, self.cfg.in_chans
        target = patchify(imgs, p)
        if self.cfg.norm_pix_loss:  # undo the per-patch normalisation using true statistics
            mean, var = target.mean(-1, keepdim=True), target.var(-1, keepdim=True)
            pred = pred * (var + 1e-6) ** 0.5 + mean
        m = mask[..., None]
        return unpatchify(target * (1 - m), p, c), unpatchify(target * (1 - m) + pred * m, p, c)


class ViTClassifier(nn.Module):
    """Encoder + linear head on the mean of patch tokens (MAE paper uses global pooling for FT)."""

    def __init__(self, cfg: MAEConfig, num_classes: int, drop_path: float = 0.1):
        super().__init__()
        self.encoder = ViTEncoder(cfg, drop_path)
        self.fc_norm = nn.LayerNorm(cfg.dim)
        self.head = nn.Linear(cfg.dim, num_classes)
        nn.init.trunc_normal_(self.head.weight, std=2e-5); nn.init.zeros_(self.head.bias)

    def features(self, imgs):
        x, _, _ = self.encoder(imgs, 0.0)
        return self.fc_norm(x[:, 1:].mean(1))

    def forward(self, imgs):
        return self.head(self.features(imgs))

    def load_mae_encoder(self, mae_state: dict) -> None:
        enc = {k[len("encoder."):]: v for k, v in mae_state.items() if k.startswith("encoder.")}
        missing, unexpected = self.encoder.load_state_dict(enc, strict=False)
        assert not unexpected and not missing, (missing, unexpected)
