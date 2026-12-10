from __future__ import annotations
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from config import Config, get_loader, prepare_batch, check_batch


def fourier_features(x: torch.Tensor, num_freqs: int, include_input: bool = True) -> torch.Tensor:
    freq_bands = 2.0 ** torch.linspace(0.0, num_freqs - 1, num_freqs, device=x.device)
    fourier_feats = [x] if include_input else []
    for freq in freq_bands:
        fourier_feats.append(torch.sin(freq * x))
        fourier_feats.append(torch.cos(freq * x))
    return torch.cat(fourier_feats, dim=-1)


def patch_centers(cfg) -> torch.Tensor:
    grid_h, grid_w = cfg.grid_h, cfg.grid_w
    patch_size = cfg.patch_size
    y_centers = torch.arange(patch_size // 2, cfg.height, patch_size, device=cfg.device)
    x_centers = torch.arange(patch_size // 2, cfg.width, patch_size, device=cfg.device)
    yy, xx = torch.meshgrid(y_centers, x_centers, indexing='ij')
    centers = torch.stack([xx.flatten(), yy.flatten()], dim=-1)
    return centers


def plucker_from_uv(c2w: torch.Tensor, K: torch.Tensor, uv: torch.Tensor) -> torch.Tensor:
    with torch.autocast(device_type=c2w.device.type, enabled=False):
        c2w, K, uv = c2w.float(), K.float(), uv.float().to(c2w.device)
        pix = torch.cat([uv, torch.ones_like(uv[..., :1])], dim=-1)
        d_cam = torch.einsum('bnij,pj->bnpi', torch.linalg.inv(K), pix)
        d_world = torch.einsum('bnij,bnpj->bnpi', c2w[..., :3, :3], d_cam)
        d_world = F.normalize(d_world, dim=-1)
        origin = c2w[..., :3, 3].unsqueeze(2).expand_as(d_world)
        moment = torch.cross(origin, d_world, dim=-1)
        return torch.cat([d_world, moment], dim=-1)

# transformer building
class Attention(nn.Module):
    def __init__(self, dim: int, num_heads: int, dropout: float = 0.0):
        super().__init__()
        self.h = num_heads
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.drop = dropout

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, L, D = x.shape
        qkv = self.qkv(x).reshape(B, L, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        out = F.scaled_dot_product_attention(q, k, v, dropout_p=self.drop if self.training else 0.0)
        return self.proj(out.transpose(1, 2).reshape(B, L, D))

class Block(nn.Module):
    def __init__(self, dim: int, num_heads: int, mlp_ratio: float, dropout: float):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = Attention(dim, num_heads, dropout)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, int(dim * mlp_ratio)), nn.GELU(), nn.Linear(int(dim * mlp_ratio), dim), nn.Dropout(dropout))

    def forward(self, x: torch.Tensor) -> torch.tensor:
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))

class EncoderLayer(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio, dropout):
        super().__init__()
        self.frame = Block(dim, num_heads, mlp_ratio, dropout)
        self.glob = Block(dim, num_heads, mlp_ratio, dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, P, D = x.shape
        x = self.frame(x.reshape(B * N, P, D)).reshape(B, N, P, D)
        x = self.glob(x.reshape(B, N * P, D)).reshape(B, N, P, D)
        return x


# encoder
class Encoder(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        D, P = cfg.dim, cfg.num_patches
        self.grad_ckpt = getattr(cfg, 'grad_ckpt', False)
        self.patch_embed = nn.Conv2d(3, D, kernel_size=cfg.patch_size, stride=cfg.patch_size)
        self.pos_embed = nn.Parameter(torch.zeros(1, 1, P, D))
        self.id_token = nn.Parameter(torch.zeros(1, 1, 1, D))
        if cfg.use_plucker:
            self.ray_proh = nn.Sequential(nn.Linear(6, D), nn.GELU(), nn.Linear(D, D))
        if cfg.use_time:
            self.time_freqs = 8
            self.time_mlp = nn.Sequential(nn.Linear(1 + 2 * self.time_freqs, D), nn.GELU(), nn.Linear(D, D))
        self.register_buffer('patch_uv', patch_centers(cfg), persistent=False)
        self.layers = nn.ModuleList([EncoderLayer(D, cfg.num_heads, cfg.mlp_ratio, cfg.dropout) for _ in range(cfg.enc_depth)])
        self.norm = nn.LayerNorm(D)
        self.apply(self._init)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.id_token, std=0.02)

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            nn.init.zeros_(m.bias)
            nn.init.ones_(m.weight)

    def forward(self, images, cam_poses, intrinsics, timestamps) -> tuple[torch.Tensor, torch.Tensor]:
        B, N, _, H, W = images.shape
        D, P = self.cfg.dim, self.cfg.num_patches
        # patch embedding
        x = self.patch_embed(images.flatten(0, 1)).flatten(2).transpose(1, 2).reshape(B, N, P, D)
        x = x + self.pos_embed
        # ray embedding
        if self.cfg.use_plucker:
            plucker = plucker_from_uv(cam_poses, intrinsics, self.patch_uv)
            ray_emb = self.ray_proh(plucker)
            x = x + ray_emb
        # time embedding
        if self.cfg.use_time:
            time_emb = fourier_features(timestamps.unsqueeze(-1), self.time_freqs)
            time_emb = self.time_mlp(time_emb).unsqueeze(2)
            x = x + time_emb
        x = torch.cat([self.id_token.expand(B, N, 1, D), x], dim=2)
        # transformer layers
        for layer in self.layers:
            if self.grad_ckpt and self.training:
                x = checkpoint(layer, x, use_reentrant=False)
            else:
                x = layer(x)
        x = self.norm(x)
        return x[:, :, 1:, :], x[:, :, 0, :]

# self test
from config import Config, get_loader, prepare_batch, check_batch
from dataclasses import replace
if __name__ == '__main__':
    cfg = Config()
    cfg.__post_init__()
    model = Encoder(cfg).to(cfg.device)
    print(model)
    H, W = cfg.height, cfg.width
    f = 0.8 * max(H, W)
    K = torch.tensor([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1.]]).expand(1, 1, 3, 3)
    r = plucker_from_uv(torch.eye(4).expand(1, 1, 4, 4), K, torch.tensor([[W / 2, H / 2]]))[0, 0, 0]
    assert torch.allclose(r, torch.tensor([0., 0, 1, 0, 0, 0]), atol=1e-5), r
    print('Plucker check passed')
    batch = prepare_batch(next(iter(get_loader(cfg))), cfg)
    check_batch(batch, cfg)
    out, ids = model(batch['images'], batch['cam_poses'], batch['intrinsics'], batch['timestamps'])
    assert out.shape == (cfg.batch_size, cfg.num_frames, cfg.num_patches, cfg.dim)
    assert ids.shape == (cfg.batch_size, cfg.num_frames, cfg.dim)
    print('dummy loader batch -> ', tuple(out.shape))
    for N in [1, 2, 4]:
        cfg_n = replace(cfg, num_frames=N)
        batch = prepare_batch(next(iter(get_loader(cfg_n))), cfg_n)
        out, ids = model(batch['images'], batch['cam_poses'], batch['intrinsics'], batch['timestamps'])
        assert out.shape == (cfg.batch_size, N, cfg.num_patches, cfg.dim)
        assert ids.shape == (cfg.batch_size, N, cfg.dim)
        print(f'Encoder output shape with N={N}:', tuple(out.shape))
    print('OK')
    dummy_loader = get_loader(cfg, split='train')
    batch = prepare_batch(next(iter(dummy_loader)), cfg)
    check_batch(batch, cfg)

