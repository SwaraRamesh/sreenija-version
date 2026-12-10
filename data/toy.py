from __future__ import annotations
import math
import torch
from torch.utils.data import Dataset


def look_at_c2w(pos: torch.Tensor) -> torch.Tensor:
    fwd = -pos / pos.norm(dim=-1, keepdim=True)
    up = torch.tensor([0.0, 1.0, 0.0]).expand_as(fwd)
    right = torch.cross(fwd, up, dim=-1)
    right = right / right.norm(dim=-1, keepdim=True)
    down = torch.cross(fwd, right, dim=-1)
    c2w = torch.eye(4).repeat(len(pos), 1, 1)
    c2w[:, :3, 0], c2w[:, :3, 1], c2w[:, :3, 2], c2w[:, :3, 3] = right, down, fwd, pos
    return c2w

def project(c2w: torch.Tensor, K: torch.Tensor, X: torch.Tensor):
    # c2w: (B, 4, 4), K: (B, 3, 3), X: (B, N, 3)
    R, C = c2w[:3, :3], c2w[:3, 3]
    Xc = (X - C) @ R
    Xc = Xc @ K.T
    uv = Xc[:, :2] / Xc[:, 2:3].clamp(min=1e-6)
    return uv, Xc[:, 2]

def render_Frame(uv, depth, colors, H, W, radius, eps=1e-4):
    M = uv.shape[0]
    offs = torch.arange(-radius, radius+1)
    dy, dx = torch.meshgrid(offs, offs, indexing="ij")
    dx, dy = dx.reshape(-1), dy.reshape(-1)
    cu, cv = uv[:, 0].round().long(), uv[:, 1].round().long()
    pu, pv = cu[:, None] + dx[None], cv[:, None] + dy[None]
    front = (depth > 0.1)[:, None]
    ok = (pu >= 0) & (pu < W) & (pv >= 0) & (pv < H) & front
    idx = pv.clamp(0, H - 1) * W + pu.clamp(0, W - 1)
    d = depth[:, None].expand_as(idx)
    zbuf = torch.full((H * W,), float("inf"))
    zbuf.scatter_reduce_(0, idx[ok], d[ok], reduce="amin", include_self=True)
    win = ok & (d <= zbuf[idx] + eps)
    img = torch.zeros(3, H * W)
    col = colors[:, None, :].expand(M, dx.numel(), 3)
    img[:, idx[win]] = col[win].T
    in_img = (cu >= 0) & (cu < W) & (cv >= 0) & (cv < H) & (depth > 0.1)
    cidx = cv.clamp(0, H - 1) * W + cu.clamp(0, W - 1)
    visible = in_img & (depth <= zbuf[cidx] + eps)
    return img.view(3, H, W), visible

class ToyArrowDataset(Dataset):
    def __init__(self, num_samples=100, num_frames=4, height=224, width=224, num_queries=256, seed=0, num_points=200, splat_radius=3, cam_radius=4.0, focal_scale=1.5, speed=0.3):
        self.num_samples, self.N, self.H, self.W, self.Q=num_samples, num_frames, height, width, num_queries
        self.seed, self.M, self.splat_radius = seed, num_points, splat_radius
        self.cam_radius, self.focal_scale, self.speed = cam_radius, focal_scale, speed

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        gen = torch.Generator().manual_seed(self.seed + idx)
        N, H, W, Q, M = self.N, self.H, self.W, self.Q, self.M
        X0 = torch.rand(M, 3, generator=gen) * 2 - 1
        vel = torch.randn(M, 3, generator=gen) * self.speed
        colors = 0.2 + 0.8 * torch.rand(M, 3, generator=gen)
        timestamps = torch.linspace(0.0, 1.0, N)
        az = (torch.rand(1, generator=gen) * 2 * math.pi + torch.arange(N) * (0.25 + 0.1 * torch.rand(1, generator=gen)) + 0.03 * torch.randn(N, generator=gen))
        el = 0.1 + 0.4 * torch.rand(1, generator=gen) + 0.03 * torch.randn(N, generator=gen)
        pos = self.cam_radius * torch.stack([el.cos() * az.sin(), el.sin(), el.cos() * az.cos()], dim=-1)
        cam_poses = look_at_c2w(pos)
        f = self.focal_scale * W
        K = torch.tensor([[f, 0.0, W/2], [0.0, f, H / 2], [0.0, 0.0, 1.0]])
        intrinsics = K.repeat(N, 1, 1)
        images, uv_all, vis_all = [], [], []
        for i in range(N):
            X = X0 + vel * timestamps[i]
            uv, depth = project(cam_poses[i], intrinsics[i], X)
            img, vis = render_Frame(uv, depth, colors, H, W, self.splat_radius)
            images.append(img)
            uv_all.append(uv)
            vis_all.append(vis)
        images = torch.stack(images, dim=0)
        uv_all = torch.stack(uv_all, dim=0)
        vis_all = torch.stack(vis_all, dim=0)
        tgt_idx = torch.randint(0, N, (Q,), generator=gen)
        src_idx = torch.randint(0, N, (Q,), generator=gen)
        ref_idx = torch.randint(0, N, (Q,), generator=gen)
        probs = vis_all[src_idx].float() + 1e-8
        m = torch.multinomial(probs, 1, generator=gen).squeeze(1)
        query_uv = uv_all[src_idx, m].clamp(min=0.0)
        query_uv[:, 0].clamp_(max=W - 1e-3)
        query_uv[:, 1].clamp_(max=H - 1e-3)
        t_tgt = timestamps[tgt_idx]
        X_tgt = X0[m] + vel[m] * t_tgt[:, None]
        R_ref, C_ref = cam_poses[ref_idx][:, :3, :3], cam_poses[ref_idx][:, :3, 3]
        xyz_target = torch.einsum("qji,qj->qi", R_ref, X_tgt - C_ref)
        X_src = X0[m] + vel[m] * timestamps[src_idx][:, None]
        xyz_source = torch.einsum("qji,qj->qi", R_ref, X_src - C_ref)
        visibility = vis_all[tgt_idx, m].float()
        return {
            "images": images,
            "cam_poses": cam_poses,
            "intrinsics": intrinsics,
            "timestamps": timestamps,
            "query_src_idx": src_idx,
            "query_uv": query_uv,
            "query_tgt_idx": tgt_idx,
            "query_tgt_time": t_tgt,
            "query_ref_idx": ref_idx,
            "xyz_target": xyz_target.float(),
            "visibility": visibility,
            "xyz_source": xyz_source.float()
        }