from __future__ import annotations
import argparse
from dataclasses import dataclass, fields
import torch
from torch.utils.data import DataLoader

# need to swap out dummy data
# holds shared setting for data source, image size, etc
# so that encoder/decoder/trainer all read same values
@dataclass
class Config:
    # the switch
    data: str = "dummy"
    # settings
    num_frames: int = 4
    height: int = 224
    width: int = 224
    num_queries: int = 256
    batch_size: int = 2
    num_workers: int = 0
    num_samples: int = 100
    seed: int = 0
    pointodyssey_root: str = "datasets/pointodyssey/sample"
    split_mode: str = "temporal"
    stride: int = 5
    image_norm: str = "none"
    patch_size: int = 16
    dim: int = 256
    num_heads: int = 8
    enc_depth: int = 4
    dec_depth: int = 4
    mlp_ratio: float = 4.0
    dropout: float = 0.0
    use_plucker: bool = False
    use_time: bool = False
    grad_ckpt: bool = False
    vis_weight: float = 0.1
    conf_weight: float = 0.2
    disp_weight: float = 0.1
    # training
    # learning rate
    lr: float = 1e-4
    weight_decay: float = 0.05
    epochs: int = 50
    grad_clip: float = 1.0
    amp: bool = True
    device: str = "cuda" if torch.cuda.is_available() else "cpu"

    # derived
    @property
    def grid_h(self) -> int:
        return self.height // self.patch_size

    @property
    def grid_w(self) -> int:
        return self.width // self.patch_size

    @property
    def num_patches(self) -> int:
        return self.grid_h * self.grid_w

    def __post_init__(self):
        # check that all fields are set
        for field in fields(self):
            if getattr(self, field.name) is None:
                raise ValueError(f"Field {field.name} is not set in Config")
        assert self.height % self.patch_size == 0 and self.width % self.patch_size == 0, "H and W must be divisible by patch_size"
        assert self.dim % self.num_heads == 0, "dim must be divisible by num_heads"
        assert self.data in ("dummy", "toy", "pointodyssey"), f"unknown data '{self.data}'"

def config_from_cli(argv=None) -> Config:
    parser = argparse.ArgumentParser()
    for field in fields(Config):
        if field.type == "bool":
            parser.add_argument(f"--{field.name}", type=lambda s:s.lower() in ("1", "true", "yes"), default=field.default)
        else:
            parser.add_argument(f"--{field.name}", type=type(field.default), default=field.default)
    args = parser.parse_args(argv)
    config = Config()
    for field in fields(Config):
        value = getattr(args, field.name)
        if value is not None:
            setattr(config, field.name, value)
    config.__post_init__()
    return config


# dataset switch
def get_dataset(cfg: Config, split: str = "train"):
    if cfg.data == "dummy":
        try:
            from data.dummy_loader import DummyArrowDataset
        except ImportError:
            from dummy_loader import DummyArrowDataset
        return DummyArrowDataset(num_samples=cfg.num_samples, num_frames=cfg.num_frames, height=cfg.height, width=cfg.width, num_queries=cfg.num_queries, seed=cfg.seed + (0 if split == "train" else 10_000))
    if cfg.data == "toy":
        from data.toy import ToyArrowDataset
        return ToyArrowDataset(num_samples=cfg.num_samples, num_frames=cfg.num_frames, height=cfg.height, width=cfg.width, num_queries=cfg.num_queries, seed=cfg.seed + (0 if split == "train" else 10_000))
    if cfg.data == "pointodyssey":
        assert cfg.height == cfg.width, "real loader center-crops to a square: set height == width"

        from data.pointodyssey_loader import PointOdysseyDataset

        return PointOdysseyDataset(
            root=cfg.pointodyssey_root,
            split=split,
            num_frames=cfg.num_frames,
            stride=cfg.stride,
            size=cfg.height,
            num_queries=cfg.num_queries,
            num_samples=cfg.num_samples,
            seed=cfg.seed,
            split_mode=cfg.split_mode
        )
    raise ValueError(cfg.data)

def get_loader(cfg: Config, split: str = "train") -> DataLoader:
    return DataLoader(get_dataset(cfg, split), batch_size=cfg.batch_size, shuffle=(split == "train"), num_workers=cfg.num_workers, drop_last=(split == "train"))

# batch handling
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

def prepare_batch(batch: dict, cfg: Config, device=None) -> dict:
    if device is None:
        device = cfg.device
    batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
    if cfg.image_norm == "imagenet":
        batch["images"] = (batch["images"] - torch.tensor(IMAGENET_MEAN, device=device).view(1, 1, 3, 1, 1)) / torch.tensor(IMAGENET_STD, device=device).view(1, 1, 3, 1, 1)
    elif cfg.image_norm == "none":
        pass
    else:
        raise ValueError(cfg.image_norm)
    return batch

def check_batch(batch: dict, cfg: Config, atol: float = 1e-3) -> None:
    B = batch["images"].shape[0]
    N, Q = cfg.num_frames, cfg.num_queries
    assert batch["images"].shape == (B, cfg.num_frames, 3, cfg.height, cfg.width)
    assert batch["xyz_target"].shape == (B, cfg.num_queries, 3)
    assert batch["cam_poses"].shape == (B, cfg.num_frames, 4, 4)
    assert batch["intrinsics"].shape == (B, cfg.num_frames, 3, 3)
    assert batch["timestamps"].shape == (B, cfg.num_frames)
    assert batch["query_src_idx"].shape == (B, cfg.num_queries)
    assert batch["query_uv"].shape == (B, cfg.num_queries, 2)
    assert batch["query_tgt_idx"].shape == (B, cfg.num_queries)
    assert batch["query_tgt_time"].shape == (B, cfg.num_queries)
    assert batch["query_ref_idx"].shape == (B, cfg.num_queries)
    assert batch["visibility"].shape == (B, cfg.num_queries)
    for k in ("query_src_idx", "query_tgt_idx", "query_ref_idx"):
        assert batch[k].dtype == torch.long
        assert batch[k].min() >= 0 and batch[k].max() < N
    uv = batch["query_uv"]
    assert uv.min() >= 0 and uv[..., 0].max() < cfg.width and uv[..., 1].max() < cfg.height, f"uv out of bounds: {uv.min()}, {uv.max()} for H={cfg.height}, W={cfg.width}"
    ts = batch["timestamps"]
    assert (ts >= 0).all() and (ts <= 1).all(), "timestamps outside [0,1]"
    assert set(batch["visibility"].unique().tolist()) <= {0.0, 1.0}, "visibility must be 0 or 1"
    R = batch["cam_poses"][..., :3, :3]
    eye = torch.eye(3, device=R.device, dtype=R.dtype).expand_as(R)
    assert torch.allclose(R.transpose(-2, -1) @ R, eye, atol=atol), "cam_poses rotation not orthogonal"
    det = torch.det(R)
    assert torch.allclose(det, torch.ones_like(det), atol=atol), "cam_poses rotation not proper (det != 1)"
    bottom = batch["cam_poses"][..., 3, :]
    want = torch.tensor([0., 0., 0., 1.], device=bottom.device, dtype=bottom.dtype)
    assert torch.allclose(bottom, want.expand_as(bottom), atol=atol), "cam_poses bottom row not [0,0,0,1]"
    for k, v in batch.items():
        if isinstance(v, torch.Tensor) and v.is_floating_point():
            assert not torch.isnan(v).any(), f"{k} contains NaN"
            assert not torch.isinf(v).any(), f"{k} contains Inf"

def patch_index_from_uv(uv: torch.Tensor, cfg: Config) -> torch.Tensor:    
    # returns: (B, Q)
    B, Q, _ = uv.shape
    grid_h, grid_w = cfg.grid_h, cfg.grid_w
    patch_size = cfg.patch_size
    u = uv[..., 0]
    v = uv[..., 1]
    u_idx = torch.clamp((u / patch_size).long(), 0, grid_w - 1)
    v_idx = torch.clamp((v / patch_size).long(), 0, grid_h - 1)
    patch_idx = v_idx * grid_w + u_idx
    return patch_idx

# smoke test
if __name__ == "__main__":
    cfg = config_from_cli()
    print(cfg)
    loader = get_loader(cfg, split="train")
    batch = next(iter(loader))
    batch = prepare_batch(batch, cfg)
    check_batch(batch, cfg)
    print("Batch shapes:")
    for k, v in batch.items():
        print(f"{k}: {v.shape if isinstance(v, torch.Tensor) else type(v)}")
        pidx = patch_index_from_uv(batch["query_uv"], cfg)
    assert pidx.min() >= 0 and pidx.max() < cfg.num_patches
    print("OK: batch matches the contract")

