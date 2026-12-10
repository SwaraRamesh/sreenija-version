import math
import torch
from config import config_from_cli, get_loader, prepare_batch, check_batch
from model.arrow import ArrowModel
from model.losses import Loss

def main():
    cfg = config_from_cli()
    print(f"data={cfg.data} N={cfg.num_frames} D={cfg.dim} device={cfg.device} " f"plucker={cfg.use_plucker} time={cfg.use_time}")
    model = ArrowModel(cfg).to(cfg.device)
    crit = Loss()
    batch = prepare_batch(next(iter(get_loader(cfg))), cfg)
    check_batch(batch, cfg)
    B, Q, N = batch["images"].shape[0], cfg.num_queries, cfg.num_frames
    model.train()
    out = model(batch)
    assert out["coordinates"].shape == (B, Q, 3)
    assert out["confidence"].shape == (B, Q) and (out["confidence"] >= 1).all()
    assert out["visibility"].shape == (B, Q)
    assert out["displacement"].shape == (B, Q, 3)
    for k, v in out.items():
        assert torch.isfinite(v).all(), f"{k} contains NaN or Inf"
    loss, parts = crit(out, batch)
    assert loss.ndim == 0 and torch.isfinite(loss), loss
    for k, v in parts.items():
        assert math.isfinite(v), f"{k} contains NaN or Inf"
        print(f"{k}: {v}")
    loss.backward()
    missing = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None and not ("xyz_source" not in batch and "displacement_head" in n)]
    assert not missing, f"missing gradients for {missing}"
    for n, p in model.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"non-finite gradient for {n}"
    print("1. shapes, loss, gradients OK:", {k: round(v.item(), 4) for k, v in parts.items()})

    model.eval()
    perm = torch.randperm(N, device=cfg.device)
    inv = torch.argsort(perm)
    b2 = dict(batch)
    for k in ("images", "cam_poses", "intrinsics", "timestamps"):
        b2[k] = batch[k][:, perm]
    for k in ("query_src_idx", "query_tgt_idx", "query_ref_idx"):
        b2[k] = inv[batch[k]]
    with torch.no_grad():
        a, b = model(batch)["coordinates"], model(b2)["coordinates"]
    assert torch.allclose(a, b, atol=1e-4), f"depends on frame order, max diff {(a - b).abs().max():.2e}"
    print("2. order invariance OK")
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    errs = []
    for _ in range(10):
        opt.zero_grad()
        out = model(batch)
        loss, parts = crit(out, batch)
        loss.backward()
        opt.step()
        errs.append(parts["err"].item())
    print(f"3. overfit one batch, coordinate MAE: {errs[0]:.3f} -> {errs[-1]:.3f} "
          f"({'dropping' if errs[-1] < errs[0] else 'NOT dropping, check lr / targets'})")
    print("OK")

if __name__ == "__main__":
    main()
