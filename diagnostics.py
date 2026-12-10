from __future__ import annotations
import argparse
import csv
from dataclasses import replace
from pathlib import Path
import torch
from config import get_loader, prepare_batch
from train import aligned_l2, load_for_eval

def ray_baseline(batch: dict) -> torch.Tensor:
    B = batch["query_uv"].shape[0]
    c2w, K = batch["cam_poses"], batch["intrinsics"]
    bi = torch.arange(B, device=c2w.device)[:, None]
    src, ref = batch["query_src_idx"], batch["query_ref_idx"]
    uv_src, uv_ref = batch["query_uv"], batch["query_uv"]
    T_src, T_ref, K_src = c2w[bi, src], c2w[bi, ref], K[bi, src]
    uv = batch["query_uv"]
    pix = torch.cat([uv, torch.ones_like(uv[..., :1])], dim=-1)
    ray = torch.linalg.solve(K_src, pix.unsqueeze(-1)).squeeze(-1)
    ref_to_src = torch.linalg.inv(T_src) @ T_ref
    gt_src = (ref_to_src[..., :3, :3] @ batch["xyz_source"].unsqueeze(-1)).squeeze(-1) + ref_to_src[..., :3, 3]
    depth = gt_src[..., 2].median(dim=1, keepdim=True).values
    X_src = ray * depth.unsqueeze(-1)
    src_to_ref = torch.linalg.inv(T_ref) @ T_src
    return (src_to_ref[..., :3, :3] @ X_src.unsqueeze(-1)).squeeze(-1) + src_to_ref[..., :3, 3]

def mean_normalized_target(cfg, max_batches: int = 20) -> torch.Tensor:
    loader = get_loader(replace(cfg, num_samples=max(cfg.batch_size * max_batches, 20)), "train")
    acc, n = torch.zeros(3), 0
    for i, batch in enumerate(loader):
        if i >= max_batches:
            break
        t = batch["xyz_target"] / batch["xyz_target"].norm(dim=-1).median(dim=1, keepdim=True).values.unsqueeze(-1)
        acc += t.reshape(-1, 3).sum(dim=0)
        n += t.shape[0] * t.shape[1]
    return acc / n

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint")
    ap.add_argument("--samples", type=int, default=100)
    ap.add_argument("--split", default="val")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    model, _, cfg = load_for_eval(args.checkpoint, args.device)
    print(f"checkpoint: {args.checkpoint} (data={cfg.data}, N={cfg.num_frames}, "
          f"plucker={cfg.use_plucker}, time={cfg.use_time})")
    log = Path(args.checkpoint).parent / "log.csv"
    if log.exists():
        rows = list(csv.DictReader(open(log)))
        best = min(rows, key=lambda r: float(r["rel_l2"]))
        last = rows[-1]
        print("\n1. train vs val error(same metric, normalized signed-log):")
        for tag, r in (("best epoch", best), ("last epoch", last)):
            print(f"  {tag} {int(r['epoch']):3d}: train_err {float(r['train_err']):.4f} | "
                  f"val {float(r['val_err']):.4f} | val rel_l2 {float(r['rel_l2']):.4f}")
    const = mean_normalized_target(cfg).to(cfg.device)
    loader = get_loader(replace(cfg, num_samples=args.samples), args.split)
    errs = {k:[] for k in ("model", "static (oracle)", "constant", "pixel_ray")}
    diff, confg_all = [], []
    with torch.no_grad():
        for batch in loader:
            batch = prepare_batch(batch, cfg)
            out = model(batch)
            tgt = batch["xyz_target"]
            denom = tgt.norm(dim=-1).clamp(min=1e-6)
            preds = {"model": out["coordinates"].float(), "constant": const.expand_as(tgt)}
            if "xyz_source" in batch:
                preds["static (oracle)"] = batch["xyz_source"]
                preds["pixel_ray"] = ray_baseline(batch)
            for k, pred in preds.items():
                errs[k].append((aligned_l2(pred, tgt) / denom).flatten())
            diff.append((batch["query_src_idx"] != batch["query_tgt_idx"]).flatten())
            confg_all.append(out["confidence"].flatten())
    diff = torch.cat(diff)
    print(f"\n2. relative error on '{args.split}' (lower is better), {len(diff)} queries:")
    print(f"   {'method':18s} {'all':>8s} {'diff-time':>10s}")
    for k, v in errs.items():
        if not v:
            continue
        v = torch.cat(v)
        d = v[diff].mean().item() if diff.any() else float("nan")
        print(f"  {k:20s}: rel_l2 {v.mean():.4f} | rel_l2_difftime {v[diff].mean():.4f}")
    conf, e = torch.cat(confg_all), torch.cat(errs["model"])
    order = conf.argsort()
    print("\n3.model error by confidence quartile (expect error to fall as confidence rises):")
    for i, idx in enumerate(order.chunk(4)):
        print(f"  quartile {i+1}: conf {conf[idx].mean():.4f} | rel_l2 {e[idx].mean():.4f}")

if __name__ == "__main__":
    main()