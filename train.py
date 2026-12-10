from __future__ import annotations
import argparse
import csv
import json
import math
import time
from contextlib import nullcontext
from dataclasses import asdict, replace
from pathlib import Path
import torch
from torch.utils.data import DataLoader, Subset
from config import Config, config_from_cli, get_dataset, get_loader, prepare_batch
from model.arrow import ArrowModel
from model.losses import Loss

def aligned_l2(pred: torch.Tensor, target: torch.Tensor, eps:float = 1e-6) -> torch.Tensor:
    s = target.norm(dim=-1).median(dim=1, keepdim=True).values \
    / pred.norm(dim=-1).median(dim=1, keepdim=True).values.clamp(min=eps)
    return (pred * s.unsqueeze(-1) - target).norm(dim=-1)

@torch.no_grad()
def evaluate(model, loader, cfg, crit) -> dict:
    model.eval()
    sums, n = {}, 0
    rel_m, rel_s, l2_m, l2_s, diff = [], [], [], [], []
    has_static = True
    for batch in loader:
        batch = prepare_batch(batch, cfg)
        out = {k: v.float() for k, v in model(batch).items()}
        _, parts = crit(out, batch)
        for k, v in parts.items():
            sums[k] = sums.get(k, 0.0) + v.item()
        n += 1
        tgt = batch["xyz_target"]
        denom = tgt.norm(dim=-1).clamp(min=1e-6)
        e = aligned_l2(out["coordinates"], tgt)
        l2_m.append(e.flatten()), rel_m.append((e / denom).flatten())
        diff.append((batch["query_src_idx"] != batch["query_tgt_idx"]).flatten())
        if "xyz_source" in batch:
            es = aligned_l2(batch["xyz_source"], tgt)
            l2_s.append(es.flatten()), rel_s.append((es / denom).flatten())
        else:
            has_static = False
    res = {f"val_{k}": v / max(n, 1) for k, v in sums.items()}
    l2_m, rel_m, diff = torch.cat(l2_m), torch.cat(rel_m), torch.cat(diff)
    res.update(l2=l2_m.mean().item(), rel_l2=rel_m.mean().item())
    if diff.any():
        res["rel_l2_difftime"] = rel_m[diff].mean().item()
    if has_static and l2_s:
        l2_s, rel_s = torch.cat(l2_s), torch.cat(rel_s)
        res.update(static_l2=l2_s.mean().item(), static_rel_l2=rel_s.mean().item())
        if diff.any():
            res["static_rel_l2_difftime"] = rel_s[diff].mean().item()
    return res

# helpers
def load_for_eval(path: str, device: str | None = None):
    ck = torch.load(path, map_location="cpu")
    cfg = Config(**ck["cfg"])
    if device is not None:
        cfg.device = device
    model = ArrowModel(cfg)
    # model.load_state_dict(ck["model"])
    missing, unexpected = model.load_state_dict(ck["model"], strict=False)
    ok_missing = {"decoder.displacement_head.weight", "decoder.displacement_head.bias"}
    if unexpected or set(missing) - ok_missing:
        raise RuntimeError(f"checkpoint mismatch. missing={missing} unexpected={unexpected}")
    if missing:
        print("note: checkpoint has no displacement head (trained before it was added); not used for prediction")
    crit = Loss()
    model.to(cfg.device).eval()
    return model, crit, cfg

def save_ckpt(path, model, opt, sched, cfg, epoch, val):
    torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "cfg": asdict(cfg), "epoch": epoch, "val": val}, path)

# main
def main():
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--overfit", type=int, default=0, help="train+validate on the first K samples only")
    ap.add_argument("--out", default="checkpoints")
    ap.add_argument("--name", default=None)
    ap.add_argument("--resume", default=None)
    ap.add_argument("--warmup", type=int, default=100, help="LR warmup steps")
    ap.add_argument("--log_every", type=int, default=10)
    ap.add_argument("--val_samples", type=int, default=200)
    args, rest = ap.parse_known_args()
    cfg = config_from_cli(rest)
    torch.manual_seed(cfg.seed)
    name = args.name or f"{cfg.data}_N{cfg.num_frames}_plk{int(cfg.use_plucker)}_t{int(cfg.use_time)}"
    if args.overfit:
        name += f"_overfit{args.overfit}"
    run = Path(args.out) / name
    if run.exists() and not args.resume:
        raise SystemExit(f"{run} already exists. Use a new --name (or --resume {run}/last.pt to continue it).")
    run.mkdir(parents=True, exist_ok=True)
    (run / "config.json").write_text(json.dumps({**asdict(cfg),**vars(args)}, indent=2))

    #data
    if args.overfit:
        sub = Subset(get_dataset(cfg, "train"), range(args.overfit))
        train_loader = DataLoader(sub, batch_size=cfg.batch_size, shuffle=True, drop_last=args.overfit >= cfg.batch_size, num_workers=cfg.num_workers)
        val_loader = DataLoader(sub, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers)
    else:
        train_loader = get_loader(cfg, "train")
        val_loader = get_loader(replace(cfg, num_samples=args.val_samples), "val")

    #model
    model = ArrowModel(cfg).to(cfg.device)
    crit = Loss(visibility_weight=cfg.vis_weight,
            confidence_weight=cfg.conf_weight,
            displacement_weight=cfg.disp_weight)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    total = cfg.epochs * len(train_loader)
    warm = min(args.warmup, max(1, total // 5))

    def lr_lambda(step):
        if step < warm:
            return (step+1) / warm
        return 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    use_amp = cfg.amp and cfg.device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    start_epoch, best = 0, float("inf")
    if args.resume:
        ck = torch.load(args.resume, map_location="cpu")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        start_epoch = ck["epoch"] + 1
        best = ck.get("val", {}).get("rel_l2", float("inf"))
        print(f"resumed from {args.resume}, epoch={start_epoch}, val={best:.4f}")
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"run={run} params={n_params:.1f}M device={cfg.device} amp={use_amp}. " f"steps/epoch={len(train_loader)} total_steps={total}")
    log_path = run / "log.csv"
    new_log = not log_path.exists()
    step = start_epoch * len(train_loader)
    for epoch in range(start_epoch, cfg.epochs):
        model.train()
        t0, run_loss, run_err, seen = time.time(), 0.0, 0.0, 0
        for batch in train_loader:
            batch = prepare_batch(batch, cfg)
            with (torch.autocast(device_type="cuda", dtype=torch.float16) if use_amp else nullcontext()):
                out = model(batch)
            out = {k: v.float() for k, v in out.items()}
            loss, parts = crit(out, batch)
            if not torch.isfinite(loss):
                print(f"   step {step}: none-finite loss, skipping batch")
                opt.zero_grad(set_to_none=True)
                continue
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            old_scale = scaler.get_scale()

            scaler.step(opt)
            scaler.update()

            new_scale = scaler.get_scale()

            if new_scale >= old_scale:
                sched.step()

            step += 1
            run_loss += loss.item()
            run_err += parts["err"].item()
            seen += 1
            if step % args.log_every == 0:
                print(f"  step {step:5d}  loss {loss.item():8.4f}  err {parts['err'].item():.4f} "
                      f"conf {out['confidence'].detach().mean().item():.2f}  gnorm {float(gnorm):.2f}  "
                      f"lr {sched.get_last_lr()[0]:.2e}")
        val = evaluate(model, val_loader, cfg, crit)
        row = {"epoch": epoch, "train_loss": run_loss / max(seen, 1), "train_err": run_err / max(seen, 1), **val}
        msg = (f"epoch {epoch:3d} | train err {row['train_err']:.4f} | val rel_l2{val['rel_l2']:.4f}")
        if "static_rel_l2" in val:
            msg += f" (static {val['static_rel_l2']})"
        if "rel_l2_difftime" in val and "static_rel_l2_difftime" in val:
            msg += f" | diff-time {val['rel_l2_difftime']:.4f} (static {val['static_rel_l2_difftime']:.4f})"
        print(msg + f" | {time.time() - t0:.0f}s")
        with open(log_path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row.keys()))
            if new_log:
                w.writeheader()
                new_log = False
            w.writerow(row)
        save_ckpt(run / "last.pt", model, opt, sched, cfg, epoch, val)
        if val["rel_l2"] < best:
            best = val["rel_l2"]
            save_ckpt(run / "best.pt", model, opt, sched, cfg, epoch, val)
            print(f"  num best val rel_l2 {best:.4f} -> {run / 'best.pt'}")
    print(f"done. best val rel_l2 = {best:.4f}")

if __name__ == "__main__":
    main()
