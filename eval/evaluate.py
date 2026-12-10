"""
evaluation script

run from the repo root:
  python -m eval.evaluate --split val  # baselines only
  python -m eval.evaluate --split test --frames 2 4 8 # framecount 

to eval the trained model, load_model_predict_fn() below loads the ArrowModel checkpoint
(load checkpoint -> return a function batch -> xyz_pred [B, Q, 3]), then:
  python -m eval.evaluate --split test --checkpoint path/to/model.pt
  python -m eval.evaluate --split test --checkpoint path/to/model.pt --set use_plucker=true use_time=true  # if the ckpt didnt save its cfg

model predictions get scale aligned to the ground truth per sample by default bc the training loss
is scale invariant (it normalizes pred and target by their mean norm). use --no_align_scale for raw preds

res r gonna be printed as a markdown table and saved to results/<split>.json.

"""

import argparse
import json
import os

from eval.metrics import MetricAccumulator, format_table, to_numpy



def static_baseline(batch):
    """Assume the point does not move: predict its position at the source time."""
    return batch["xyz_source"]


BASELINES = {"static": static_baseline}


def parse_overrides(pairs):
    """['use_plucker=true', 'dim=256'] -> {'use_plucker': True, 'dim': 256}"""
    from dataclasses import fields
    from config import Config
    types = {f.name: type(f.default) for f in fields(Config)}
    out = {}
    for p in pairs or []:
        k, v = p.split("=", 1)
        if k not in types:
            raise ValueError(f"unknown config field '{k}'")
        if types[k] is bool:
            out[k] = v.lower() in ("1", "true", "yes")
        else:
            out[k] = types[k](v)

    return out


def load_model_predict_fn(checkpoint, overrides=None, align_scale=True):
    """Load the ArrowModel and return: batch -> xyz_pred [B, Q, 3] (on CPU)."""
    from dataclasses import fields
    import torch
    from config import Config, prepare_batch
    try:
        from model.arrow import ArrowModel
    except ImportError:
        from arrow import ArrowModel

    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    cfg = Config()
    names = {f.name for f in fields(Config)}

    #find the weights and (if saved) the training config inside the checkpoint
    state = ckpt
    if isinstance(ckpt, dict):
        for key in ("model", "state_dict", "model_state_dict"):
            if isinstance(ckpt.get(key), dict):
                state = ckpt[key]
                break
        saved = ckpt.get("cfg", ckpt.get("config"))
        if saved is not None:
            items = saved.items() if isinstance(saved, dict) else vars(saved).items()
            for k, v in items:
                if k in names:
                    setattr(cfg, k, v)
    cfg.device = "cuda" if torch.cude.is_available() else "cpu"
    for k, v in (overrides or {}).items():
        setattr(cfg, k, v)
    cfg.__post_init__()

    #strip prefixes added by DataParallel / torch.compile
    state = {k.replace("module.", "").replace("_orig_mod.", ""): v for k, v in state.items()}

    model = ArrowModel(cfg)
    model.load_state_dict(state)
    model.to(cfg.device).eval()
    print(f"loaded model: dim={cfg.dim} enc_depth={cfg.enc_depth} dec_depth={cfg.dec_depth} "
          f"use_plucker={cfg.use_plucker} use_time={cfg.use_time} image_norm={cfg.image_norm} "
          f"device={cfg.device} align_scale={align_scale}")

    def predict(batch):
        b = prepare_batch(batch, cfg)
        with torch.no_grad():
            pred = model(b)["coordinates"].float()
            if align_scale:
                # same as train.py's aligned_l2: match median point distance per sample
                gt = b["xyz_target"].float()
                s = gt.norm(dim=-1).median(1, keepdim=True).values / pred.norm(dim=-1).median(1, keepdim=True).values.clamp(min=1e-6)
            
                pred = pred * s.unsqueeze(-1)
        return pred.cpu()

    return predict


def evaluate(predict_fn, loader, query_filter=None):
    """predict_fn(batch) -> xyz_pred. loader yields dict batches.
    query_filter(batch) -> bool mask [B, Q] to evaluate only some query types."""
    acc = MetricAccumulator()
    for batch in loader:
        pred = to_numpy(predict_fn(batch))
        gt= to_numpy(batch["xyz_target"])
        vis = to_numpy(batch["visibility"])
        if query_filter is not None:
            m =to_numpy(query_filter(batch)).astype(bool)
            pred, gt, vis = pred[m], gt[m], vis[m]
        acc.update(pred, gt, vis)
    return acc.summary()


def same_time(batch):
    return to_numpy(batch["query_src_idx"]) == to_numpy(batch["query_tgt_idx"])


def different_time(batch):
    return ~same_time(batch)


def main():
    from data.pointodyssey_loader import get_pointodyssey_loader

    ap =argparse.ArgumentParser()
    ap.add_argument("--root", default="datasets/pointodyssey/sample")
    ap.add_argument("--split", default="val", choices=["train", "val", "test"])
    ap.add_argument("--frames", type=int, nargs="+", default=[4])
    ap.add_argument("--num_samples", type=int, default=50)
    ap.add_argument("--stride", type=int, default=5)
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--set", nargs="*", default=[],
                    help="model config overrides, e.g. use_plucker=true use_time=true")
    ap.add_argument("--no_align_scale", action="store_true")

    args = ap.parse_args()

    methods = dict(BASELINES)
    if args.checkpoint:
        methods["model"] = load_model_predict_fn(
            args.checkpoint, parse_overrides(args.set), align_scale=not args.no_align_scale)

    results = {}
    for n in args.frames:
        loader = get_pointodyssey_loader(args.root, split=args.split, batch_size=4,num_frames=n, stride=args.stride,
        num_samples=args.num_samples)
        for name, fn in methods.items():
            tag = f"{name} (N={n})"
            results[tag] = evaluate(fn, loader)
            results[tag + " same-time"] = evaluate(fn, loader, same_time)
            results[tag + " diff-time"] = evaluate(fn, loader, different_time)

    print(format_table(results))
    os.makedirs("results", exist_ok=True)
    out = f"results/{args.split}.json"
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print("saved", out)


if __name__ == "__main__":
    main()