"""
HIII more notes for yall 
Real PointOdyssey loader

This return the SAME keys, shapes and conventions as data/dummy_loader.py and an additn one
extra key(xyz_source) that baselines and sanity checks use.

What it does for each sample:

  1. picks a scene and N frames from it (evenly spaced by the `stride`)
  2. center crops each 960x540 frame to a square and resizes to size x size
     Intrinsics are shfited/scaled to match so projection stays exact.
  3. converts PointOdyssey extrinsics (worldtocamera, verified with
     check_extrinsics.py: 0.127 px error) into cameratoworld cam_poses.
  4. samples Q queries. Each query = (source frame, pixel, target frame, reference frame).
     - the pixel is a tracked point VISIBLE in the source frame and inside the crop
     - the target frame can be any of the N frames, so the point may be
       occluded there (vis = 0), those queries are kept on purpose
     - xyz_target = that point's 3D position at the target time, written in
       the ref of cam's coordinates

splits: each scene's frames are divided by time (first 80% train, next 10% val,
last 10% test), so train and test clips never share frames.

Extra key:
  xyz_source [Q, 3] float32 -- the point's position at the SOURCE time, in the
  reference camera's coordinates. The static baseline just predicts this.
"""

import glob
import os

import numpy as np
from PIL import Image

try:
    import torch
    from torch.utils.data import Dataset, DataLoader
except ImportError:  # lets numpy pt be tested without torch
    torch = None
    Dataset = object

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

#fraction of each scenes frames used by each split
SPLITS = {"train": (0.0, 0.8), "val": (0.8, 0.9), "test": (0.9, 1.0)}


class PointOdysseyScene:
    """Load 1 scene folder (anno.npz + rgbs/) into memory once"""

    def __init__(self, scene_dir):
        self.name = os.path.basename(scene_dir.rstrip("/"))
        self.rgb_dir = os.path.join(scene_dir, "rgbs")
        d = np.load(os.path.join(scene_dir, "anno.npz"))
        self.trajs_2d =d["trajs_2d"] #[T, P, 2] pxls in the original image
        self.trajs_3d = d["trajs_3d"] #[T, P, 3]world coordinates
        self.valids = d["valids"] #[T, P] track data is reliable
        self.visibs= d["visibs"] #[T, P] visible (not occluded)
        self.K = d["intrinsics"] #[T, 3, 3]
        self.w2c = d["extrinsics"] #[T, 4, 4]world-to-camera
        self.T = len(self.w2c)
        with Image.open(self.frame_path(0)) as im:
            self.W, self.H = im.size

    def frame_path(self, t):
        return os.path.join(self.rgb_dir, f"rgb_{t:05d}.jpg")


class PointOdysseyClips:
    """numpy-only core, get_sample(idx) returns a dict of numpy arrs"""

    def __init__(self, root, split="train", num_frames=4, stride=5, size=224,
                 num_queries=256, num_samples=1000, same_time_only=False, seed=0,
                 split_mode="temporal"):
        self.split_mode = split_mode
        if split_mode == "scene":
            root = os.path.join(root, split)
        elif split_mode != "temporal":
            raise ValueError(f"Unknown split mode: {split_mode}")

        scene_dirs = sorted(os.path.dirname(p) for p in
                            glob.glob(os.path.join(root, "*", "anno.npz")))
        if not scene_dirs:
            raise FileNotFoundError(f"No */anno.npz found under {root}")
        self.scenes = [PointOdysseyScene(s) for s in scene_dirs]
        self.split = split
        self.N, self.stride, self.size, self.Q = num_frames, stride, size, num_queries
        self.num_samples = num_samples
        self.same_time_only = same_time_only  # fallback: target time = source time
        self.seed = seed + {"train": 0, "val": 100_000, "test": 200_000}[split]

        span = (self.N - 1) * self.stride
        for sc in self.scenes:
            lo, hi = self.frame_range(sc)

            if hi - lo <= span:
                raise ValueError(f"{sc.name}: {split} split has {hi - lo} frames, "
                                 f"needs more than {span}. Lower stride or num_frames.")

    def frame_range(self, scene):
        if self.split_mode == "scene":
            return 0, scene.T

        a, b = SPLITS[self.split]
        return int(a * scene.T), int(b * scene.T)

    def __len__(self):
        return self.num_samples

    def get_sample(self, idx):
        rng = np.random.default_rng(self.seed + idx)
        sc = self.scenes[idx % len(self.scenes)]
        N, S_out, Q = self.N, self.size, self.Q

        #choose frames
        lo, hi = self.frame_range(sc)
        span = (N - 1) * self.stride
        start= rng.integers(lo, hi - span) 
        frames = start + np.arange(N) * self.stride

        #crop and resize geometry
        S = min(sc.W, sc.H)                      
        x0, y0 = (sc.W - S) // 2, (sc.H - S) // 2
        scale = S_out / S

        images= np.empty((N, 3, S_out, S_out), dtype=np.float32)
        for n, t in enumerate(frames):
            with Image.open(sc.frame_path(t)) as im:
                im = im.convert("RGB").crop((x0, y0, x0 + S, y0 + S))
                im =im.resize((S_out, S_out), Image.BILINEAR)

            arr = (np.asarray(im, dtype=np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
            images[n] = arr.transpose(2, 0, 1)

        intrinsics = sc.K[frames].astype(np.float32).copy()

        intrinsics[:, 0, 2] -= x0
        intrinsics[:, 1, 2] -= y0
        intrinsics[:, :2, :] *= scale # scales fx, fy, cx, cy

        w2c = sc.w2c[frames].astype(np.float64)
        cam_poses = np.linalg.inv(w2c).astype(np.float32) #ctow

        timestamps = ((frames - frames[0]) / max(frames[-1] - frames[0], 1)).astype(np.float32)

        #which points can be queried
        uv_all = (sc.trajs_2d[frames] - np.array([x0, y0])) * scale # [N, P, 2]
        in_crop = ((uv_all >= 0) & (uv_all < S_out)).all(-1)
        src_ok = sc.visibs[frames] & sc.valids[frames] & in_crop # [N, P]
        tgt_ok = sc.valids[frames] # [N, P]

        #sample queries
        q_src = np.empty(Q, np.int64)
        q_tgt = np.empty(Q, np.int64)
        q_ref = np.empty(Q, np.int64)
        q_pt = np.empty(Q, np.int64)
        for q in range(Q):
            for xyz in range(50): # retry if a frame pair has no pts
                i = rng.integers(N)
                j = i if self.same_time_only else rng.integers(N)
                cand = np.flatnonzero(src_ok[i] & tgt_ok[j])
                if len(cand):
                    break

            else:
                raise RuntimeError(f"No valid query points in {sc.name} frames {frames}")
            q_src[q], q_tgt[q], q_ref[q] = i, j, rng.integers(N)
            q_pt[q] = rng.choice(cand)

        query_uv = uv_all[q_src, q_pt].astype(np.float32)
        X_tgt = sc.trajs_3d[frames[q_tgt], q_pt]
        X_src = sc.trajs_3d[frames[q_src], q_pt]

        R = w2c[q_ref,:3,:3]
        t = w2c[q_ref,:3,3]

        xyz_target= (np.einsum("qij,qj->qi", R, X_tgt) + t).astype(np.float32)
        xyz_source = (np.einsum("qij,qj->qi", R, X_src) + t).astype(np.float32)

        visibility = sc.visibs[frames[q_tgt], q_pt].astype(np.float32)

        return {
            "images": images,
            "cam_poses": cam_poses,
            "intrinsics": intrinsics,
            "timestamps": timestamps,
            "query_src_idx": q_src,
            "query_uv": query_uv,
            "query_tgt_idx": q_tgt,
            "query_tgt_time": timestamps[q_tgt],
            "query_ref_idx": q_ref,
            "xyz_target": xyz_target,
            "visibility": visibility,
            "xyz_source": xyz_source,
        }


class PointOdysseyDataset(Dataset):
    """PyTorch wrapper: same keys/shapes as the dummy loader (+ xyz_source)."""

    def __init__(self, root, split="train", **kwargs):
        self.core = PointOdysseyClips(root, split=split, **kwargs)

    def __len__(self):
        return len(self.core)

    def __getitem__(self, idx):
        return {k: torch.from_numpy(v) for k, v in self.core.get_sample(idx).items()}


def get_pointodyssey_loader(root="datasets/pointodyssey/sample", split="train", batch_size=2, num_workers=0, **kwargs):
    ds = PointOdysseyDataset(root, split=split, **kwargs)
    return DataLoader(ds, batch_size=batch_size, shuffle=(split == "train"), num_workers=num_workers)


def sanity_check(core, num_samples=3):
   #for queries whose reference frame= source frame, projecting xyz_sourcewith the ref intrinscs must land back on query_uv (~0 px)
    errs = []
    for idx in range(num_samples):
        s = core.get_sample(idx)
        m = s["query_ref_idx"] == s["query_src_idx"]
        K = s["intrinsics"][s["query_ref_idx"][m]]
        p = np.einsum("qij,qj->qi", K, s["xyz_source"][m])
        p = p[:, :2] / p[:, 2:3]
        errs.append(np.linalg.norm(p - s["query_uv"][m], axis=1))
    errs = np.concatenate(errs)
    print(f"reprojection check on {len(errs)} queries: median {np.median(errs):.3f} px, " f"max {errs.max():.3f} px  (should be close to 0)")

    return errs


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="datasets/pointodyssey/sample")
    ap.add_argument("--split", default="train") 
    args = ap.parse_args()

    core = PointOdysseyClips(args.root, split=args.split, num_samples=10)
    print("scenes:", [f"{s.name} ({s.T} frames, {s.trajs_3d.shape[1]} points)" for s in core.scenes])
    sample = core.get_sample(0)
    for k, v in sample.items():
        print(f"{k:15s} {str(v.shape):22s} {v.dtype}")


    print("fraction of queries visible at target:", sample["visibility"].mean())
    sanity_check(core)

    if torch is not None:
        batch = next(iter(get_pointodyssey_loader(args.root, split=args.split, num_samples=10)))
        print("torch batch images:", tuple(batch["images"].shape))
