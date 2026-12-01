"""PyTorch Datasets for GRID word clips (one word = one training example).

Each item is the mouth-crop frames for ONE word, cut out of its sentence
using the .align timestamps (see scripts/build_manifest.py).

Use CachedWordClips for training. It reads from the packed files made by
scripts/cache_clips.py, which is far faster than opening millions of JPEGs.

    train = CachedWordClips("data/cache/64x128_gray", "train", flip=True)
    loader = DataLoader(train, batch_size=32, shuffle=True, num_workers=2,
                        collate_fn=collate_pad)
    for x, labels, lengths, idx in loader:
        # x:       (B, C, T, H, W) float, normalized, zero-padded in time
        # labels:  (B,)  word ids 0..50 (see data/vocab.json)
        # lengths: (B,)  real number of frames per clip (use for masked pooling)
        # idx:     (B,)  row in ds.df, to look up speaker/category during evaluation
        ...

GridWordClips reads the JPEGs directly. It is slow, but it is what
cache_clips.py and the checks are built on.
"""

import json
import math
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
from torchvision.io import ImageReadMode, read_image
from torchvision.transforms.functional import gaussian_blur

from src.grid_files import list_frames


def degrade_and_resize(x, size=None, quality_scale=1.0, blur_sigma=0.0):
    """x: (T, C, H, W) float 0..1. Optional blur / downscale (RQ2), then resize."""
    target = size or tuple(x.shape[-2:])
    if blur_sigma > 0:
        k = 2 * math.ceil(3 * blur_sigma) + 1
        x = gaussian_blur(x, [k, k], [blur_sigma, blur_sigma])
    if quality_scale < 1.0:
        x = F.interpolate(x, scale_factor=quality_scale, mode="area")
        x = F.interpolate(x, size=target, mode="bilinear", align_corners=False)
    elif size is not None and tuple(size) != tuple(x.shape[-2:]):
        x = F.interpolate(x, size=target, mode="bilinear", align_corners=False,
                          antialias=True)
    return x


def _finish(x, flip, mean, std):
    """(T, C, H, W) -> optional flip + normalize -> (C, T, H, W) for Conv3d."""
    if flip and random.random() < 0.5:
        x = x.flip(-1)
    if mean is not None:
        x = (x - mean) / std
    return x.permute(1, 0, 2, 3).contiguous()


class CachedWordClips(Dataset):
    """Fast dataset: word clips read from data/cache/<name>/<split>.u8."""

    def __init__(self, cache_dir, split,
                 flip=False,           # random left-right flip (training only)
                 pad_frames=0,         # extra context frames each side (max = cache margin)
                 quality_scale=1.0,    # RQ2: <1 shrinks then re-enlarges (e.g. 0.5, 0.25)
                 blur_sigma=0.0,       # RQ2: Gaussian blur strength in pixels
                 normalize=True,       # use mean/std from <cache_dir>/stats.json
                 speakers=None):       # optional: keep only these speakers (small runs)
        self.dir = Path(cache_dir)
        meta_path = self.dir / "meta.json"
        if not meta_path.exists():
            raise FileNotFoundError(f"{meta_path} missing: run scripts/cache_clips.py first "
                                    "(and let it finish)")
        self.meta = json.loads(meta_path.read_text())
        if pad_frames > self.meta["margin"]:
            raise ValueError(f"pad_frames={pad_frames} but the cache only stores "
                             f"{self.meta['margin']} extra frames per side")
        df = pd.read_csv(self.dir / "manifest.csv")
        df = df[df.split == split]
        if speakers is not None:
            df = df[df.speaker.isin(speakers)]
        self.df = df.reset_index(drop=True)
        self.rows = self.df.to_dict("records")
        self.path = self.dir / f"{split}.u8"
        C, H, W = self.meta["channels"], *self.meta["size"]
        self.shape = (self.meta["frames"][split], C, H, W)
        self.flip, self.pad_frames = flip, pad_frames
        self.quality_scale, self.blur_sigma = quality_scale, blur_sigma
        self.mean = self.std = None
        if normalize:
            st = json.loads((self.dir / "stats.json").read_text())
            self.mean = torch.tensor(st["mean"])[:, None, None]
            self.std = torch.tensor(st["std"])[:, None, None]
        self._arr = None   # opened lazily, once per DataLoader worker

    def __getstate__(self):          # don't send the open file to worker processes
        state = self.__dict__.copy()
        state["_arr"] = None
        return state

    def _array(self):
        if self._arr is None:
            self._arr = np.memmap(self.path, dtype=np.uint8, mode="r", shape=self.shape)
        return self._arr

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        s = max(r["span_start"], r["start_frame"] - self.pad_frames)
        e = min(r["span_end"], r["end_frame"] + self.pad_frames)
        a = r["cache_offset"] + (s - r["span_start"])
        x = torch.from_numpy(np.array(self._array()[a:a + (e - s)])).float() / 255.0
        x = degrade_and_resize(x, None, self.quality_scale, self.blur_sigma)
        x = _finish(x, self.flip, self.mean, self.std)
        return x, r["label"], x.shape[1], i


class GridWordClips(Dataset):
    """Slow dataset: reads the JPEG frames directly from data/EGCLLC."""

    def __init__(self, manifest_csv, data_root, split,
                 size=None,            # (H, W) to resize to, e.g. (64, 128); None keeps 80x160
                 grayscale=False,      # 1 channel instead of 3
                 flip=False,
                 pad_frames=0,
                 quality_scale=1.0,
                 blur_sigma=0.0,
                 mean=None, std=None,  # normalization after /255
                 speakers=None):
        df = pd.read_csv(manifest_csv)
        df = df[df.split == split]
        if speakers is not None:
            df = df[df.speaker.isin(speakers)]
        self.df = df.reset_index(drop=True)
        self.rows = self.df.to_dict("records")
        self.root = Path(data_root)
        self.size, self.grayscale, self.flip = size, grayscale, flip
        self.pad_frames = pad_frames
        self.quality_scale, self.blur_sigma = quality_scale, blur_sigma
        self.mean, self.std = mean, std
        self._frame_lists = {}  # cache of sorted frame names per video folder

    def __len__(self):
        return len(self.rows)

    def _frames(self, frames_dir):
        if frames_dir not in self._frame_lists:
            self._frame_lists[frames_dir] = list_frames(self.root / frames_dir)
        return self._frame_lists[frames_dir]

    def __getitem__(self, i):
        r = self.rows[i]
        names = self._frames(r["frames_dir"])
        s = max(0, r["start_frame"] - self.pad_frames)
        e = min(len(names), r["end_frame"] + self.pad_frames)
        mode = ImageReadMode.GRAY if self.grayscale else ImageReadMode.RGB
        folder = self.root / r["frames_dir"]
        imgs = [read_image(str(folder / n), mode) for n in names[s:e]]
        x = torch.stack(imgs).float() / 255.0           # (T, C, H, W), values 0..1
        x = degrade_and_resize(x, self.size, self.quality_scale, self.blur_sigma)
        x = _finish(x, self.flip, self.mean, self.std)
        return x, r["label"], x.shape[1], i


def collate_pad(batch):
    """Stack clips of different lengths by zero-padding the time axis."""
    xs, labels, lengths, idx = zip(*batch)
    C, _, H, W = xs[0].shape
    out = xs[0].new_zeros(len(xs), C, max(lengths), H, W)
    for j, x in enumerate(xs):
        out[j, :, :x.shape[1]] = x
    return out, torch.tensor(labels), torch.tensor(lengths), torch.tensor(idx)


def time_mask(lengths, T):
    """(B, T) float mask: 1 for real frames, 0 for padding. Use it to average over
    real frames only, e.g.  (feat * m[:, None]).sum(-1) / lengths[:, None]"""
    return (torch.arange(T, device=lengths.device)[None, :] < lengths[:, None]).float()
