"""Step 4 (and again after step 5): prove the data pipeline is correct.

Checks for leakage between splits, prints class balance, loads real batches,
times the loader, and saves a picture of a few word clips so you can eyeball
that the cuts are right.

    python scripts/check_pipeline.py                             # reads the JPEGs (slow)
    python scripts/check_pipeline.py --cache data/cache/64x128_gray   # reads the cache
"""

import argparse
import json
import random
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.grid_vocab import CATEGORIES  # noqa: E402
from src.lipdata import CachedWordClips, GridWordClips, collate_pad, time_mask  # noqa: E402


def check_leakage(df):
    print("== 1. Leakage check")
    by_split = {s: set(g.speaker) for s, g in df.groupby("split")}
    vids = {s: set(zip(g.speaker, g.video_id)) for s, g in df.groupby("split")}
    ok = True
    for a in by_split:
        for b in by_split:
            if a < b:
                shared_spk = by_split[a] & by_split[b]
                shared_vid = vids[a] & vids[b]
                if shared_spk or shared_vid:
                    ok = False
                    print(f"  FAIL {a} and {b} share speakers {sorted(shared_spk)} "
                          f"and {len(shared_vid)} videos")
    print("  PASS: no speaker or video appears in two splits" if ok else "  Fix the split!")
    return ok


def class_balance(df):
    print("\n== 2. Size and class balance")
    print(df.pivot_table(index="category", columns="split", values="label",
                         aggfunc="count").reindex(CATEGORIES)
          .loc[:, ["train", "val", "test"]].to_string())
    train = df[df.split == "train"].word.value_counts()
    print(f"  train examples per word: min {train.min()} ({train.idxmin()}), "
          f"max {train.max()} ({train.idxmax()})")
    print(f"  words with no training examples: "
          f"{sorted(set(df.word) - set(train.index)) or 'none'}")
    lens = df.n_frames
    print(f"  frames per word: min {lens.min()}, median {lens.median():.0f}, max {lens.max()}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/manifest.csv")
    ap.add_argument("--data-root", default="data/EGCLLC")
    ap.add_argument("--cache", default=None, help="e.g. data/cache/64x128_gray")
    ap.add_argument("--size", type=int, nargs=2, default=None, metavar=("H", "W"),
                    help="JPEG mode only")
    ap.add_argument("--grayscale", action="store_true", help="JPEG mode only")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--batches", type=int, default=50, help="batches to time")
    ap.add_argument("--out-dir", default="checks")
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(exist_ok=True)

    manifest = Path(args.cache) / "manifest.csv" if args.cache else args.manifest
    df = pd.read_csv(manifest)
    ok = check_leakage(df)
    class_balance(df)

    if args.cache:
        ds = CachedWordClips(args.cache, "train", flip=True)
        raw = CachedWordClips(args.cache, "train", normalize=False)
    else:
        size = tuple(args.size) if args.size else None
        ds = GridWordClips(args.manifest, args.data_root, "train", size=size,
                           grayscale=args.grayscale, flip=True)
        raw = GridWordClips(args.manifest, args.data_root, "train", size=size,
                            grayscale=args.grayscale)

    print("\n== 3. One batch")
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True,
                        num_workers=args.workers, collate_fn=collate_pad,
                        persistent_workers=args.workers > 0)
    it = iter(loader)
    x, labels, lengths, idx = next(it)            # also waits for workers to start
    print(f"  x {tuple(x.shape)} = (batch, channels, frames, height, width), dtype {x.dtype}")
    print(f"  values {x.min():.2f} .. {x.max():.2f}; labels {labels[:8].tolist()}; "
          f"lengths {lengths[:8].tolist()}")
    conv1 = nn.Conv3d(x.shape[1], 32, (3, 5, 5), (1, 2, 2), (1, 2, 2))
    with torch.no_grad():
        y = conv1(x)
    print(f"  through a first Conv3d(…, 32, (3,5,5), stride (1,2,2)): {tuple(y.shape)}")
    m = time_mask(lengths, x.shape[2])
    print(f"  padding mask {tuple(m.shape)}, real frames in clip 0: {int(m[0].sum())}")

    print("\n== 4. Loader speed (worker start-up not counted)")
    t0 = time.time()
    n = 0
    for _ in range(args.batches):
        try:
            n += next(it)[0].shape[0]
        except StopIteration:
            break
    sec = time.time() - t0
    print(f"  {n} clips in {sec:.1f} s with {args.workers} workers "
          f"-> about {sec / n * len(ds) / 60:.1f} min per pass over {len(ds):,} training clips")
    if not args.cache:
        print("  (if this is hours, build the cache: python scripts/cache_clips.py)")

    print("\n== 5. Normalization stats")
    if args.cache:
        st = json.loads((Path(args.cache) / "stats.json").read_text())
        print(f"  from the cache: mean {[round(v, 3) for v in st['mean']]}, "
              f"std {[round(v, 3) for v in st['std']]}")
    else:
        random.seed(0)
        sample = [raw[i][0] for i in random.sample(range(len(raw)), min(500, len(raw)))]
        flat = torch.cat([s.flatten(1) for s in sample], dim=1)   # (C, all pixels)
        mean, std = flat.mean(1).tolist(), flat.std(1).tolist()
        Path("data").mkdir(exist_ok=True)
        Path("data/stats.json").write_text(json.dumps(
            {"size": args.size, "grayscale": args.grayscale, "mean": mean, "std": std},
            indent=2))
        print(f"  mean {[round(v, 3) for v in mean]}, std {[round(v, 3) for v in std]} "
              f"-> data/stats.json")

    print("\n== 6. Picture of sample clips")
    random.seed(1)
    picks = random.sample(range(len(raw)), 6)
    max_t = max(raw[i][0].shape[1] for i in picks)
    fig, axes = plt.subplots(6, max_t, figsize=(max_t * 1.2, 6 * 0.75), squeeze=False)
    for row, i in enumerate(picks):
        clip = raw[i][0]                                  # (C, T, H, W)
        r = raw.rows[i]
        for t in range(max_t):
            ax = axes[row][t]
            ax.axis("off")
            if t < clip.shape[1]:
                img = clip[:, t].permute(1, 2, 0).squeeze(-1).numpy()
                ax.imshow(img, cmap="gray" if clip.shape[0] == 1 else None, vmin=0, vmax=1)
        axes[row][0].set_title(f'{r["speaker"]} {r["video_id"]}: "{r["word"]}" '
                               f'({r["category"]}, frames {r["start_frame"]}-{r["end_frame"] - 1})',
                               loc="left", fontsize=8)
    fig.tight_layout()
    name = "sample_clips_cache.png" if args.cache else "sample_clips.png"
    fig.savefig(out / name, dpi=110)
    print(f"  saved {out / name}: each row should show one mouth saying the word")

    print("\nAll checks done." if ok else "\nLeakage check FAILED - fix before training.")


if __name__ == "__main__":
    main()
