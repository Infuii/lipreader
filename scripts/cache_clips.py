"""Step 5: pack the word clips into one big file per split, so training is fast.

Reading ~2.5 million small JPEGs at random is slow (hours per epoch on a hard
drive). This reads every video ONCE, in the order the files sit on disk,
resizes the frames, and writes them as raw bytes:

  data/cache/64x128_gray/train.u8, val.u8, test.u8   frames (uint8)
  data/cache/64x128_gray/manifest.csv                where each word clip is
  data/cache/64x128_gray/meta.json, stats.json       shape info, mean/std

Only the speaking part of each video is stored (first word to last word, plus
--margin frames each side), so silence at the start and end is skipped.

    python scripts/cache_clips.py                  # 64x128 grayscale (~16 GB)
    python scripts/cache_clips.py --rgb            # 64x128 color (~3x the space)

It prints a time estimate as it goes. If it is interrupted, run it again:
it starts over.
"""

import argparse
import json
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torchvision.io import ImageReadMode, decode_jpeg, read_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.grid_files import list_frames  # noqa: E402

SPLITS = ("train", "val", "test")


def video_table(df, margin, data_root):
    """One row per video: which frames to keep, and where they go in the cache."""
    v = (df.groupby(["speaker", "video_id"], sort=False)
           .agg(split=("split", "first"), frames_dir=("frames_dir", "first"),
                video_frames=("video_frames", "first"),
                first=("start_frame", "min"), last=("end_frame", "max"))
           .reset_index())
    v["span_start"] = (v["first"] - margin).clip(lower=0)
    v["span_end"] = np.minimum(v["last"] + margin, v["video_frames"])
    v["span_len"] = v.span_end - v.span_start

    # Read videos in the order tar wrote them (that is how they sit on disk).
    listing = Path(data_root) / "lip_images.txt"
    if listing.exists():
        order = {line.strip(): i for i, line in enumerate(listing.read_text().splitlines())}
        v["order"] = v.frames_dir.map(order).fillna(len(order)).astype(int)
    else:
        v["order"] = 0
    v["spk_num"] = v.speaker.str[1:].astype(int)
    v = v.sort_values(["order", "spk_num", "video_id"]).reset_index(drop=True)

    v["cache_offset"] = 0
    for split in SPLITS:
        m = v.split == split
        v.loc[m, "cache_offset"] = v.loc[m, "span_len"].cumsum() - v.loc[m, "span_len"]
    return v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/manifest.csv")
    ap.add_argument("--data-root", default="data/EGCLLC")
    ap.add_argument("--out-dir", default="data/cache")
    ap.add_argument("--size", type=int, nargs=2, default=[64, 128], metavar=("H", "W"))
    ap.add_argument("--rgb", action="store_true", help="keep color (3x the disk space)")
    ap.add_argument("--margin", type=int, default=2,
                    help="extra frames kept around the speech (max pad_frames later)")
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()

    torch.set_num_threads(1)          # parallelism comes from the reader threads
    H, W = args.size
    C = 3 if args.rgb else 1
    mode = ImageReadMode.RGB if args.rgb else ImageReadMode.GRAY
    out = Path(args.out_dir) / f"{H}x{W}_{'rgb' if args.rgb else 'gray'}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "meta.json").unlink(missing_ok=True)   # marks the cache as unfinished
    root = Path(args.data_root)

    df = pd.read_csv(args.manifest)
    vids = video_table(df, args.margin, root)
    frames = {s: int(vids.loc[vids.split == s, "span_len"].sum()) for s in SPLITS}
    frame_bytes = C * H * W
    need = sum(frames.values()) * frame_bytes
    free = shutil.disk_usage(out).free
    print(f"{len(vids):,} videos, {sum(frames.values()):,} frames to store "
          f"({need / 1e9:.1f} GB; {free / 1e9:.1f} GB free on that drive)")
    if need > free * 0.95:
        sys.exit("Not enough disk space. Free some up, or use a smaller --size.")

    arrays = {s: np.memmap(out / f"{s}.u8", dtype=np.uint8, mode="w+",
                           shape=(max(frames[s], 1), C, H, W)) for s in SPLITS}

    def load(row):
        folder = root / row.frames_dir
        names = list_frames(folder)[row.span_start:row.span_end]
        imgs = [decode_jpeg(read_file(str(folder / n)), mode=mode) for n in names]
        x = torch.stack(imgs).float()                       # (T, C, 80, 160)
        x = F.interpolate(x, size=(H, W), mode="bilinear", align_corners=False,
                          antialias=True)
        return x.round().clamp(0, 255).to(torch.uint8).numpy()

    t0 = time.time()
    rows = list(vids.itertuples(index=False))
    chunk = 256
    with ThreadPoolExecutor(args.threads) as ex:
        for c in range(0, len(rows), chunk):
            batch = rows[c:c + chunk]
            for row, x in zip(batch, ex.map(load, batch)):
                if len(x) != row.span_len:
                    sys.exit(f"{row.frames_dir}: expected {row.span_len} frames, got {len(x)}")
                arrays[row.split][row.cache_offset:row.cache_offset + row.span_len] = x
            done = min(c + chunk, len(rows))
            rate = done / (time.time() - t0)
            print(f"  {done:,}/{len(rows):,} videos  ({rate:.0f}/s, "
                  f"about {(len(rows) - done) / rate / 60:.0f} min left)", flush=True)
    for a in arrays.values():
        a.flush()
    print(f"packed in {(time.time() - t0) / 60:.1f} min")

    # Word-clip index: the original manifest plus where each clip's video sits.
    keep = ["speaker", "video_id", "span_start", "span_end", "cache_offset"]
    clips = df.merge(vids[keep], on=["speaker", "video_id"], how="left")
    clips.to_csv(out / "manifest.csv", index=False)

    # Normalization stats from 20,000 random training frames.
    rng = np.random.default_rng(0)
    pick = np.sort(rng.choice(frames["train"], size=min(20000, frames["train"]),
                              replace=False))
    sample = arrays["train"][pick].astype(np.float32) / 255.0   # (N, C, H, W)
    stats = {"mean": sample.mean(axis=(0, 2, 3)).tolist(),
             "std": sample.std(axis=(0, 2, 3)).tolist()}
    (out / "stats.json").write_text(json.dumps(stats, indent=2))

    meta = {"size": [H, W], "channels": C, "margin": args.margin, "frames": frames,
            "source": args.manifest}
    (out / "meta.json").write_text(json.dumps(meta, indent=2))   # written last = finished
    print(f"cache ready: {out}  (mean {[round(m, 3) for m in stats['mean']]}, "
          f"std {[round(s, 3) for s in stats['std']]})")


if __name__ == "__main__":
    main()
