"""Step 2: look at the downloaded data before building anything on it.

Prints the folder layout, speaker and video counts, image size, frames per
video, and checks what unit the .align timestamps are in.

    python scripts/inspect_data.py --data-root data/EGCLLC
"""

import argparse
import random
import statistics
import sys
from collections import Counter
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.grid_files import find_align_files, find_frame_dirs, list_frames, read_align  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="data/EGCLLC")
    ap.add_argument("--images", default="lip_images")
    ap.add_argument("--aligns", default="GRID_alignments")
    ap.add_argument("--sample", type=int, default=300, help="videos to sample for size checks")
    args = ap.parse_args()

    root = Path(args.data_root)
    img_root, align_root = root / args.images, root / args.aligns
    for p in (img_root, align_root):
        if not p.exists():
            sys.exit(f"Missing {p}. Did you extract the .tar files? (see README step 1)")

    print("== Top of the folder tree")
    for top in (img_root, align_root):
        print(f"  {top}/")
        for child in sorted(top.iterdir())[:3]:
            print(f"    {child.name}/  ->  {[c.name for c in sorted(child.iterdir())[:3]]} ...")

    print("\n== Scanning (this can take a minute on the full dataset)")
    frames = find_frame_dirs(img_root)
    aligns = find_align_files(align_root)
    both = frames.keys() & aligns.keys()
    print(f"  videos with frames:      {len(frames):,}")
    print(f"  videos with alignments:  {len(aligns):,}")
    print(f"  videos with both:        {len(both):,}")
    spk_counts = Counter(s for s, _ in both)
    speakers = sorted(spk_counts, key=lambda s: int(s[1:]))
    print(f"  speakers ({len(speakers)}): {' '.join(speakers)}")
    print(f"  videos per speaker: min {min(spk_counts.values())}, max {max(spk_counts.values())}")
    missing = sorted({f"s{i}" for i in range(1, 35)} - set(speakers), key=lambda s: int(s[1:]))
    print(f"  speakers s1-s34 with no usable videos: {missing or 'none'}  (s21 is expected)")

    random.seed(0)
    sample = random.sample(sorted(both), min(args.sample, len(both)))

    print("\n== Images")
    sizes = Counter()
    n_frames = []
    for key in sample:
        d, n = frames[key]
        n_frames.append(n)
        first = list_frames(d)[0]
        with Image.open(d / first) as im:
            sizes[(im.size, im.mode)] += 1
    for (wh, mode), c in sizes.most_common():
        print(f"  {wh[0]} x {wh[1]} (W x H), mode {mode}: {c} of {len(sample)} sampled videos")
    print(f"  frames per video: min {min(n_frames)}, median {statistics.median(n_frames)}, "
          f"max {max(n_frames)}  (GRID clips are 3 s at 25 fps = 75)")
    names = list_frames(frames[sample[0]][0])
    print(f"  frame file names look like: {names[:3]} ... {names[-1]}")

    print("\n== Alignments")
    example = aligns[sample[0]]
    print(f"  example file {example}:")
    for row in read_align(example):
        print(f"    {row[0]:>6} {row[1]:>6} {row[2]}")
    ratios = []
    for key in sample:
        rows = read_align(aligns[key])
        if rows:
            ratios.append(rows[-1][1] / frames[key][1])
    upf = statistics.median(ratios)
    print(f"  last timestamp / frame count (median): {upf:.0f} units per frame")
    if 900 <= upf <= 1100:
        print("  -> timestamps are in units of 1/1000 frame: frame = timestamp / 1000 (40 ms per frame).")
        print("     Use --units-per-frame 1000 in build_manifest.py (the default).")
    else:
        print("  -> NOT the expected 1000 per frame. Pass --units-per-frame "
              f"{upf:.0f} to build_manifest.py and tell the team.")


if __name__ == "__main__":
    main()
