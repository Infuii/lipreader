"""Step 3: cut every sentence into word clips and split by speaker.

Writes three files that the whole team commits and shares:
  data/manifest.csv   one row per word clip (which frames, which word, which split)
  data/splits.json    which speakers are in train / val / test
  data/vocab.json     the 51 words and their label ids

    python scripts/build_manifest.py --data-root data/EGCLLC

The split is by SPEAKER, so no person appears in more than one split.
That is what "unseen speakers" in our research questions requires, and it
stops all six words of a sentence from leaking across splits.
"""

import argparse
import json
import math
import random
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.grid_files import find_align_files, find_frame_dirs, read_align  # noqa: E402
from src.grid_vocab import (CATEGORIES, NON_WORDS, VOCAB, WORD_TO_CATEGORY,  # noqa: E402
                            WORD_TO_ID)


def split_speakers(speakers, n_val, n_test, seed):
    """Shuffle speakers with a fixed seed: first n_test -> test, next n_val -> val."""
    spk = sorted(speakers, key=lambda s: int(s[1:]))
    random.Random(seed).shuffle(spk)
    test, val, train = spk[:n_test], spk[n_test:n_test + n_val], spk[n_test + n_val:]
    order = lambda xs: sorted(xs, key=lambda s: int(s[1:]))  # noqa: E731
    return {"train": order(train), "val": order(val), "test": order(test)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="data/EGCLLC")
    ap.add_argument("--images", default="lip_images")
    ap.add_argument("--aligns", default="GRID_alignments")
    ap.add_argument("--out-dir", default="data")
    ap.add_argument("--units-per-frame", type=float, default=1000.0,
                    help="align timestamp units per video frame (check with inspect_data.py)")
    ap.add_argument("--val-speakers", type=int, default=6)
    ap.add_argument("--test-speakers", type=int, default=7)
    ap.add_argument("--seed", type=int, default=4343)
    args = ap.parse_args()

    root = Path(args.data_root)
    img_root, align_root = root / args.images, root / args.aligns
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    frames = find_frame_dirs(img_root)
    aligns = find_align_files(align_root)
    keys = sorted(frames.keys() & aligns.keys(), key=lambda k: (int(k[0][1:]), k[1]))
    print(f"videos with both frames and alignments: {len(keys):,}")
    print(f"  frames only: {len(frames.keys() - aligns.keys())}, "
          f"alignments only: {len(aligns.keys() - frames.keys())}")

    rows = []
    skipped = Counter()
    for spk, vid in keys:
        frame_dir, n_frames = frames[(spk, vid)]
        words = [r for r in read_align(aligns[(spk, vid)]) if r[2] not in NON_WORDS]
        if len(words) != 6:
            skipped["sentence does not have 6 words"] += 1
            continue
        if any(w not in WORD_TO_ID for _, _, w in words):
            skipped["word not in GRID vocabulary"] += 1
            continue
        for pos, (start, end, word) in enumerate(words):
            # [start_frame, end_frame) in 0-based frame indices
            s = max(0, int(math.floor(start / args.units_per_frame)))
            e_raw = int(math.ceil(end / args.units_per_frame))
            if e_raw > n_frames + 1:
                skipped["word runs past the end of a short video (dropped)"] += 1
                continue
            e = min(n_frames, e_raw)
            if e <= s:
                skipped["word has no frames (dropped)"] += 1
                continue
            rows.append({
                "speaker": spk,
                "video_id": vid,
                "frames_dir": frame_dir.relative_to(root).as_posix(),
                "video_frames": n_frames,
                "position": pos,
                "category": CATEGORIES[pos],
                "word": word,
                "label": WORD_TO_ID[word],
                "start_frame": s,
                "end_frame": e,
                "n_frames": e - s,
            })
            if WORD_TO_CATEGORY[word] != CATEGORIES[pos]:
                skipped["word in unexpected position (kept)"] += 1

    df = pd.DataFrame(rows)
    speakers = sorted(df.speaker.unique(), key=lambda s: int(s[1:]))
    if args.val_speakers + args.test_speakers >= len(speakers):
        sys.exit(f"Only {len(speakers)} speakers found; lower --val-speakers/--test-speakers.")
    splits = split_speakers(speakers, args.val_speakers, args.test_speakers, args.seed)
    spk_to_split = {s: name for name, ss in splits.items() for s in ss}
    df.insert(0, "split", df.speaker.map(spk_to_split))

    df.to_csv(out / "manifest.csv", index=False)
    (out / "splits.json").write_text(json.dumps(
        {"seed": args.seed, "units_per_frame": args.units_per_frame, **splits}, indent=2))
    (out / "vocab.json").write_text(json.dumps(
        {"vocab": VOCAB, "categories": CATEGORIES,
         "word_to_category": WORD_TO_CATEGORY}, indent=2))

    print(f"\nword clips written: {len(df):,}  ->  {out / 'manifest.csv'}")
    for reason, n in skipped.items():
        print(f"  note: {reason}: {n}")
    print("\nsplit       speakers  word clips   share")
    for name in ("train", "val", "test"):
        n = (df.split == name).sum()
        print(f"  {name:<8} {len(splits[name]):>8}  {n:>10,}   {n / len(df):5.1%}   "
              f"{' '.join(splits[name])}")
    print(f"\nclip length in frames: min {df.n_frames.min()}, median {df.n_frames.median():.0f}, "
          f"max {df.n_frames.max()}")


if __name__ == "__main__":
    main()
