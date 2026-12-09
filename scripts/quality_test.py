r"""RQ2: how does video quality affect accuracy?

Evaluates one trained run on the TEST set several times: once on clean video,
then with each frame shrunk and re-enlarged (lower resolution) or blurred.
Nothing is retrained. Results go to runs/<run>/quality_results.csv and
runs/<run>/quality_results.png.

    python scripts\quality_test.py --run-name final_max3_35ep
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
from main import LipCNN, DEVICE, CACHE  # noqa: E402  (main.py also adds the repo root)
from src.lipdata import CachedWordClips, collate_pad  # noqa: E402
from src.grid_vocab import CATEGORIES, WORD_TO_CATEGORY, VOCAB  # noqa: E402

# (label, quality_scale, blur_sigma). quality_scale 0.5 = 32x64 pixels, 0.25 = 16x32.
SETTINGS = [
    ("clean", 1.0, 0.0),
    ("half resolution (32x64)", 0.5, 0.0),
    ("quarter resolution (16x32)", 0.25, 0.0),
    ("blur sigma 1", 1.0, 1.0),
    ("blur sigma 2", 1.0, 2.0),
]


def evaluate(model, loader, labels_all):
    preds = []
    with torch.inference_mode():
        for images, labels, lengths, _ in loader:
            logits = model(images.to(DEVICE), lengths.to(DEVICE))
            preds.append(logits.argmax(dim=1).cpu())
    preds = torch.cat(preds).numpy()
    correct = preds == labels_all
    cats = np.array([WORD_TO_CATEGORY[VOCAB[y]] for y in labels_all])
    row = {"overall": correct.mean()}
    for c in CATEGORIES:
        row[c] = correct[cats == c].mean()
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--limit", type=int, default=None, help="only this many test clips (quick check)")
    args = ap.parse_args()

    run_dir = Path("runs") / args.run_name
    config = json.loads((run_dir / "args.json").read_text())
    model = LipCNN(
        in_channels=1,
        pool=config["pool"],
        dropout=config.get("dropout", 0.0),
        channels=config.get("channels", [8, 16, 32]),
        gru_hidden=config.get("gru_hidden", 0),
    ).to(DEVICE)
    model.load_state_dict(torch.load(run_dir / "best.pt", map_location=DEVICE, weights_only=True))
    model.eval()

    rows = []
    for label, scale, sigma in SETTINGS:
        t0 = time.time()
        ds = CachedWordClips(CACHE, "test", pad_frames=config.get("pad_frames", 0),
                             quality_scale=scale, blur_sigma=sigma)
        if args.limit:
            ds = torch.utils.data.Subset(ds, range(min(args.limit, len(ds))))
        base = ds.dataset if isinstance(ds, torch.utils.data.Subset) else ds
        idx = ds.indices if isinstance(ds, torch.utils.data.Subset) else range(len(base))
        labels_all = base.df.label.values[list(idx)]
        loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.workers, collate_fn=collate_pad)
        row = {"setting": label, "quality_scale": scale, "blur_sigma": sigma,
               **evaluate(model, loader, labels_all)}
        rows.append(row)
        print(f"{label:28s} test acc {row['overall']:.1%}  "
              f"(letters {row['letter']:.1%})  [{(time.time() - t0) / 60:.1f} min]", flush=True)
        pd.DataFrame(rows).to_csv(run_dir / "quality_results.csv", index=False)  # save as we go

    df = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    x = np.arange(len(df))
    ax.bar(x, df.overall * 100, color="#4C72B0")
    for i, v in enumerate(df.overall * 100):
        ax.text(i, v + 1, f"{v:.1f}%", ha="center", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(df.setting, rotation=20, ha="right")
    ax.set_ylabel("Test accuracy (%)")
    ax.set_ylim(0, 100)
    ax.set_title(f"RQ2: video quality vs accuracy ({args.run_name})")
    plt.tight_layout()
    plt.savefig(run_dir / "quality_results.png", dpi=200)
    print(f"saved {run_dir / 'quality_results.csv'} and quality_results.png")


if __name__ == "__main__":
    main()