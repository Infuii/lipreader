import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader

from main import LipCNN, DEVICE, CACHE
from src.lipdata import CachedWordClips, collate_pad
from src.grid_vocab import VOCAB, WORDS_BY_CATEGORY


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()

    run_dir = Path("runs") / args.run_name

    config = json.loads(
        (run_dir / "args.json").read_text()
    )

    model = LipCNN(
        in_channels=1,
        pool=config["pool"],
        dropout=config.get("dropout", 0.0),
        channels=config.get("channels", [8, 16, 32]),
        gru_hidden=config.get("gru_hidden", 0)
    ).to(DEVICE)

    model.load_state_dict(
        torch.load(
            run_dir / "best.pt",
            map_location=DEVICE,
            weights_only=True
        )
    )

    model.eval()

    test_dataset = CachedWordClips(
        CACHE,
        "test",
        pad_frames=config.get("pad_frames", 0)
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        collate_fn=collate_pad
    )

    num_classes = len(VOCAB)

    cm = np.zeros(
        (num_classes, num_classes),
        dtype=np.int64
    )

    with torch.inference_mode():
        for step, (images, labels, lengths, _) in enumerate(
            test_loader, 1
        ):
            images = images.to(DEVICE)
            lengths = lengths.to(DEVICE)

            logits = model(images, lengths)
            predictions = logits.argmax(dim=1)

            np.add.at(
                cm,
                (labels.numpy(), predictions.cpu().numpy()),
                1
            )

            if step % 100 == 0:
                print(f"Batch {step}/{len(test_loader)}")

    row_totals = cm.sum(axis=1, keepdims=True)

    cm_normalized = np.divide(
        cm,
        row_totals,
        out=np.zeros_like(cm, dtype=float),
        where=row_totals != 0
    ) * 100

    pd.DataFrame(
        cm, index=VOCAB, columns=VOCAB
    ).to_csv(run_dir / "confusion_matrix_counts.csv")

    pd.DataFrame(
        cm_normalized, index=VOCAB, columns=VOCAB
    ).to_csv(run_dir / "confusion_matrix_normalized.csv")

    fig, ax = plt.subplots(figsize=(17, 15))

    im = ax.imshow(
        cm_normalized,
        cmap="Blues",
        vmin=0,
        vmax=100
    )

    ax.set_xticks(range(num_classes))
    ax.set_yticks(range(num_classes))

    ax.set_xticklabels(VOCAB, rotation=90, fontsize=9)
    ax.set_yticklabels(VOCAB, fontsize=9)

    ax.set_xlabel("Predicted Word")
    ax.set_ylabel("Actual Word")
    ax.set_title("Test Set Word-Level Confusion Matrix")

    boundary = 0

    for words in WORDS_BY_CATEGORY.values():
        boundary += len(words)

        if boundary < num_classes:
            ax.axhline(
                boundary - 0.5,
                color="gray",
                linewidth=0.8
            )
            ax.axvline(
                boundary - 0.5,
                color="gray",
                linewidth=0.8
            )

    fig.colorbar(
        im, ax=ax, label="Percentage (%)"
    )

    plt.tight_layout()

    plt.savefig(
        run_dir / "confusion_matrix.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    accuracy = np.trace(cm) / cm.sum()

    print(f"Test examples: {cm.sum():,}")
    print(f"Test accuracy: {accuracy:.2%}")
    print(f"Results saved to {run_dir}")

if __name__ == "__main__":
    main()