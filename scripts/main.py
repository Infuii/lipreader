### SETUP ###
import argparse
import copy
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")  
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  
from src.lipdata import CachedWordClips, collate_pad, time_mask

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

if torch.cuda.is_available():
    DEVICE = torch.device("cuda")
elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
else:
    DEVICE = torch.device("cpu")

NUM_WORDS = 51
CACHE = "data/cache/64x128_gray"

AMP = False # set by --amp

def autocast(device):
    """bf16 mixed precision on CUDA when --amp is on; does nothing otherwise."""
    return torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                          enabled=AMP and device.type == "cuda")

# AG: conv
class ConvBNReLU(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size=3,
        stride=1,
        padding=1,
        negative_slope=0.01,
    ):
        """Construct a bias-free 3D convolution followed by BatchNorm and LeakyReLU.

        Args:
            in_channels: Number of input feature channels.
            out_channels: Number of output feature channels.
            kernel_size: Convolution kernel size (time, height, width); defaults to 3.
            stride: Convolution stride; defaults to 1.
            padding: Convolution padding; defaults to 1.
            negative_slope: Negative slope for LeakyReLU; defaults to 0.01.
        """
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size, stride, padding, bias=False)
        self.bn = nn.BatchNorm3d(out_channels)
        self.relu = nn.LeakyReLU(inplace=True, negative_slope=negative_slope)

    def forward(self, x):
        """Apply convolution, BatchNorm, and LeakyReLU in that order.

        Args:
            x: Input tensor of shape (B, in_channels, T, H, W).

        Returns:
            Tensor of shape (B, out_channels, T, H, W) for the default stride/padding.
        """
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
        return x


POOL_TYPES = {
    # name: which conv layers get a 1x2x2 pool after them, and the pool kind
    "none": ((), None),            # baseline: no pooling between convs
    "max1": ((1,), "max"),         # max pool after layer1
    "max2": ((1, 2), "max"),       # max pool after layer1 and layer2
    "avg2": ((1, 2), "avg"),       # average pool after layer1 and layer2
    "max3": ((1, 2, 3), "max"),    # max pool after all three layers
}


class LipCNN(nn.Module):
    def __init__(self, in_channels=1, pool="max2", dropout=0.0, channels=(8, 16, 32), gru_hidden=0):
        """Three 3D conv blocks (8, 16, 32 channels) with optional 1x2x2 spatial
        pooling after them, then global average pooling over space and over the
        real (unpadded) frames, optional dropout, and a linear layer.

        Args:
            in_channels: 1 for the grayscale cache, 3 for an --rgb cache.
            pool: one of POOL_TYPES ("none", "max1", "max2", "avg2", "max3").
            dropout: dropout probability before the final linear layer (0 = off).
            channels: filters in the three conv layers, e.g. (32, 64, 96).
            gru_hidden: units per direction in a bidirectional GRU over time
                after the CNN (0 = off, the original masked time average only).
        """
        super().__init__()

        c1, c2, c3 = channels
        self.layer1 = ConvBNReLU(in_channels, c1, kernel_size=3, stride=1, padding=1)
        self.layer2 = ConvBNReLU(c1, c2, kernel_size=3, stride=1, padding=1)
        self.layer3 = ConvBNReLU(c2, c3, kernel_size=3, stride=1, padding=1)

        after, kind = POOL_TYPES[pool]
        Pool = nn.MaxPool3d if kind == "max" else nn.AvgPool3d
        # nn.Identity() does nothing, so layers without pooling pass straight through
        self.pool1 = Pool((1, 2, 2)) if 1 in after else nn.Identity()
        self.pool2 = Pool((1, 2, 2)) if 2 in after else nn.Identity()
        self.pool3 = Pool((1, 2, 2)) if 3 in after else nn.Identity()

        feat = c3
        self.gru = None
        if gru_hidden > 0:
            self.gru = nn.GRU(c3, gru_hidden, batch_first=True, bidirectional=True)
            feat = 2 * gru_hidden
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(feat, NUM_WORDS)

    def forward(self, x, lengths):
        """Map a batch of word clips to raw class logits.

        Args:
            x: Clips of shape (B, C, T, 64, 128), zero-padded in time.
            lengths: (B,) number of real frames in each clip.

        Returns:
            Logits of shape (B, 51), without softmax, suitable for cross-entropy.
        """
        x = self.pool1(self.layer1(x))
        x = self.pool2(self.layer2(x))
        x = self.pool3(self.layer3(x))
        # Average over height and width, then over the real frames only.
        x = x.mean(dim=(3, 4))                                   # (B, C, T)

        if self.gru is not None:
            T = x.shape[-1]
            with torch.autocast(device_type=x.device.type, enabled=False):
                # Pack so the GRU skips the zero-padded frames at the end of short clips
                packed = nn.utils.rnn.pack_padded_sequence(
                    x.transpose(1, 2).float(), lengths.cpu().long(), 
                    batch_first=True, enforce_sorted=False)
                out, _ = self.gru(packed)
                out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True, total_length=T)
            x = out.transpose(1, 2)    

        m = time_mask(lengths, x.shape[-1])                      # (B, T): 1 = real frame
        x = (x * m[:, None]).sum(-1) / lengths[:, None]          # (B, C)
        x = self.dropout(x)
        x = self.fc(x)
        return x


def initialize_weights(module):
    """Initialize supported layer weights and biases in place.

    Args:
        module: One nn.Module visited by model.apply(initialize_weights).

    Returns:
        None. Initialize Conv3d with He normal (fan_in, ReLU), BatchNorm3d
        with unit scale and zero shift, and Linear with normal std=0.01
        and zero bias. Leave other module types unchanged.
    """
    if isinstance(module, nn.Conv3d):
        nn.init.kaiming_normal_(
            module.weight, mode="fan_in", nonlinearity="relu"
        )
    elif isinstance(module, nn.BatchNorm3d):
        nn.init.ones_(module.weight)
        nn.init.zeros_(module.bias)
    elif isinstance(module, nn.Linear):
        nn.init.normal_(module.weight, mean=0.0, std=0.01)
        if module.bias is not None:
            nn.init.zeros_(module.bias)


def train_one_epoch(model, loader, criterion, optimizer, device, log_every=200):
    """Train for one epoch and aggregate metrics over all examples.

    Returns:
        Tuple (average_loss, accuracy), weighted by example count across the
        entire loader. Accuracy is a fraction in [0, 1].
    """
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_examples = 0
    start = time.time()
    for step, (images, labels, lengths, index) in enumerate(loader, 1):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        lengths = lengths.to(device, non_blocking=True)  
        optimizer.zero_grad()

        with autocast(device):
            logits = model(images, lengths)
            loss = criterion(logits, labels)

        loss.backward()
        optimizer.step()

        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        total_correct += (logits.argmax(dim=1) == labels).sum().item()
        total_examples += batch_size

        if step % log_every == 0:  # changed: progress + time left in this epoch
            per_step = (time.time() - start) / step
            left = (len(loader) - step) * per_step / 60
            print(f"    batch {step}/{len(loader)}  loss {total_loss / total_examples:.3f}  "
                  f"acc {total_correct / total_examples:.3f}  ~{left:.1f} min left in epoch",
                  flush=True)

    return total_loss / total_examples, total_correct / total_examples


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    """Evaluate classification loss and accuracy without gradient updates.

    Returns:
        Tuple (average_loss, accuracy), weighted by example count across the
        entire loader. Accuracy is a fraction in [0, 1].
    """
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_examples = 0
    for images, labels, lengths, index in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        lengths = lengths.to(device, non_blocking=True) 

        with autocast(device):
            logits = model(images, lengths)
            loss = criterion(logits, labels)

        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        total_correct += (logits.argmax(dim=1) == labels).sum().item()
        total_examples += batch_size

    return total_loss / total_examples, total_correct / total_examples


# AG: fit
def fit_model(
    model,
    train_loader,
    val_loader,
    lr=1e-3,
    weight_decay=0.01,
    epochs=50,
    device=DEVICE,
    verbose=True,
    run_dir=None,
):
    """Train with AdamW and a cosine learning-rate schedule; keep the best
    validation-accuracy checkpoint. Never uses the test set.

    Returns:
        History dictionary with train_loss, val_loss, train_acc, val_acc, lr and
        epoch_min lists. The model is restored to its best validation checkpoint,
        which is also saved to run_dir/best.pt.
    """
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay) 
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)
    history = {
        "train_loss": [], "val_loss": [],
        "train_acc": [], "val_acc": [], "lr": [], "epoch_min": []
    }
    best_val_acc = -float("inf")
    best_state = copy.deepcopy(model.state_dict())
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device
        )
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)

        current_lr = optimizer.param_groups[0]["lr"]
        history["train_loss"].append(float(train_loss))
        history["val_loss"].append(float(val_loss))
        history["train_acc"].append(float(train_acc))
        history["val_acc"].append(float(val_acc))
        history["lr"].append(float(current_lr))
        history["epoch_min"].append((time.time() - t0) / 60)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = copy.deepcopy(model.state_dict())
            if run_dir is not None:  # changed: save the best weights as we go
                torch.save(best_state, run_dir / "best.pt")
        if run_dir is not None:      # changed: save history every epoch
            (run_dir / "history.json").write_text(json.dumps(history, indent=2))
        if verbose:                  # changed: verbose now prints
            print(f"epoch {epoch}/{epochs}  train loss {train_loss:.3f} acc {train_acc:.3f}  |  "
                  f"val loss {val_loss:.3f} acc {val_acc:.3f}  |  lr {current_lr:.2e}  |  "
                  f"{history['epoch_min'][-1]:.1f} min", flush=True)

        scheduler.step()

    model.load_state_dict(best_state)
    return history


def plot_history(history, run_dir):
    epochs = np.arange(1, len(history["train_loss"]) + 1)

    plt.figure(figsize=(8, 4))
    plt.plot(epochs, history["train_loss"], marker="o", label="Train")
    plt.plot(epochs, history["val_loss"], marker="o", label="Validation")
    plt.xlabel("Epoch")
    plt.ylabel("Cross-Entropy Loss")
    plt.title("Training and Validation Loss")
    plt.legend()
    plt.grid(alpha=0.2)
    plt.savefig(run_dir / "loss.png", dpi=120, bbox_inches="tight")  # changed: save, don't show
    plt.close()

    plt.figure(figsize=(8, 4))
    plt.plot(epochs, history["train_acc"], marker="o", label="Train")
    plt.plot(epochs, history["val_acc"], marker="o", label="Validation")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Training and Validation Accuracy")
    plt.legend()
    plt.grid(alpha=0.2)
    plt.savefig(run_dir / "accuracy.png", dpi=120, bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(8, 4))
    plt.plot(epochs, history["lr"], marker="o")
    plt.xlabel("Epoch")
    plt.ylabel("Learning Rate")
    plt.title("Learning-Rate Schedule")
    plt.grid(alpha=0.2)
    plt.savefig(run_dir / "lr.png", dpi=120, bbox_inches="tight")
    plt.close()


def main():  # changed: everything that runs is inside main(), see the bottom of the file
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--run-name", default="baseline")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--pool", default="max2", choices=list(POOL_TYPES),
                    help="where to put 1x2x2 pooling (none = the original baseline)")
    ap.add_argument("--dropout", type=float, default=0.0,
                    help="dropout before the final linear layer, e.g. 0.3")
    ap.add_argument("--limit", type=int, default=None,
                    help="use only this many train/val clips (quick test)")
    ap.add_argument("--pad-frames", type=int, default=0,
                help="extra context frames each side of a word (max 2 with the current cache)")
    ap.add_argument("--channels", type=int, nargs=3, default=[8, 16, 32], help=...)
    ap.add_argument("--gru-hidden", type=int, default=0, help=...)
    ap.add_argument("--amp", action="store_true", help="bf16 mixed precision on CUDA")
    args = ap.parse_args()
    global AMP
    AMP = args.amp

    run_dir = Path("runs") / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "args.json").write_text(json.dumps(vars(args), indent=2))

    ### DATA ###
    generator = torch.Generator().manual_seed(SEED)  
    pin_memory = torch.cuda.is_available()

    train_dataset = CachedWordClips(CACHE, "train", flip=True, pad_frames=args.pad_frames)   # normalized with stats.json
    val_dataset = CachedWordClips(CACHE, "val", pad_frames=args.pad_frames)
    if args.limit:
        train_dataset = Subset(train_dataset, range(min(args.limit, len(train_dataset))))
        val_dataset = Subset(val_dataset, range(min(args.limit, len(val_dataset))))
    common = dict(batch_size=args.batch_size, num_workers=args.workers, collate_fn=collate_pad,
                  pin_memory=pin_memory, persistent_workers=args.workers > 0)
    train_loader = DataLoader(train_dataset, shuffle=True, generator=generator, **common)
    val_loader = DataLoader(val_dataset, shuffle=False, **common)
    print(f"device {DEVICE} | {len(train_dataset):,} train clips, {len(val_dataset):,} val clips "
          f"| {len(train_loader):,} batches per epoch | saving to {run_dir}", flush=True)

    final_model = LipCNN(in_channels=1, pool=args.pool, dropout=args.dropout,
                         channels=args.channels, gru_hidden=args.gru_hidden)
    final_model.apply(initialize_weights)

    final_history = fit_model(
        final_model,
        train_loader,
        val_loader,
        lr=args.lr,
        weight_decay=args.weight_decay,
        epochs=args.epochs,
        device=DEVICE,
        verbose=True,
        run_dir=run_dir,
    )
    plot_history(final_history, run_dir)
    print(f"best val accuracy {max(final_history['val_acc']):.3f}; "
          f"weights, history and plots are in {run_dir}")


if __name__ == "__main__": 
    main()