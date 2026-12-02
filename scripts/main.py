### SETUP ###
import copy
import random

from PIL.Image import module
import numpy as np
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset, TensorDataset
from torchvision import datasets, transforms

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


### DATA ###

generator = torch.Generator().manual_seed(torch.seed)

pin_memory = torch.cuda.is_available()

cache = "data/cache/64x128_gray"
train_dataset = CachedWordClips(cache, "train", flip=True)   # normalized with stats.json
val_dataset = CachedWordClips(cache, "val")
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=2,
                    collate_fn=collate_pad, persistent_workers=True)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=2,
                    collate_fn=collate_pad, persistent_workers=True)

# train_loader = DataLoader(
#     train_dataset, batch_size=batch_size, shuffle=True,
#     num_workers=num_workers, pin_memory=pin_memory
# )
# val_loader = DataLoader(
#     val_dataset, batch_size=batch_size, shuffle=False,
#     num_workers=num_workers, pin_memory=pin_memory
# )
# test_loader = DataLoader(
#     test_set, batch_size=batch_size, shuffle=False,
#     num_workers=num_workers, pin_memory=pin_memory
# )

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
        """Construct a bias-free convolution followed by BatchNorm and ReLU.

        Args:
            in_channels: Number of input feature channels.
            out_channels: Number of output feature channels.
            kernel_size: Convolution kernel size; defaults to 3.
            stride: Convolution stride; defaults to 1.
            padding: Convolution padding; defaults to 1.
            negative_slope: Negative slope for LeakyReLU; defaults to 0.01.
        """
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size, stride, padding, bias=False)
        self.bn = nn.BatchNorm3d(out_channels)
        self.relu = nn.LeakyReLU(inplace=True, negative_slope=negative_slope)

    def forward(self, x):
        """Apply convolution, BatchNorm, and ReLU in that order.

        Args:
            x: Input tensor X of shape (B, in_channels, H, W).

        Returns:
            Tensor of shape (B, out_channels, H_out, W_out), with spatial sizes
            determined by the convolution kernel, stride, and padding.
        """
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
        return x

class LipCNN(nn.Module):
    def __init__(self):
        """Build the prescribed three-stage CNN with two residual blocks per stage.

        Args:
            num_classes: Number of output logits per image; defaults to the 10 CIFAR-10 classes.

        Notes:
            Use stage widths 8, 16, 32, downsample at the start of stages 2 and 3,
            then apply global average pooling and a linear classifier.
        """
        super().__init__()
        
        self.layer1 = ConvBNReLU(3, 8, kernel_size=3, stride=1, padding=1)
        self.layer2 = ConvBNReLU(8, 16, kernel_size=3, stride=1, padding=1)
        self.layer3 = ConvBNReLU(16, 32, kernel_size=3, stride=1, padding=1)
        self.pool = nn.AdaptiveAvgPool3d((1, 1)) #maybe add the two other pooling layers later
        self.fc = nn.Linear(32, NUM_WORDS)

    def forward(self, x):
        """Map a minibatch of RGB images to raw class logits.

        Args:
            x: Input image tensor of shape (B, 3, 32, 32).

        Returns:
            Logits of shape (B, num_classes), without softmax, suitable for cross-entropy.
        """
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.pool(x)
        x = torch.flatten(x, 1)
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


def train_one_epoch(model, loader, criterion, optimizer, device):
    """Train for one epoch and aggregate metrics over all examples.

    Args:
        model: Classification model producing raw logits of shape (B, K).
        loader: Nonempty iterable of (images, labels) minibatches.
        criterion: Mean-reduced classification loss, normally nn.CrossEntropyLoss().
        optimizer: Optimizer used to clear gradients and update model parameters.
        device: Device on which to run the model and minibatches.

    Returns:
        Tuple (average_loss, accuracy), weighted by example count across the
        entire loader. Accuracy is a fraction in [0, 1].

    Notes:
        Set training mode and update parameters in place.
    """
    
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_examples = 0
    for images, labels, lengths, index in loader:
      images = images.to(device, non_blocking=True)
      labels = labels.to(device, non_blocking=True)
      optimizer.zero_grad()
      logits = model(images)
      loss = criterion(logits, labels)
      loss.backward()
      optimizer.step()

      batch_size = labels.size(0)
      total_loss += loss.item() * batch_size
      total_correct += (logits.argmax(dim=1) == labels).sum().item()
      total_examples += batch_size

    return total_loss / total_examples, total_correct / total_examples

@torch.no_grad()
def evaluate(model, loader, criterion, device):
    """Evaluate classification loss and accuracy without gradient updates.

    Args:
        model: Classification model producing raw logits of shape (B, K).
        loader: Nonempty iterable of (images, labels) minibatches.
        criterion: Mean-reduced classification loss, normally nn.CrossEntropyLoss().
        device: Device on which to run the model and minibatches.

    Returns:
        Tuple (average_loss, accuracy), weighted by example count across the
        entire loader. Accuracy is a fraction in [0, 1].

    Notes:
        Set evaluation mode so BatchNorm uses saved running statistics.
    """
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_examples = 0
    for images, labels, lengths, index in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        logits = model(images)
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
    lr=0.1,
    weight_decay=5e-4,
    epochs=50,
    device=DEVICE,
    verbose=True,
):
    """Train with Nesterov SGD and restore the best validation-accuracy checkpoint.

    Args:
        model: CNN to move to device and train in place.
        train_loader: Training minibatches with augmentation and shuffling.
        val_loader: Validation minibatches used for checkpoint selection.
        lr: Initial learning rate alpha; defaults to 0.1.
        weight_decay: SGD L2 penalty coefficient; defaults to 5e-4.
        epochs: Training epochs and CosineAnnealingLR T_max; defaults to 50.
        device: Execution device; defaults to DEVICE.
        verbose: Whether to print epoch metrics; defaults to True.

    Returns:
        History dictionary with train_loss, val_loss, train_acc, val_acc, and
        lr lists. Accuracies are fractions; lr is recorded before each scheduler
        step. The supplied model is restored to its best validation checkpoint.

    Notes:
        Use cross-entropy, SGD momentum=0.9 with nesterov=True and weight_decay,
        and a cosine learning-rate schedule. Do not use test data for selection.
    """
    model = model.to(device)
    criterion = nn.CrossEntropyLoss() #params, lr=0.001, betas=(0.9, 0.999), eps=1e-08, weight_decay=0.01, amsgrad=False, *, maximize=False, foreach=None, capturable=False, differentiable=False, fused=None
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)
    history = {
        "train_loss": [], "val_loss": [],
        "train_acc": [], "val_acc": [], "lr": []
    }
    best_val_acc = -float("inf")
    best_state = copy.deepcopy(model.state_dict())
    for epoch in range(1, epochs + 1):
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

      if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = copy.deepcopy(model.state_dict())

      scheduler.step()

    model.load_state_dict(best_state)
    return history

FINAL_EPOCHS = 2

final_model = LipCNN()
final_model.apply(initialize_weights)

final_history = fit_model(
    final_model,
    train_loader,
    val_loader,
    lr=0.001,
    weight_decay=0.01,
    epochs=FINAL_EPOCHS,
    device=DEVICE,
    verbose=True,
)

def plot_history(history):
    epochs = np.arange(1, len(history["train_loss"]) + 1)

    plt.figure(figsize=(8, 4))
    plt.plot(epochs, history["train_loss"], marker="o", label="Train")
    plt.plot(epochs, history["val_loss"], marker="o", label="Validation")
    plt.xlabel("Epoch")
    plt.ylabel("Cross-Entropy Loss")
    plt.title("Training and Validation Loss")
    plt.legend()
    plt.grid(alpha=0.2)
    plt.show()

    plt.figure(figsize=(8, 4))
    plt.plot(epochs, history["train_acc"], marker="o", label="Train")
    plt.plot(epochs, history["val_acc"], marker="o", label="Validation")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Training and Validation Accuracy")
    plt.legend()
    plt.grid(alpha=0.2)
    plt.show()

    plt.figure(figsize=(8, 4))
    plt.plot(epochs, history["lr"], marker="o")
    plt.xlabel("Epoch")
    plt.ylabel("Learning Rate")
    plt.title("Learning-Rate Schedule")
    plt.grid(alpha=0.2)
    plt.show()

plot_history(final_history)
