"""Training loop."""

from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from .chords import IGNORE, LABELS
from .data import ChordDataset, load_manifest
from .model import ChordNet


def pick_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


@torch.no_grad()
def evaluate(model: ChordNet, loader: DataLoader, device: str) -> float:
    """Fraction of labelled frames predicted correctly (major/minor/N vocabulary)."""
    model.eval()
    correct = total = 0
    for features, labels in loader:
        predicted = model(features.to(device)).argmax(-1).cpu()
        known = labels != IGNORE
        correct += int((predicted[known] == labels[known]).sum())
        total += int(known.sum())
    if total == 0:
        raise ValueError("The validation songs have no usable chord labels")
    return correct / total


def train(
    data_dir: str | Path,
    out_dir: str | Path,
    epochs: int = 60,
    batch_size: int = 32,
    learning_rate: float = 1e-3,
    window: int = 256,
    workers: int = 2,
    seed: int = 0,
    device: str | None = None,
) -> Path:
    """Train and return the path of the checkpoint with the best validation accuracy."""
    torch.manual_seed(seed)
    device = device or pick_device()
    manifest = load_manifest(data_dir)
    feature_config = manifest["features"]
    bins_per_octave = feature_config["bins_per_octave"]
    train_loader = DataLoader(
        ChordDataset(data_dir, manifest["train"], bins_per_octave, window=window),
        batch_size=batch_size,
        shuffle=True,
        num_workers=workers,
        persistent_workers=workers > 0,
    )
    val_loader = DataLoader(ChordDataset(data_dir, manifest["val"], bins_per_octave))

    model = ChordNet(feature_config["n_bins"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)
    checkpoint = Path(out_dir) / "best.pt"
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    best = -1.0
    for epoch in range(1, epochs + 1):
        model.train()
        loss_sum = frames = 0
        for features, labels in train_loader:
            known = int((labels != IGNORE).sum())
            if known == 0:
                continue
            logits = model(features.to(device))
            loss = F.cross_entropy(
                logits.flatten(0, 1), labels.to(device).flatten(), ignore_index=IGNORE
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * known
            frames += known
        scheduler.step()
        if frames == 0:
            raise ValueError("The training songs have no usable chord labels")

        accuracy = evaluate(model, val_loader, device)
        print(f"epoch {epoch}/{epochs}  loss {loss_sum / frames:.4f}  val_acc {accuracy:.4f}")
        if accuracy > best:
            best = accuracy
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "model": model.config,
                    "features": feature_config,
                    "labels": list(LABELS),
                    "metrics": {"val_frame_accuracy": accuracy, "epoch": epoch},
                },
                checkpoint,
            )
    return checkpoint
