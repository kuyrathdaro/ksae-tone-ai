"""Training loop for structured (root, quality, bass) chord recognition."""

from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from .chords import BASSES, IGNORE, NO_CHORD, QUALITIES, ROOTS, quality_to_basic
from .data import ChordDataset, load_manifest
from .model import ChordNet

_QUALITY_TO_BASIC = torch.tensor(
    [quality_to_basic(i) for i in range(len(QUALITIES))], dtype=torch.long
)


def pick_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


@torch.no_grad()
def evaluate(model: ChordNet, loader: DataLoader, device: str) -> dict[str, float]:
    """Compute root, basic (maj/min/N), rich (root+quality+bass), and bass frame accuracies."""
    model.eval()
    root_ok = basic_ok = rich_ok = bass_ok = total = 0
    for features, labels in loader:
        root_logits, quality_logits, bass_logits = model(features.to(device))
        pred_root = root_logits.argmax(-1).cpu()
        pred_qual = quality_logits.argmax(-1).cpu()
        pred_bass = bass_logits.argmax(-1).cpu()

        true_root = labels[..., 0]
        true_qual = labels[..., 1]
        true_bass = labels[..., 2]
        known = true_root != IGNORE
        if not known.any():
            continue

        pr, pq, pb = pred_root[known], pred_qual[known], pred_bass[known]
        tr, tq, tb = true_root[known], true_qual[known], true_bass[known]

        pred_n = (pr == NO_CHORD) | (pq == NO_CHORD)
        true_n = tr == NO_CHORD

        root_ok += int((pr == tr).sum())
        bass_ok += int((pb == tb).sum())

        basic_match = (true_n & pred_n) | (
            ~true_n & ~pred_n & (pr == tr) & (_QUALITY_TO_BASIC[pq] == _QUALITY_TO_BASIC[tq])
        )
        rich_match = (true_n & pred_n) | (
            ~true_n & ~pred_n & (pr == tr) & (pq == tq) & (pb == tb)
        )
        basic_ok += int(basic_match.sum())
        rich_ok += int(rich_match.sum())
        total += int(known.sum())

    if total == 0:
        raise ValueError("The validation songs have no usable chord labels")
    return {
        "root_accuracy": root_ok / total,
        "basic_accuracy": basic_ok / total,
        "rich_accuracy": rich_ok / total,
        "bass_accuracy": bass_ok / total,
    }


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
    from_checkpoint: str | Path | None = None,
    tuning_jitter_bins: float = 0.6,
    feature_noise: float = 0.05,
    silence_prob: float = 0.03,
) -> Path:
    """Train (or fine-tune from a checkpoint) and return the best validation checkpoint path."""
    torch.manual_seed(seed)
    device = device or pick_device()
    manifest = load_manifest(data_dir)
    feature_config = manifest["features"]
    bins_per_octave = feature_config["bins_per_octave"]
    train_loader = DataLoader(
        ChordDataset(
            data_dir,
            manifest["train"],
            bins_per_octave,
            window=window,
            tuning_jitter_bins=tuning_jitter_bins,
            feature_noise=feature_noise,
            silence_prob=silence_prob,
        ),
        batch_size=batch_size,
        shuffle=True,
        num_workers=workers,
        persistent_workers=workers > 0,
    )
    val_loader = DataLoader(ChordDataset(data_dir, manifest["val"], bins_per_octave))

    if from_checkpoint is not None:
        saved = torch.load(from_checkpoint, map_location="cpu", weights_only=True)
        if saved.get("features") != feature_config:
            raise ValueError(
                "Checkpoint feature settings do not match data_dir manifest features"
            )
        model = ChordNet(**saved["model"]).to(device)
        model.load_state_dict(saved["state_dict"])
    else:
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
            known = int((labels[..., 0] != IGNORE).sum())
            if known == 0:
                continue
            root_logits, quality_logits, bass_logits = model(features.to(device))
            targets = labels.to(device)
            loss = (
                F.cross_entropy(
                    root_logits.flatten(0, 1), targets[..., 0].flatten(), ignore_index=IGNORE
                )
                + F.cross_entropy(
                    quality_logits.flatten(0, 1), targets[..., 1].flatten(), ignore_index=IGNORE
                )
                + 0.5
                * F.cross_entropy(
                    bass_logits.flatten(0, 1), targets[..., 2].flatten(), ignore_index=IGNORE
                )
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * known
            frames += known
        scheduler.step()
        if frames == 0:
            raise ValueError("The training songs have no usable chord labels")

        metrics = evaluate(model, val_loader, device)
        accuracy = metrics["rich_accuracy"]
        print(
            f"epoch {epoch}/{epochs}  loss {loss_sum / frames:.4f}"
            f"  basic {metrics['basic_accuracy']:.4f}  rich {accuracy:.4f}"
            f"  bass {metrics['bass_accuracy']:.4f}"
        )
        if accuracy > best:
            best = accuracy
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "model": model.config,
                    "features": feature_config,
                    "vocab": {
                        "roots": list(ROOTS),
                        "qualities": list(QUALITIES),
                        "basses": list(BASSES),
                    },
                    "metrics": {
                        "val_frame_accuracy": accuracy,
                        "val_root_accuracy": metrics["root_accuracy"],
                        "val_basic_accuracy": metrics["basic_accuracy"],
                        "val_rich_accuracy": accuracy,
                        "val_bass_accuracy": metrics["bass_accuracy"],
                        "epoch": epoch,
                    },
                },
                checkpoint,
            )
    return checkpoint
