from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

# Asegura que los imports "from src..." funcionen al correr "python src/train.py"
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import ConcatDataset, DataLoader

from src.dataset import NUM_CLASSES, PlateDataset, ctc_collate_fn
from src.model import CRNN
from src.utils import evaluate_predictions, get_device, greedy_decode


def compute_ctc_loss(
    criterion: nn.CTCLoss,
    logits: torch.Tensor,
    targets: torch.Tensor,
    target_lengths: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    # CTCLoss exige (T, N, C) en log-probabilidades
    log_probs = logits.log_softmax(dim=2).permute(1, 0, 2)
    input_lengths = torch.full(
        size=(logits.size(0),),
        fill_value=logits.size(1),  # T = 32
        dtype=torch.long,
        device="cpu" if device.type == "mps" else device,
    )

    if device.type == "mps":
        return criterion(log_probs.cpu(), targets, input_lengths, target_lengths)
    return criterion(log_probs, targets.to(device), input_lengths, target_lengths.to(device))


def train_one_epoch(
    model: CRNN,
    loader: DataLoader,
    criterion: nn.CTCLoss,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    model.train()
    running_loss = 0.0

    for images, targets, target_lengths, _ in loader:
        images = images.to(device)

        optimizer.zero_grad()
        logits = model(images)
        loss = compute_ctc_loss(criterion, logits, targets, target_lengths, device)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()

        running_loss += loss.item() * images.size(0)

    return running_loss / max(1, len(loader.dataset))


@torch.no_grad()
def validate(
    model: CRNN,
    loader: DataLoader,
    criterion: nn.CTCLoss,
    device: torch.device,
) -> tuple[float, dict[str, float], list[tuple[str, str, float]]]:
    model.eval()
    running_loss = 0.0
    all_preds: list[str] = []
    all_targets: list[str] = []
    ejemplos: list[tuple[str, str, float]] = []

    for images, targets, target_lengths, raw_labels in loader:
        images = images.to(device)
        logits = model(images)
        loss = compute_ctc_loss(criterion, logits, targets, target_lengths, device)
        running_loss += loss.item() * images.size(0)

        decoded = greedy_decode(logits.cpu())
        for real, (pred, conf) in zip(raw_labels, decoded):
            all_targets.append(real)
            all_preds.append(pred)
            if len(ejemplos) < 4:
                ejemplos.append((real, pred, conf))

    avg_loss = running_loss / max(1, len(loader.dataset))
    metrics = evaluate_predictions(all_preds, all_targets)
    return avg_loss, metrics, ejemplos


def main():
    parser = argparse.ArgumentParser(description="Entrenamiento CRNN-CTC para lectura de placas")
    parser.add_argument("--train-dir", default="data/raw/imgs/train", help="Carpeta de placas train")
    parser.add_argument("--val-dir", default="data/raw/imgs/val", help="Carpeta de placas val")
    parser.add_argument("--epochs", type=int, default=50, help="Número de épocas (doc: 50-100)")
    parser.add_argument("--batch-size", type=int, default=64, help="Tamaño de lote (doc: 64-128)")
    parser.add_argument("--lr", type=float, default=1e-3, help="Tasa de aprendizaje inicial")
    parser.add_argument("--out", default="checkpoints/crnn_candidate.pt", help="Ruta nueva para el modelo")
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), help="Por defecto, detección automática")
    parser.add_argument("--seed", type=int, default=42, help="Semilla del entrenamiento")
    parser.add_argument("--synthetic-dir", type=Path, help="Carpeta opcional de recortes sintéticos")
    parser.add_argument("--synthetic-count", type=int, help="Cantidad que se agrega; por defecto, toda la carpeta")
    parser.add_argument("--no-augment", action="store_true", help="Desactiva aumentos en train")
    args = parser.parse_args()

    if min(args.epochs, args.batch_size) < 1 or not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("Épocas, tamaño de lote y tasa de aprendizaje deben ser positivos.")
    if args.synthetic_count is not None and (args.synthetic_count < 1 or not args.synthetic_dir):
        parser.error("--synthetic-count requiere --synthetic-dir y una cantidad positiva.")
    device = torch.device(args.device) if args.device else get_device()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    out_path = Path(args.out)
    if out_path.exists():
        parser.error(f"Ya existe {out_path}. Elige una ruta nueva con --out.")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    train_ds = PlateDataset(args.train_dir, augment=not args.no_augment, preserve_aspect=True)
    val_ds = PlateDataset(args.val_dir, preserve_aspect=True)
    if any("_SYN-" in path.stem for path, _ in val_ds.samples):
        parser.error("La validación debe contener solo placas reales.")
    datasets = [train_ds, val_ds]
    training = train_ds
    synthetic_count = 0
    if args.synthetic_dir:
        raw = (ROOT / "data/raw").resolve()
        synthetic_dir = args.synthetic_dir.resolve()
        if synthetic_dir == raw or raw in synthetic_dir.parents or not synthetic_dir.is_dir():
            parser.error("--synthetic-dir debe ser una carpeta existente fuera de data/raw.")
        synthetic_ds = PlateDataset(synthetic_dir, augment=not args.no_augment, preserve_aspect=True)
        synthetic_count = args.synthetic_count if args.synthetic_count is not None else len(synthetic_ds)
        if not 0 < synthetic_count <= len(synthetic_ds):
            parser.error(f"La carpeta contiene {len(synthetic_ds)} imágenes sintéticas utilizables.")
        synthetic_ds.samples = synthetic_ds.samples[:synthetic_count]
        real_paths = {path.resolve() for dataset in datasets for path, _ in dataset.samples}
        if any(path.resolve() in real_paths for path, _ in synthetic_ds.samples):
            parser.error("La carpeta sintética comparte archivos con entrenamiento o validación real.")
        datasets.append(synthetic_ds)
        training = ConcatDataset([train_ds, synthetic_ds])

    for dataset in datasets:
        if not dataset:
            parser.error(f"No hay placas etiquetadas en {dataset.folder}.")
        for path, label in dataset.samples:
            required_steps = len(label) + sum(a == b for a, b in zip(label, label[1:]))
            if required_steps > 32:
                parser.error(f"{path.name} requiere {required_steps} pasos CTC; el modelo da 32.")

    train_loader = DataLoader(
        training,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=ctc_collate_fn,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=ctc_collate_fn,
    )

    print(
        f"Dispositivo: {device} | Train: {len(train_ds)} reales + {synthetic_count} sintéticas | "
        f"Val: {len(val_ds)} reales | Actualizaciones/época: {len(train_loader)}"
    )
    print(f"Épocas: {args.epochs} | Batch: {args.batch_size} | LR inicial: {args.lr} | Aumentos: {not args.no_augment}")
    print("-" * 82)

    model = CRNN(num_classes=NUM_CLASSES).to(device)
    criterion = nn.CTCLoss(blank=0, zero_infinity=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_acc, best_cer = -1.0, float("inf")

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        lr_actual = optimizer.param_groups[0]["lr"]

        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_metrics, ejemplos = validate(model, val_loader, criterion, device)
        scheduler.step()

        duracion = time.time() - t0
        val_cer = val_metrics["cer"]
        val_acc = val_metrics["plate_acc"]

        marca = ""
        if (val_acc, -val_cer) > (best_acc, -best_cer):
            best_acc, best_cer = val_acc, val_cer
            torch.save({"state_dict": model.state_dict(), "preserve_aspect": True}, out_path)
            marca = " [MEJOR GUARDADO]"

        print(
            f"Época {epoch:3d}/{args.epochs} ({duracion:4.1f}s) | LR: {lr_actual:.6f} | "
            f"TrainLoss: {train_loss:6.3f} | ValLoss: {val_loss:6.3f} | "
            f"ValAcc: {val_acc*100:5.1f}% | ValCER: {val_cer*100:5.1f}%{marca}"
        )

        # Mostrar 4 placas de validación (nunca vistas al entrenar) cada 5 épocas o en la primera/última
        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
            muestra = [
                f"{real}->{pred or '(vacío)'}({conf:.2f})"
                for real, pred, conf in ejemplos
            ]
            print("   Val ejemplos:", " | ".join(muestra))

    print("-" * 82)
    print(f"Checkpoint elegido: ValAcc {best_acc*100:.2f}% | CER {best_cer*100:.2f}% | {out_path}")


if __name__ == "__main__":
    main()
