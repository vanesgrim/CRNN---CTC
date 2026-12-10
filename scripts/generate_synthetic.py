"""Genera recortes sintéticos a partir de formatos observados en entrenamiento."""
from __future__ import annotations

import argparse
import csv
import random
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2
import numpy as np

from src.dataset import ALPHABET, PlateDataset, is_two_line_plate, parse_label_from_filename

DIGITS = "0123456789"
SIMILAR = "BRCGO0WV"
FONT = cv2.FONT_HERSHEY_SIMPLEX


def training_formats(train_dir: Path) -> tuple[Counter, Counter, Counter, str]:
    frequencies = Counter()
    formats = Counter()
    compact = Counter()
    letters = set()
    annotations = train_dir.parent.parent / "labels" / train_dir.name
    for path, label in PlateDataset(train_dir).samples:
        frequencies.update(label)
        _, separator, text = path.stem.upper().partition("-")
        if not separator or not re.fullmatch(r"[A-Z0-9_]+", text):
            continue
        modern = bool(re.fullmatch(r"[0-9_]{4}[A-Z_]{3}", text))
        # Los prefijos y letras visibles del formato provincial se conservan en bloque.
        template = "".join(
            "9" if ch in DIGITS else "@" if modern and ch.isalpha() else ch for ch in text
        )
        formats[template] += 1
        if modern:
            letters.update(ch for ch in text[4:] if ch.isalpha())
            image = cv2.imread(str(path))
            annotation = annotations / (path.stem + ".txt")
            if image is not None and is_two_line_plate(image) and annotation.is_file():
                boxes = np.loadtxt(annotation, ndmin=2)
                if len(boxes) < 4 or boxes.shape[1] < 5:
                    continue
                top = boxes[boxes[:, 2] < 0.5]
                bottom = boxes[boxes[:, 2] >= 0.5]
                if len(top) >= 2 and len(bottom) >= 2:
                    overlap = min(top[:, 1].max(), bottom[:, 1].max()) - max(
                        top[:, 1].min(), bottom[:, 1].min()
                    )
                    if overlap > 0.06 and bottom[:, 2].mean() - top[:, 2].mean() > 0.25:
                        compact[template] += 1
    return frequencies, formats, compact, "".join(sorted(letters))


def draw_plate(
    text: str, two_lines: bool, rng: random.Random, noise: np.random.Generator,
) -> tuple[np.ndarray, str]:
    w = rng.randint(272, 320)
    h = round(w / rng.uniform(1.08, 1.44) if two_lines else w / rng.uniform(2.9, 4.5))
    margin = max(4, round(h * 0.08))
    plate = rng.randint(188, 231)
    image = np.full((h, w, 3), rng.randint(26, 89), dtype=np.uint8)
    cv2.rectangle(image, (4, margin), (w - 5, h - margin - 1), (plate,) * 3, -1)
    stripe = round(w * (0.14 if two_lines else 0.088))
    cv2.rectangle(image, (5, margin + 1), (stripe, h - margin - 2), (127, 65, 24), -1)
    cv2.putText(image, "E", (8, h // 2 + 6), FONT, 0.46, (221, 225, 222), 1, cv2.LINE_AA)

    rows = (text[:4], text[4:]) if two_lines else (text,)
    row_h = (h - 2 * margin) / len(rows)
    for row, chars in enumerate(rows):
        slot = min((w - stripe - 12) / len(chars), row_h * 0.68)
        x = stripe + (w - stripe - slot * len(chars)) / 2
        y0 = margin + round(row * row_h)
        glyph_h = round(row_h * 0.69)
        for pos, ch in enumerate(chars):
            gx = round(x + pos * slot + rng.uniform(-1.2, 1.2))
            gy = y0 + round(row_h * 0.14) + rng.randint(-1, 1)
            if ch == "_":
                shade = plate - rng.randint(19, 49)
                cv2.rectangle(image, (gx + 2, gy), (gx + round(slot) - 3, gy + glyph_h), (shade,) * 3, -1)
                continue
            tile = np.full((70, 72, 3), plate, dtype=np.uint8)
            (tw, _), _ = cv2.getTextSize(ch, FONT, 2.1, 4)
            ink = rng.randint(20, 43)
            cv2.putText(tile, ch, ((72 - tw) // 2, 58), FONT, 2.1, (ink,) * 3, 4, cv2.LINE_AA)
            width = max(1, round(slot))
            image[gy:gy + glyph_h, gx:gx + width] = cv2.resize(tile[10:61], (width, glyph_h))

    if rng.random() < 0.32:
        if rng.random() < 0.5:
            matrix = cv2.getRotationMatrix2D((w / 2, h / 2), rng.uniform(-5, 5), 0.94)
            image = cv2.warpAffine(image, matrix, (w, h), borderMode=cv2.BORDER_REPLICATE)
        else:
            src = np.float32([[0, 0], [w-1, 0], [w-1, h-1], [0, h-1]])
            offsets = np.float32([[rng.uniform(1, 6), rng.uniform(1, h * 0.05)] for _ in src])
            dst = src + offsets * np.float32([[1, 1], [-1, 1], [-1, -1], [1, -1]])
            image = cv2.warpPerspective(image, cv2.getPerspectiveTransform(src, dst), (w, h),
                                        borderMode=cv2.BORDER_REPLICATE)

    effect = rng.choice(("normal", "luz", "luz", "desenfoque", "ruido", "reflejo", "resolucion"))
    if effect == "luz":
        image = np.clip(image * rng.uniform(0.62, 1.10) + rng.uniform(-15, 12), 0, 255).astype(np.uint8)
    elif effect == "desenfoque":
        image = cv2.GaussianBlur(image, (5, 5), rng.uniform(0.8, 1.45))
    elif effect == "ruido":
        image = np.clip(image + noise.normal(0, 6, (h, w, 1)), 0, 255).astype(np.uint8)
    elif effect == "reflejo":
        center = rng.uniform(0.2, 0.8) * w
        gradient = np.exp(-((np.arange(w) - center) / (0.18 * w)) ** 2)
        image = np.clip(image + rng.choice((-43, 42)) * gradient[None, :, None], 0, 255).astype(np.uint8)
    elif effect == "resolucion":
        image = cv2.resize(image, None, fx=0.69, fy=0.69, interpolation=cv2.INTER_AREA)
    return image, effect


def generate(
    train_dir: Path, out_dir: Path, count: int, seed: int, preview: Path | None = None,
) -> None:
    train_dir, out_dir = train_dir.resolve(), out_dir.resolve()
    raw = (ROOT / "data/raw").resolve()
    if train_dir == (raw / "imgs/val").resolve():
        raise ValueError("Usa solo las imágenes reales de entrenamiento.")
    if out_dir in (raw, train_dir) or raw in out_dir.parents or train_dir in out_dir.parents:
        raise ValueError("El destino sintético debe quedar fuera de data/raw.")
    if preview is not None:
        preview = preview.resolve()
        if (preview.exists() or raw in preview.parents or train_dir in preview.parents
                or out_dir in preview.parents or preview.suffix.lower() != ".png"):
            raise ValueError("Usa un PNG nuevo, fuera de data/raw y de la carpeta de recortes generados.")
    if count < 1:
        raise ValueError("La cantidad debe ser positiva.")

    before, formats, compact, letters = training_formats(train_dir)
    if not formats:
        raise ValueError("No hay formatos de etiquetas compatibles en entrenamiento.")
    rng, noise = random.Random(seed), np.random.default_rng(seed)
    masks = list(formats)
    rare_chars = [ch for ch in ALPHABET if ch.isalpha() and 0 < before[ch] < 25]
    anchors = {ch: [mask for mask in masks if ch in mask] for ch in rare_chars}
    anchors = {ch: pool for ch, pool in anchors.items() if pool}
    digit_weights = [1.35 if ch in SIMILAR else 1 for ch in DIGITS]
    letter_weights = [1.35 if ch in SIMILAR else 1 for ch in letters]

    out_dir.mkdir(parents=True)
    synthetic = Counter()
    examples = {}
    for index in range(count):
        intent = rng.random()
        two_lines = bool(compact and intent < 0.03)
        if two_lines:
            mask = rng.choices(list(compact), weights=list(compact.values()))[0]
        elif anchors and 0.03 <= intent < 0.09:
            rare = rng.choices(list(anchors), weights=[1 / (4 + before[ch])**0.5 for ch in anchors])[0]
            mask = rng.choice(anchors[rare])
        else:
            mask = rng.choices(masks, weights=list(formats.values()))[0]

        chars = [
            rng.choices(DIGITS, weights=digit_weights)[0] if ch == "9"
            else rng.choices(letters, weights=letter_weights)[0] if ch == "@"
            else ch for ch in mask
        ]
        if 0.09 <= intent < 0.19:
            pairs = [i for i in range(len(mask) - 1) if mask[i:i+2] in {"99", "@@"}]
            if pairs:
                pos = rng.choice(pairs)
                pool = "18" if mask[pos] == "9" else "".join(ch for ch in "DB" if ch in letters)
                if pool:
                    chars[pos:pos+2] = rng.choice(pool) * 2
        text = "".join(chars)
        path = out_dir / f"{index:06d}_SYN-{text}.png"
        label = parse_label_from_filename(path.name)
        image, effect = draw_plate(text, two_lines, rng, noise)
        if not cv2.imwrite(str(path), image):
            raise OSError(f"No se pudo escribir {path}.")
        synthetic.update(label)
        if preview is not None:
            for category, match in (
                ("Normal", effect == "normal" and not two_lines),
                ("Poco frecuente", any(ch in rare_chars for ch in label)),
                ("Repetida", any(a == b for a, b in zip(text, text[1:]) if a != "_")),
                ("Dos renglones", two_lines),
                ("Iluminacion", effect in {"luz", "reflejo"}),
                ("Desenfoque", effect == "desenfoque"),
            ):
                if match:
                    examples.setdefault(category, (image, label))

    with (out_dir / "distribucion.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(("caracter", "real", "sintetico", "combinado"))
        writer.writerows((ch, before[ch], synthetic[ch], before[ch] + synthetic[ch]) for ch in ALPHABET)
    if preview is not None:
        canvas = np.full((400, 960, 3), 243, dtype=np.uint8)
        for i, (name, (image, label)) in enumerate(examples.items()):
            x, y = (i % 3) * 320, (i // 3) * 200
            h, w = image.shape[:2]
            scale = min(286 / w, 144 / h)
            tile = cv2.resize(image, (round(w * scale), round(h * scale)))
            h, w = tile.shape[:2]
            dx, dy = x + (320 - w) // 2, y + (160 - h) // 2
            canvas[dy:dy+h, dx:dx+w] = tile
            cv2.putText(canvas, f"{name} | {label}", (x + 17, y + 184), FONT, 0.52, (32, 32, 32), 1, cv2.LINE_AA)
        preview.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(preview), canvas):
            raise OSError(f"No se pudo escribir {preview}.")
    print(f"{count} placas en {out_dir}. Resumen: {out_dir / 'distribucion.csv'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-dir", type=Path, default=ROOT / "data/raw/imgs/train")
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--preview", type=Path, help="Ruta para guardar la cuadrícula PNG")
    args = parser.parse_args()
    try:
        generate(args.train_dir, args.out_dir or ROOT / f"data/synthetic/{args.count}", args.count,
                 args.seed, args.preview)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
