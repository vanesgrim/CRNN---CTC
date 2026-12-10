from __future__ import annotations

import argparse
import csv
import json
import random
import statistics
import subprocess
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

CAPACITIES = (16, 32)
METRICS = {
    "hits": "Hits",
    "misses": "Miss",
    "hit_rate": "Hit Rate (proporción)",
    "write_ms": "Tiempo medio de escritura (ms)",
    "read_ms": "Tiempo medio de lectura (ms)",
    "hit_ms": "Tiempo medio en hit (ms)",
    "miss_ms": "Tiempo medio en miss (ms)",
}


def positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("Se requiere un entero positivo.")
    return number


def load_sample(folder: Path, limit: int, seed: int) -> list[str]:
    import cv2

    from src.cache import image_cache_key
    from src.dataset import VALID_EXTS

    paths = sorted(path for path in folder.iterdir() if path.suffix.lower() in VALID_EXTS)
    random.Random(seed).shuffle(paths)
    selected = []
    seen = set()
    for path in paths:
        image = cv2.imread(str(path))
        if image is None:
            continue
        key = image_cache_key(image)
        if key not in seen:
            seen.add(key)
            selected.append(str(path))
        if len(selected) == limit:
            break
    return selected


def build_zipf_sequence(num_images: int, num_requests: int, seed: int) -> list[int]:
    """Zipf truncada a la muestra, con exponente 1 y muestreo con reemplazo."""
    weights = [1 / rank for rank in range(1, num_images + 1)]
    return random.Random(seed).choices(range(num_images), weights=weights, k=num_requests)


def run_trial(spec: dict) -> dict:
    import cv2
    import torch

    from src.evaluate import sync_device
    from src.infer import PlateRecognizer, resolve_regex

    torch.set_num_threads(spec["threads"])
    cv2.setNumThreads(1)
    images = [cv2.imread(path) for path in spec["paths"]]
    if any(image is None for image in images):
        raise RuntimeError("No se pudieron precargar todas las imágenes seleccionadas.")
    recognizer = PlateRecognizer(
        weights_path=spec["weights"], device=torch.device(spec["device"]),
        cache_policy=spec["policy"], cache_capacity=spec["capacity"],
    )
    pattern = resolve_regex(spec["regex"])
    # Calentamiento real incluso si se solicita varias veces la misma imagen.
    cache = recognizer.cache
    recognizer.cache = None
    for index in range(spec["warmup"]):
        recognizer.predict_from_bgr(images[index % len(images)], pattern=pattern)
    sync_device(recognizer.device)
    recognizer.cache = cache
    if cache is not None:
        cache.reset()
        cache.measure_timings = True

    inferences = 0

    def count_forward(_module, _args, _output):
        nonlocal inferences
        inferences += 1

    hook = recognizer.model.register_forward_hook(count_forward)
    hit_latencies = []
    miss_latencies = []
    try:
        for index in spec["sequence"]:
            previous_inferences = inferences
            t0 = time.perf_counter_ns()
            recognizer.predict_from_bgr(images[index], pattern=pattern)
            elapsed_ms = (time.perf_counter_ns() - t0) / 1e6
            (hit_latencies if inferences == previous_inferences else miss_latencies).append(elapsed_ms)
    finally:
        hook.remove()

    hits = len(hit_latencies)
    misses = len(miss_latencies)
    write_ms, read_ms = None, None
    if cache is not None:
        stats = cache.stats()
        if stats["hits"] != hits or stats["misses"] != misses:
            raise RuntimeError("Los contadores de caché e inferencia no coinciden.")
        write_ms, read_ms = cache.mean_io_ms()
    return {
        "hits": hits,
        "misses": misses,
        "hit_rate": hits / (hits + misses),
        "write_ms": write_ms,
        "read_ms": read_ms,
        "hit_ms": statistics.mean(hit_latencies) if hits else None,
        "miss_ms": statistics.mean(miss_latencies) if misses else None,
    }


def isolated_trial(spec: dict) -> dict:
    completed = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), "--worker"],
        input=json.dumps(spec), text=True, stdout=subprocess.PIPE, check=True,
    )
    return json.loads(completed.stdout)


def summarize(rows: list[dict]) -> list[dict]:
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["policy"], row["capacity"]].append(row)

    summary = []
    for (policy, capacity), trials in grouped.items():
        record = dict(policy=policy, capacity=capacity, repeats=len(trials))
        for metric in METRICS:
            values = [trial[metric] for trial in trials if trial[metric] is not None]
            record[metric] = statistics.mean(values) if values else None
        summary.append(record)
    return summary


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_results(out_dir: Path, rows: list[dict]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = [
        "Sin caché" if row["policy"] == "none" else f'{row["policy"].upper()} {row["capacity"]}'
        for row in rows
    ]
    colors = {"none": "#475569", "fifo": "#176b87", "lfu": "#b45309"}
    for metric, label in METRICS.items():
        fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
        for index, row in enumerate(rows):
            value = row[metric]
            if value is not None:
                ax.bar(index, value, color=colors[row["policy"]])
            else:
                ax.text(index, 0.02, "N/D", ha="center", transform=ax.get_xaxis_transform())
        ax.set_xticks(range(len(labels)), labels)
        ax.set_ylabel(label)
        ax.set_title("Distribución Zipf")
        if metric == "hit_rate":
            ax.set_ylim(0, 1)
        ax.grid(axis="y", alpha=0.25)
        ax.set_axisbelow(True)
        fig.savefig(out_dir / f"{metric}.png", dpi=150)
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark CRNN-CTC sin caché, FIFO y LFU")
    parser.add_argument("--val-dir", type=Path, default=Path("data/raw/imgs/val"))
    parser.add_argument("--weights", type=Path, default=Path("checkpoints/crnn_best.pt"))
    parser.add_argument("--images", type=positive_int, default=100)
    parser.add_argument("--requests", type=positive_int, default=1000)
    parser.add_argument("--capacities", type=int, choices=CAPACITIES, nargs="+", default=CAPACITIES)
    parser.add_argument("--repeats", type=positive_int, default=5)
    parser.add_argument("--warmup", type=positive_int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=positive_int, default=1)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--regex", default="es_uc3m")
    parser.add_argument("--out-dir", type=Path, default=Path("results/cache"))
    args = parser.parse_args()
    if not args.weights.is_file():
        parser.error(f"No se encontró el checkpoint: {args.weights}")
    if not args.val_dir.is_dir():
        parser.error(f"No se encontró la carpeta de imágenes: {args.val_dir}")
    try:
        import matplotlib  # Requerido para generar las gráficas del benchmark.
    except ImportError:
        parser.error("Instala matplotlib para generar las gráficas: python -m pip install matplotlib")

    paths = load_sample(args.val_dir, args.images, args.seed)
    if len(paths) < args.images:
        parser.error(f"Solo hay {len(paths)} imágenes distintas y se solicitaron {args.images} con --images.")
    sequence = build_zipf_sequence(args.images, args.requests, args.seed)
    capacities = sorted(set(args.capacities))
    configs = [("none", 0)] + [(policy, size) for size in capacities for policy in ("fifo", "lfu")]
    rng = random.Random(args.seed)
    out_dir = args.out_dir / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out_dir.mkdir(parents=True, exist_ok=False)
    metadata = dict(
        vars(args), paths=paths, sequence=sequence, capacities=capacities,
        distribution="zipf", zipf_exponent=1,
    )
    (out_dir / "config.json").write_text(json.dumps(metadata, default=str, indent=2), encoding="utf-8")

    rows = []
    for repeat in range(1, args.repeats + 1):
        trials = {}
        for policy, capacity in rng.sample(configs, len(configs)):
            print(f"Zipf: repetición {repeat}/{args.repeats}, {policy}, capacidad {capacity}", flush=True)
            trials[policy, capacity] = isolated_trial({
                "paths": paths, "sequence": sequence, "policy": policy,
                "capacity": capacity, "weights": str(args.weights),
                "threads": args.threads, "device": args.device, "regex": args.regex,
                "warmup": args.warmup,
            })
        for policy, capacity in configs:
            rows.append({
                "policy": policy, "capacity": capacity, "repeat": repeat,
                **trials[policy, capacity],
            })
        write_csv(out_dir / "mediciones.csv", rows)

    summary = summarize(rows)
    write_csv(out_dir / "resumen.csv", summary)
    plot_results(out_dir, summary)
    print(f"Resultados guardados en {out_dir}")


if __name__ == "__main__":
    if sys.argv[1:] == ["--worker"]:
        print(json.dumps(run_trial(json.load(sys.stdin))))
    else:
        main()
