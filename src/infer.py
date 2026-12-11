from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2
import numpy as np
import torch

from src.cache import CACHE_POLICIES, RecognitionCache, image_cache_key
from src.dataset import NUM_CLASSES, is_two_line_plate, preprocess_plate
from src.model import CRNN
from src.utils import get_device, greedy_decode, postprocess_plate

# Patrones regex predefinidos para el Paso 8 (postprocesamiento)
REGEX_PRESETS: dict[str, str | None] = {
    "es_full": r"^[0-9]{4}[A-Z]{3}$",          # Matrícula española completa (ej. 1234BCD)
    "es_uc3m": r"^[0-9]{1,4}[A-Z]{1,3}$",      # Formato UC3M-LP (con caracteres difuminados omitidos)
    "mx": r"^[A-Z]{3}[0-9]{3,4}[A-Z]?$",       # Formato común en México (ej. ABC1234 / ABC123A)
    "any": None,                               # Solo limpia caracteres no alfanuméricos
}


def resolve_regex(regex_arg: str | None) -> str | None:
    """Permite usar un preset ('es_full', 'es_uc3m', 'mx', 'any') o una regex personalizada."""
    if regex_arg is None:
        return None
    return REGEX_PRESETS.get(regex_arg, regex_arg)


def decode_bytes_to_bgr(raw_bytes: bytes | bytearray | memoryview) -> np.ndarray:
    """Decodifica bytes de imagen (JPG/PNG) directo en RAM a matriz BGR sin escribir a disco."""
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    img_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise ValueError("No se pudieron decodificar los bytes como una imagen válida.")
    return img_bgr


class PlateRecognizer:
    """Motor de inferencia unificado sobre la CRNN entrenada."""

    def __init__(
        self,
        weights_path: str | Path = "checkpoints/crnn_synthetic_2000.pt",
        device: torch.device | None = None,
        *,
        cache_policy: str = "none",
        cache_capacity: int = 32,
    ):
        if cache_policy not in CACHE_POLICIES:
            raise ValueError(f"Política de caché inválida: {cache_policy}")
        self.cache = (
            None if cache_policy == "none" else RecognitionCache(cache_policy, cache_capacity)
        )
        self.device = device or get_device()
        self.weights_path = Path(weights_path)
        if not self.weights_path.exists():
            raise FileNotFoundError(f"No se encontró el checkpoint: {self.weights_path}")

        self.model = CRNN(num_classes=NUM_CLASSES).to(self.device)
        checkpoint = torch.load(self.weights_path, map_location=self.device, weights_only=True)
        self._preserve_aspect = checkpoint.get("preserve_aspect", False)
        self.model.load_state_dict(checkpoint.get("state_dict", checkpoint))
        self.model.eval()

    def predict_from_bgr(
        self,
        img_bgr: np.ndarray,
        pattern: str | None = None,
        two_lines: bool | None = None,
    ) -> dict[str, Any]:
        """Reconoce una placa BGR y mide la latencia de la solicitud completa."""
        t0 = time.perf_counter()
        # La referencia ejecuta la red directamente y evita calcular el hash.
        if self.cache is None:
            result = self._predict(img_bgr, pattern, two_lines)
        else:
            key = image_cache_key(img_bgr, pattern, two_lines, self._preserve_aspect)
            result = self.cache.get_or_compute(key, lambda: self._predict(img_bgr, pattern, two_lines))
        result["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        return result

    @torch.no_grad()
    def _predict(
        self, img_bgr: np.ndarray, pattern: str | None, two_lines: bool | None
    ) -> dict[str, Any]:
        is_two_lines = is_two_line_plate(img_bgr) if two_lines is None else two_lines

        tensor = preprocess_plate(
            img_bgr, two_lines=is_two_lines, preserve_aspect=self._preserve_aspect
        )
        batch = tensor.unsqueeze(0).to(self.device)                 # (1, 1, 32, 128)

        logits = self.model(batch)                                  # (1, 32, 37)
        raw_text, confidence = greedy_decode(logits.cpu())[0]
        cleaned_text, is_valid = postprocess_plate(raw_text, pattern=pattern)

        return {
            "plate": cleaned_text,
            "raw": raw_text,
            "confidence": round(confidence, 4),
            "valid_format": is_valid,
            "two_lines": is_two_lines,
        }

    # Decodifica una imagen ya cargada en RAM.
    def predict_from_bytes(
        self,
        raw_bytes: bytes | bytearray | memoryview,
        pattern: str | None = None,
    ) -> dict[str, Any]:
        img_bgr = decode_bytes_to_bgr(raw_bytes)
        result = self.predict_from_bgr(img_bgr, pattern=pattern)
        result["source"] = "memory_bytes"
        return result

    # Lee un recorte desde el disco.
    def predict_from_disk(
        self,
        image_path: str | Path,
        pattern: str | None = None,
    ) -> dict[str, Any]:
        path = Path(image_path)
        img_bgr = cv2.imread(str(path))
        if img_bgr is None:
            raise FileNotFoundError(f"No se pudo abrir la imagen en disco: {path}")
        result = self.predict_from_bgr(img_bgr, pattern=pattern)
        result["source"] = f"disk:{path.name}"
        return result


def main():
    parser = argparse.ArgumentParser(description="Reconoce una matrícula desde un archivo local")
    parser.add_argument("--input", required=True, help="Ruta local de la imagen")
    parser.add_argument("--weights", default="checkpoints/crnn_synthetic_2000.pt")
    parser.add_argument("--regex", default="es_uc3m", help="Formato predefinido o expresión regular")
    parser.add_argument("--cache-policy", choices=CACHE_POLICIES, default="none")
    parser.add_argument("--cache-capacity", type=int, default=32)
    args = parser.parse_args()

    recognizer = PlateRecognizer(
        weights_path=args.weights, cache_policy=args.cache_policy, cache_capacity=args.cache_capacity
    )
    print(recognizer.predict_from_disk(args.input, pattern=resolve_regex(args.regex)))


if __name__ == "__main__":
    main()
