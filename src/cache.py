from __future__ import annotations

import hashlib
import sys
from threading import Lock
from time import perf_counter_ns
from typing import Any, Callable

import numpy as np


CACHE_POLICIES = ("none", "fifo", "lfu")


def image_cache_key(
    image: np.ndarray, pattern: str | None = None, two_lines: bool | None = None,
    preserve_aspect: bool = False,
) -> bytes:
    # La cabecera separa imágenes con los mismos bytes y distinta interpretación.
    contiguous = np.ascontiguousarray(image)
    header = repr((image.shape, image.dtype, pattern, two_lines, preserve_aspect)).encode("utf-8")
    digest = hashlib.sha256(len(header).to_bytes(8, "big"))
    digest.update(header)
    digest.update(memoryview(contiguous).cast("B") if contiguous.size else b"")
    return digest.digest()


class RecognitionCache:
    """Caché por reconocedor. El dict conserva el orden de inserción."""

    def __init__(self, policy: str, capacity: int):
        if policy not in ("fifo", "lfu"):
            raise ValueError(f"Política de caché inválida: {policy}")
        if isinstance(capacity, bool) or not isinstance(capacity, int) or capacity < 1:
            raise ValueError("La capacidad de caché debe ser un entero positivo.")
        self.policy = policy
        self.capacity = capacity
        self._lock = Lock()
        self.measure_timings = False
        self._entries: dict[bytes, tuple[dict[str, Any], int]] = {}
        self.reset()

    def reset(self) -> None:
        with self._lock:
            self._entries = {}
            self._hits = self._misses = self._evictions = 0
            self._read_ns = self._write_ns = 0
            self._reads = self._writes = 0

    def get_or_compute(self, key: bytes, compute: Callable[[], dict[str, Any]]) -> dict[str, Any]:
        # La consulta y el cálculo son atómicos para evitar inferencias duplicadas.
        with self._lock:
            measure = self.measure_timings
            if measure:
                start = perf_counter_ns()
            entry = self._entries.get(key)
            if measure:
                elapsed = perf_counter_ns() - start
                self._read_ns += elapsed
                self._reads += 1

            if entry is not None:
                result, frequency = entry
                self._hits += 1
                if self.policy == "lfu":
                    self._entries[key] = (result, frequency + 1)
                return result.copy()

            self._misses += 1
            result = compute()
            if measure:
                start = perf_counter_ns()
            if len(self._entries) == self.capacity:
                if self.policy == "lfu":
                    victim = min(self._entries, key=lambda item: self._entries[item][1]) # ineficiente pero simple
                else:
                    victim = next(iter(self._entries))
                del self._entries[victim]
                self._evictions += 1
            self._entries[key] = (result, 1)
            if measure:
                elapsed = perf_counter_ns() - start
                self._write_ns += elapsed
                self._writes += 1
            return result.copy()

    def stats(self, *, include_frequencies: bool = False) -> dict[str, Any]:
        with self._lock:
            stats = {
                "hits": self._hits,
                "misses": self._misses,
                "evictions": self._evictions, # replacements
                "size": len(self._entries),
            }
            if include_frequencies and self.policy == "lfu":
                stats["frequencies"] = {
                    key.hex(): frequency for key, (_, frequency) in self._entries.items()
                }
            return stats

    def mean_io_ms(self) -> tuple[float | None, float | None]:
        """Promedios de inserción y consulta, en ese orden."""
        with self._lock:
            write_ms = self._write_ns / self._writes / 1e6 if self._writes else None
            read_ms = self._read_ns / self._reads / 1e6 if self._reads else None
            return write_ms, read_ms

    def estimated_bytes(self) -> int:
        """Tamaño de la tabla y objetos retenidos, contando cada identidad una vez."""
        seen = set()

        def size(obj: Any) -> int:
            if id(obj) in seen:
                return 0
            seen.add(id(obj))
            total = sys.getsizeof(obj)
            if isinstance(obj, dict):
                total += sum(size(key) + size(value) for key, value in obj.items())
            elif isinstance(obj, tuple):
                total += sum(size(value) for value in obj)
            return total

        with self._lock:
            return (
                sys.getsizeof(self) + sys.getsizeof(self._lock)
                + sys.getsizeof(vars(self)) + size(self._entries)
                + size(self._hits) + size(self._misses) + size(self._evictions)
            )
