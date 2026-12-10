from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np
import torch

from scripts.benchmark_cache import METRICS, build_sequence, build_zipf_sequence, run_trial
from src.cache import RecognitionCache, image_cache_key
from src.infer import PlateRecognizer


class CacheTests(TestCase):
    def exercise(self, policy, accesses):
        cache = RecognitionCache(policy, 2)
        loaded = []

        def load(key):
            loaded.append(key)
            return {"plate": key}

        for key in accesses:
            self.assertEqual(cache.get_or_compute(key, lambda: load(key)), {"plate": key})
            self.assertLessEqual(cache.stats()["size"], 2)
        return cache, loaded

    def test_fifo_evicts_oldest_even_if_used_repeatedly(self):
        cache, loaded = self.exercise("fifo", b"abaacba")
        self.assertEqual(loaded, list(b"abca"))
        self.assertEqual(cache.stats(), dict(hits=3, misses=4, evictions=2, size=2))

    def test_lfu_evicts_least_frequent_even_if_newer(self):
        cache, loaded = self.exercise("lfu", [b"a", b"b", b"a", b"c", b"a"])
        self.assertEqual(loaded, [b"a", b"b", b"c"])
        self.assertEqual(cache.stats(include_frequencies=True)["frequencies"], {"61": 3, "63": 1})

    def test_lfu_breaks_ties_by_insertion_order(self):
        _, loaded = self.exercise("lfu", b"abbacba")
        self.assertEqual(loaded, list(b"abca"))

    def test_reset_clears_results_frequencies_and_counters(self):
        cache, _ = self.exercise("lfu", b"abaca")
        self.assertGreater(cache.estimated_bytes(), 0)
        cache.reset()
        self.assertEqual(
            cache.stats(include_frequencies=True),
            dict(hits=0, misses=0, evictions=0, size=0, frequencies={}),
        )
        self.assertEqual(cache.get_or_compute(b"a", lambda: {"plate": "nuevo"})["plate"], "nuevo")

    def test_invalid_capacity(self):
        for capacity in (0, -1, 1.5, True):
            with self.subTest(capacity=capacity), self.assertRaises(ValueError):
                RecognitionCache("fifo", capacity)

    def test_concurrent_requests_share_one_calculation(self):
        cache = RecognitionCache("lfu", 1)
        ready = Barrier(8)

        def request(_):
            ready.wait(timeout=10)
            result = cache.get_or_compute(b"a", lambda: {"plate": "ABC"})
            result["plate"] = "otro"

        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(request, range(8)))
        self.assertEqual(cache.get_or_compute(b"a", lambda: self.fail("acierto esperado")), {"plate": "ABC"})
        self.assertEqual(cache.stats(), dict(hits=8, misses=1, evictions=0, size=1))

    def test_image_keys_include_content_shape_dtype_and_parameters(self):
        image = np.arange(24, dtype=np.uint8).reshape(2, 4, 3)
        self.assertEqual(image_cache_key(image), image_cache_key(np.asfortranarray(image)))
        other_keys = {
            image_cache_key(image + 1),
            image_cache_key(image.reshape(4, 2, 3)),
            image_cache_key(image.view(np.int8)),
            image_cache_key(image, pattern="ABC"),
            image_cache_key(image, two_lines=True),
        }
        self.assertEqual(len(other_keys | {image_cache_key(image)}), 6)


class TestModel(torch.nn.Module):
    """Doble determinista para ejercitar preprocesamiento, CTC y postprocesamiento."""

    def __init__(self, num_classes):
        super().__init__()
        self.num_classes = num_classes
        self.calls = 0

    def forward(self, batch):
        self.calls += 1
        logits = torch.zeros((1, 1, self.num_classes))
        logits[0, 0, 1 if batch[0, 0, 0, 0] < 0 else 2] = 10
        return logits


class RecognizerCacheTests(TestCase):
    def recognizer(self, **options):
        # Se prueba el reconocedor real sin requerir los pesos ni el dataset.
        with (
            patch("src.infer.CRNN", TestModel),
            patch("src.infer.torch.load", return_value={}),
        ):
            return PlateRecognizer(Path(__file__), device=torch.device("cpu"), **options)

    def test_default_mode_does_not_hash_and_always_runs_model(self):
        recognizer = self.recognizer()
        image = np.zeros((16, 32, 3), dtype=np.uint8)
        with patch("src.infer.image_cache_key", side_effect=AssertionError("hash inesperado")):
            for _ in range(3):
                recognizer.predict_from_bgr(image)
        self.assertIsNone(recognizer.cache)
        self.assertEqual(recognizer.model.calls, 3)

    def test_policies_return_equivalent_results_for_distinct_images_and_parameters(self):
        dark = np.zeros((16, 32, 3), dtype=np.uint8)
        light = np.full_like(dark, 255)
        requests = [(dark, None, None), (light, None, None), (dark, "Z", None),
                    (dark, None, True), (light.copy(), None, None)]

        def recognize(recognizer):
            results = [recognizer.predict_from_bgr(*request) for request in requests]
            for result in results:
                result.pop("latency_ms")
            return results

        baseline = recognize(self.recognizer())
        self.assertNotEqual(baseline[0]["plate"], baseline[1]["plate"])
        self.assertNotEqual(baseline[0]["valid_format"], baseline[2]["valid_format"])
        self.assertNotEqual(baseline[0]["two_lines"], baseline[3]["two_lines"])
        for policy in ("fifo", "lfu"):
            with self.subTest(policy=policy):
                recognizer = self.recognizer(cache_policy=policy, cache_capacity=8)
                self.assertEqual(recognize(recognizer), baseline)
                self.assertEqual(recognizer.model.calls, 4)
                recognizer.cache.reset()
                self.assertEqual(recognize(recognizer), baseline)
                self.assertEqual(recognizer.model.calls, 8)


    def test_adapters_share_cache_without_sharing_source_metadata(self):
        import cv2

        recognizer = self.recognizer(cache_policy="fifo")
        image = np.zeros((16, 32, 3), dtype=np.uint8)
        ok, encoded = cv2.imencode(".png", image)
        self.assertTrue(ok)
        raw = encoded.tobytes()
        kax = Mock()
        kax.getRes.return_value = raw
        kax.download_from_cloud.return_value = raw
        with (
            patch("src.infer.cv2.imread", return_value=image),
            patch("src.infer.requests.get", return_value=Mock(content=raw)),
        ):
            results = [
                recognizer.predict_from_disk("plate.png"),
                recognizer.predict_from_bytes(raw),
                recognizer.predict_from_kax_shm(kax, "segment"),
                recognizer.predict_from_url("https://example.com/plate.png"),
                recognizer.predict_from_kax_cloud(kax, "hash"),
            ]
        self.assertEqual([r["source"] for r in results], [
            "disk:plate.png", "memory_bytes", "kax_shm:segment",
            "cloud_http:https://example.com/plate.png", "kax_cloud:hash",
        ])
        self.assertEqual(recognizer.model.calls, 1)
        self.assertEqual(recognizer.cache.stats()["hits"], 4)


class WorkloadTests(TestCase):
    def test_zipf_sequence_is_reproducible_and_favors_high_rank_images(self):
        sequence = build_zipf_sequence(100, 1000, 42)
        self.assertEqual(sequence, build_zipf_sequence(100, 1000, 42))
        self.assertEqual(len(sequence), 1000)
        self.assertTrue(all(0 <= index < 100 for index in sequence))
        counts = Counter(sequence)
        self.assertEqual(counts.most_common(1)[0][0], 0)
        self.assertGreater(sum(counts[index] for index in range(10)), 500)

    def test_cache_io_timing_uses_its_own_operation_counts_and_resets(self):
        cache = RecognitionCache("fifo", 1)
        cache.measure_timings = True
        with patch("src.cache.perf_counter_ns", side_effect=[0, 100, 1000, 1500, 2000, 2300]):
            cache.get_or_compute(b"a", lambda: {"plate": "ABC"})
            cache.get_or_compute(b"a", lambda: self.fail("acierto esperado"))
        self.assertEqual(cache.mean_io_ms(), (0.0005, 0.0002))
        cache.reset()
        self.assertEqual(cache.mean_io_ms(), (None, None))

    def test_trial_reports_only_requested_metrics_and_starts_empty(self):
        spec = {
            "paths": ["a.png", "b.png"], "sequence": [0, 0, 1, 0],
            "capacity": 1, "weights": str(Path(__file__)), "threads": 1,
            "device": "cpu", "regex": "any", "warmup": 3, "policy": "fifo",
        }
        dark = np.zeros((16, 32, 3), dtype=np.uint8)
        light = np.full_like(dark, 255)
        with (
            patch("src.infer.CRNN", TestModel),
            patch("src.infer.torch.load", return_value={}),
            patch("cv2.imread", side_effect=[dark, light, dark, light]),
        ):
            cached_trial = run_trial(spec)
            baseline_trial = run_trial({**spec, "policy": "none"})
        self.assertEqual(cached_trial["predictions"], baseline_trial["predictions"])
        self.assertEqual(cached_trial["occupancy"], [0, 1, 1, 1, 1])
        self.assertEqual(baseline_trial["occupancy"], [0, 0, 0, 0, 0])
        cached = cached_trial["metrics"]
        baseline = baseline_trial["metrics"]
        self.assertEqual(set(cached), set(METRICS))
        self.assertEqual(set(baseline), set(METRICS))
        self.assertEqual((cached["hits"], cached["misses"], cached["hit_rate"]), (1, 3, 0.25))
        for metric in ("read_ms", "write_ms", "hit_ms", "miss_ms"):
            self.assertGreater(cached[metric], 0)
        self.assertEqual((baseline["hits"], baseline["misses"], baseline["hit_rate"]), (0, 4, 0))
        for metric in ("read_ms", "write_ms", "hit_ms"):
            self.assertIsNone(baseline[metric])
        self.assertGreater(baseline["miss_ms"], 0)


    def test_access_scenarios(self):
        unique = build_sequence("sin_repeticion", 100, 125, 42)
        self.assertEqual(len(unique), len(set(unique)))
        self.assertEqual(len(unique), 100)
        uniform = build_sequence("uniforme", 100, 125, 42)
        self.assertEqual(len(uniform), 125)
        self.assertLess(len(set(uniform)), 100)
        frequent = build_sequence("frecuente", 100, 1000, 42)
        self.assertEqual(sum(count for _, count in Counter(frequent).most_common(20)), 800)
        cycle = build_sequence("ciclico", 10, 30, 42)
        self.assertEqual(len(set(cycle[:10])), 10)
        self.assertEqual(cycle, cycle[:10] * 3)
