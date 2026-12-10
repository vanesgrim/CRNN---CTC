import random
import tempfile
from pathlib import Path
from unittest import TestCase

import cv2
import numpy as np
import torch

from scripts.generate_synthetic import draw_plate, generate
from src.dataset import CHAR_TO_IDX, NUM_CLASSES, PlateDataset, is_two_line_plate, preprocess_plate
from src.infer import resolve_regex
from src.model import CRNN
from src.train import compute_ctc_loss
from src.utils import ctc_collapse, evaluate_predictions, greedy_decode, postprocess_plate


class ModelTests(TestCase):
    def test_crnn_produces_32_steps_and_37_classes(self):
        model = CRNN().eval()
        with torch.no_grad():
            self.assertEqual(model(torch.zeros(1, 1, 32, 128)).shape, (1, 32, 37))

    def test_aspect_ratio_and_two_line_order(self):
        wide = np.full((20, 160, 3), 255, dtype=np.uint8)
        self.assertTrue(torch.all(preprocess_plate(wide) == 1))
        tensor = preprocess_plate(wide, preserve_aspect=True)
        self.assertTrue(torch.all(tensor[:, 8:24, :] == 1))
        self.assertTrue(torch.all(tensor[:, :8, :] == -1))
        double = np.zeros((20, 20, 3), dtype=np.uint8)
        double[:10] = 255
        self.assertTrue(is_two_line_plate(double))
        tensor = preprocess_plate(double, two_lines=True, preserve_aspect=True)
        self.assertTrue(torch.all(tensor[:, :, :64] == 1))
        self.assertTrue(torch.all(tensor[:, :, 64:] == -1))

    def test_ctc_alignment_with_repeated_character(self):
        d = CHAR_TO_IDX["D"]
        self.assertEqual(ctc_collapse([d, d]), "D")
        self.assertEqual(ctc_collapse([d, 0, d]), "DD")
        logits = torch.full((1, 3, NUM_CLASSES), -5.0)
        logits[0, [0, 1, 2], [d, 0, d]] = 5
        self.assertEqual(greedy_decode(logits)[0][0], "DD")
        self.assertEqual(ctc_collapse([0, 0, 0]), "")
        logits.requires_grad_()
        loss = compute_ctc_loss(
            torch.nn.CTCLoss(blank=0), logits, torch.tensor([d, d]),
            torch.tensor([2]), torch.device("cpu"),
        )
        self.assertLess(loss.item(), 0.01)
        loss.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())


    def test_plate_accuracy_and_cer_include_each_edit_type(self):
        predictions = ["074CV", "074CW", "07CV", "074CVX"]
        self.assertEqual(
            evaluate_predictions(predictions, ["074CV"] * 4),
            {"plate_acc": 0.25, "cer": 0.15},
        )

    def test_postprocess_plate_uses_selected_format(self):
        self.assertEqual(postprocess_plate(" 076-yr ", resolve_regex("es_uc3m")), ("076YR", True))
        self.assertEqual(postprocess_plate("076YR", resolve_regex("es_full")), ("076YR", False))
        self.assertEqual(postprocess_plate("??99--", resolve_regex("es_uc3m")), ("99", False))



class SyntheticPlateTests(TestCase):
    def test_generation_reuses_dataset_labels_and_seed(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            train = root / "train"
            train.mkdir()
            photo = np.full((75, 290, 3), 200, dtype=np.uint8)
            cv2.imwrite(str(train / "1_AN-99_9_AA.jpg"), photo)
            cv2.imwrite(str(train / "2_AN-GI18_9P_.jpg"), photo)
            generate(train, root / "first", 8, 42, root / "grid.png")
            generate(train, root / "second", 12, 42)
            dataset = PlateDataset(root / "first", preserve_aspect=True)
            self.assertEqual(len(dataset), 8)
            self.assertTrue((root / "grid.png").is_file())
            self.assertTrue((root / "first" / "distribucion.csv").is_file())
            for index, (path, label) in enumerate(dataset.samples):
                self.assertIn(len(label), (5, 6))
                self.assertEqual(path.read_bytes(), (root / "second" / path.name).read_bytes())
                image, target, decoded = dataset[index]
                self.assertEqual(tuple(image.shape), (1, 32, 128))
                self.assertEqual(decoded, label)
                self.assertEqual(target.tolist(), [CHAR_TO_IDX[ch] for ch in label])

    def test_rendering_preserves_layout_for_inference_heuristic(self):
        for two_lines in (False, True):
            image, _ = draw_plate("44_3X_M", two_lines, random.Random(42), np.random.default_rng(42))
            self.assertEqual(is_two_line_plate(image), two_lines)
