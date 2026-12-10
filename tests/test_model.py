from unittest import TestCase

import numpy as np
import torch

from src.dataset import CHAR_TO_IDX, NUM_CLASSES, is_two_line_plate, preprocess_plate
from src.model import CRNN
from src.train import compute_ctc_loss
from src.utils import ctc_collapse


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
        logits.requires_grad_()
        loss = compute_ctc_loss(
            torch.nn.CTCLoss(blank=0), logits, torch.tensor([d, d]),
            torch.tensor([2]), torch.device("cpu"),
        )
        self.assertLess(loss.item(), 0.01)
        loss.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
