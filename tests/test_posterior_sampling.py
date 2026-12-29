"""CPU checks for the next-token distribution. No model weights required."""

import unittest
from unittest.mock import patch

import torch

from model.eagle import utils as eagle, utils_alpha as eagle_alpha
from model.eagle2 import utils as eagle2, utils_alpha as eagle2_alpha
from model.eagle3 import utils as eagle3
from model.samd import utils as samd
from model.samd.tree_model.eagle2 import utils as samd_eagle2


IMPLEMENTATIONS = (eagle, eagle_alpha, eagle2, eagle2_alpha, eagle3, samd, samd_eagle2)


def posterior(module, logits, candidates, draws=(), **settings):
    if module is samd:
        config = samd.SamdGenerationConfig(greedy=not settings, **settings)
        with patch("random.random", side_effect=draws):
            best, length, scores = samd.eval_posterior(logits, candidates, config)
        # SAMD includes the root and returns a batch of one.
        return best, int(length) - 1, scores.squeeze(0)

    args = {}
    if module in (eagle, eagle_alpha, eagle2_alpha):
        # Point-mass proposals for token 1 and (if present) its sibling 2.
        proposals = torch.nn.functional.one_hot(candidates[:, 1], num_classes=3).float()
        args.update(
            cart_candidates_prob=torch.ones_like(candidates, dtype=torch.float),
            op=[proposals],
            p_indices=[[0, j] for j in range(len(candidates))],
            tree_candidates=None,
            b_indices=[[[], []] for _ in candidates],
        )
    if module in (eagle_alpha, eagle2_alpha):
        args.update(alpha=[0], alpha_num=[0])
    processor = module.prepare_logits_processor(**settings) if settings else None
    with patch("random.random", side_effect=draws):
        return module.evaluate_posterior(logits, candidates, processor, **args)


class TestPosteriorSampling(unittest.TestCase):
    def setUp(self):
        self.candidates = torch.tensor([[2, 1]])
        self.logits = torch.tensor([[[0.1, 0.6, 0.3], [0.6, 0.3, 0.1]]]).log()

    def test_bonus_distribution(self):
        for module in IMPLEMENTATIONS:
            # T=0.5 squares the probabilities before normalization.
            for settings, expected in (
                (dict(temperature=0.5), [36 / 46, 9 / 46, 1 / 46]),
                (dict(temperature=1.0, top_k=1), [1.0, 0.0, 0.0]),
                (dict(temperature=1.0, top_p=0.8), [2 / 3, 1 / 3, 0.0]),
                (dict(temperature=1.0), [0.6, 0.3, 0.1]),
            ):
                with self.subTest(module=module.__name__, settings=settings):
                    _, length, prob = posterior(
                        module, self.logits, self.candidates, [0.01], **settings
                    )
                    self.assertEqual(length, 1)
                    torch.testing.assert_close(prob, torch.tensor(expected))

    def test_rejection_keeps_the_adjusted_distribution(self):
        for module in IMPLEMENTATIONS:
            with self.subTest(module=module.__name__):
                _, length, prob = posterior(
                    module, self.logits, self.candidates, [0.99], temperature=0.5
                )
                self.assertEqual(length, 0)
                torch.testing.assert_close(prob, torch.tensor([0.1, 0.0, 0.9]))

    def test_greedy_returns_raw_logits(self):
        for module in IMPLEMENTATIONS:
            with self.subTest(module=module.__name__):
                _, length, scores = posterior(module, self.logits, self.candidates)
                self.assertEqual(int(length), 1)
                torch.testing.assert_close(scores, self.logits[0, 1])

    def test_sibling_accepted_after_rejection(self):
        # The residual covers the rejected position. The bonus belongs to
        # the accepted sibling's next row, even after an earlier rejection.
        candidates = torch.tensor([[2, 1], [2, 2]])
        logits = self.logits.repeat(2, 1, 1)
        logits[1, 1] = torch.tensor([0.3, 0.1, 0.6]).log()
        for module in IMPLEMENTATIONS:
            with self.subTest(module=module.__name__):
                best, length, prob = posterior(
                    module, logits, candidates, [0.99, 0.01], temperature=0.5
                )
                self.assertEqual(int(best), 1)
                self.assertEqual(length, 1)
                torch.testing.assert_close(prob, torch.tensor([9 / 46, 1 / 46, 36 / 46]))
