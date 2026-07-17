"""Tests for calibration and interval estimation.

These matter because a miscalibrated confidence is shown to users and drives the
urgency banner, and a wrong CI would let noise be reported as an improvement.
"""

from __future__ import annotations

import numpy as np
import pytest

from dermai.eval.metrics import (
    bootstrap_ci,
    expected_calibration_error,
    mcnemar_test,
    softmax,
    temperature_scale,
)


class TestSoftmax:
    def test_rows_sum_to_one(self):
        p = softmax(np.random.randn(20, 7))
        np.testing.assert_allclose(p.sum(axis=1), 1.0, rtol=1e-6)

    def test_is_shift_invariant_and_does_not_overflow(self):
        # The max-subtraction guard: without it this overflows to nan.
        p = softmax(np.array([[1000.0, 1001.0, 999.0]]))
        assert np.isfinite(p).all()
        assert p.argmax() == 1


class TestECE:
    def test_perfectly_calibrated_model_scores_near_zero(self):
        rng = np.random.default_rng(0)
        n = 20000
        # Construct honest confidences: predict class 1 with prob p, and actually be
        # right with probability p.
        conf = rng.uniform(0.5, 1.0, n)
        correct = rng.random(n) < conf
        probs = np.zeros((n, 2))
        probs[:, 1] = conf
        probs[:, 0] = 1 - conf
        targets = np.where(correct, 1, 0)
        ece, _ = expected_calibration_error(probs, targets)
        assert ece < 0.02, f"honest model should have low ECE, got {ece}"

    def test_overconfident_model_is_penalised(self):
        n = 2000
        probs = np.zeros((n, 2))
        probs[:, 1] = 0.99  # always claims 99%
        probs[:, 0] = 0.01
        targets = np.zeros(n, dtype=int)  # ...and is always wrong
        ece, _ = expected_calibration_error(probs, targets)
        assert ece > 0.9

    def test_bins_cover_all_samples(self):
        probs = softmax(np.random.randn(500, 4))
        targets = np.random.randint(0, 4, 500)
        _, bins = expected_calibration_error(probs, targets, n_bins=10)
        assert sum(b["n"] for b in bins) == 500


class TestTemperatureScaling:
    def test_overconfident_logits_get_temperature_above_one(self):
        rng = np.random.default_rng(1)
        n = 3000
        targets = rng.integers(0, 3, n)
        # Sharp logits that are right only ~70% of the time -> overconfident.
        logits = rng.normal(0, 1, (n, 3))
        logits[np.arange(n), targets] += 4.0
        flip = rng.random(n) < 0.3
        logits[flip] = logits[flip][:, ::-1]
        t = temperature_scale(logits, targets)
        assert t > 1.0, f"expected T>1 to soften overconfidence, got {t}"

    def test_temperature_never_changes_the_prediction(self):
        # This is the property that makes calibration free: accuracy is untouched.
        rng = np.random.default_rng(2)
        logits = rng.normal(0, 3, (200, 6))
        before = logits.argmax(1)
        for t in (0.5, 1.0, 2.0, 7.5):
            assert (softmax(logits / t).argmax(1) == before).all()

    def test_returns_positive_temperature(self):
        rng = np.random.default_rng(3)
        logits = rng.normal(0, 1, (300, 4))
        targets = rng.integers(0, 4, 300)
        assert temperature_scale(logits, targets) > 0


class TestBootstrapCI:
    def test_interval_brackets_the_point_estimate(self):
        rng = np.random.default_rng(4)
        targets = rng.integers(0, 3, 400)
        preds = targets.copy()
        preds[:80] = (preds[:80] + 1) % 3
        point, lo, hi = bootstrap_ci(targets, preds, n_boot=400)
        assert lo <= point <= hi

    def test_smaller_samples_give_wider_intervals(self):
        rng = np.random.default_rng(5)
        big_t = rng.integers(0, 2, 3000)
        big_p = np.where(rng.random(3000) < 0.85, big_t, 1 - big_t)
        _, lo_b, hi_b = bootstrap_ci(big_t, big_p, n_boot=400)

        small_t, small_p = big_t[:60], big_p[:60]
        _, lo_s, hi_s = bootstrap_ci(small_t, small_p, n_boot=400)

        assert (hi_s - lo_s) > (hi_b - lo_b), "n=60 must be less certain than n=3000"

    def test_deterministic_for_a_seed(self):
        rng = np.random.default_rng(6)
        t = rng.integers(0, 2, 200)
        p = rng.integers(0, 2, 200)
        assert bootstrap_ci(t, p, seed=7) == bootstrap_ci(t, p, seed=7)


class TestMcNemar:
    def test_identical_models_are_not_significant(self):
        t = np.array([0, 1, 0, 1] * 25)
        out = mcnemar_test(t, t.copy(), t.copy())
        assert out["p_value"] == 1.0

    def test_clearly_better_model_is_significant(self):
        rng = np.random.default_rng(8)
        t = rng.integers(0, 2, 400)
        a = np.where(rng.random(400) < 0.55, t, 1 - t)  # barely better than chance
        b = t.copy()  # perfect
        out = mcnemar_test(t, a, b)
        assert out["p_value"] < 0.001
        assert out["n01"] > out["n10"]

    @pytest.mark.parametrize("n", [1, 2, 5])
    def test_tiny_discordant_counts_do_not_crash(self, n):
        t = np.zeros(50, dtype=int)
        a = t.copy()
        b = t.copy()
        b[:n] = 1  # n discordant pairs
        assert 0.0 <= mcnemar_test(t, a, b)["p_value"] <= 1.0
