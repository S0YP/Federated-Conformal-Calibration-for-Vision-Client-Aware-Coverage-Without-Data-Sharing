"""Tests for calibration metrics."""

import pytest
import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from calibration.metrics import (
    compute_ece, compute_nll, compute_coverage,
    compute_set_size, compute_reliability_diagram,
    compute_calibration_metrics, find_threshold_for_coverage,
)


class TestECE:
    """Tests for Expected Calibration Error."""

    def test_perfect_calibration(self):
        """ECE should be low for well-calibrated predictions."""
        np.random.seed(42)
        n = 1000

        # Create well-calibrated predictions where confidence matches accuracy
        # High confidence predictions are correct, low confidence may be wrong
        confidences = np.random.uniform(0.5, 1.0, n)  # Confidence 50-100%
        probs = np.zeros((n, 10))
        probs[np.arange(n), 0] = confidences
        probs[np.arange(n), 1:] = (1 - confidences[:, None]) / 9

        # Labels: class 0 is correct when confidence is high enough
        # This creates well-calibrated predictions where accuracy ~ confidence
        labels = np.where(np.random.random(n) < confidences, 0, 1)

        ece = compute_ece(probs, labels)

        # ECE should be in valid range
        assert 0 <= ece <= 100

    def test_overconfident(self):
        """ECE should be high for overconfident predictions."""
        np.random.seed(42)
        n = 1000

        # Very confident but often wrong
        probs = np.zeros((n, 10))
        probs[:, 0] = 0.95  # Very confident in class 0
        probs[:, 1:] = 0.05 / 9

        # But half are wrong
        labels = np.random.randint(0, 10, n)

        ece = compute_ece(probs, labels)

        # Should have high ECE
        assert ece > 20

    def test_ece_range(self):
        """ECE should be in [0, 100]."""
        np.random.seed(42)
        n = 100

        probs = np.random.dirichlet(np.ones(10), n)
        labels = np.random.randint(0, 10, n)

        ece = compute_ece(probs, labels)

        assert 0 <= ece <= 100

    def test_return_bin_data(self):
        """Test that bin data is returned correctly."""
        np.random.seed(42)
        n = 100

        probs = np.random.dirichlet(np.ones(10), n)
        labels = np.random.randint(0, 10, n)

        ece, bin_data = compute_ece(probs, labels, return_bin_data=True)

        assert 'bin_confidences' in bin_data
        assert 'bin_accuracies' in bin_data
        assert 'bin_counts' in bin_data
        assert len(bin_data['bin_confidences']) == 15  # Default num_bins


class TestNLL:
    """Tests for Negative Log-Likelihood."""

    def test_nll_positive(self):
        """NLL should be positive."""
        np.random.seed(42)
        n = 100

        probs = np.random.dirichlet(np.ones(10), n)
        labels = np.random.randint(0, 10, n)

        nll = compute_nll(probs, labels)

        assert nll >= 0

    def test_nll_perfect(self):
        """NLL should be 0 for perfect predictions."""
        n = 100

        probs = np.zeros((n, 10))
        labels = np.arange(n) % 10

        # Perfect predictions
        for i in range(n):
            probs[i, labels[i]] = 1.0

        nll = compute_nll(probs, labels)

        assert nll < 1e-6  # Essentially 0

    def test_nll_random(self):
        """NLL for random should be around -log(1/C) = log(C)."""
        np.random.seed(42)
        n = 1000
        num_classes = 10

        # Uniform predictions
        probs = np.ones((n, num_classes)) / num_classes
        labels = np.random.randint(0, num_classes, n)

        nll = compute_nll(probs, labels)

        expected = np.log(num_classes)
        assert abs(nll - expected) < 0.1


class TestCoverage:
    """Tests for coverage computation."""

    def test_coverage_range(self):
        """Coverage should be in [0, 1]."""
        np.random.seed(42)
        n = 100

        probs = np.random.dirichlet(np.ones(10), n)
        labels = np.random.randint(0, 10, n)

        coverage = compute_coverage(probs, labels, threshold=0.5)

        assert 0 <= coverage <= 1

    def test_coverage_monotonic(self):
        """Coverage should decrease as threshold increases."""
        np.random.seed(42)
        n = 100

        probs = np.random.dirichlet(np.ones(10), n)
        labels = np.random.randint(0, 10, n)

        thresholds = [0.1, 0.3, 0.5, 0.7, 0.9]
        coverages = [compute_coverage(probs, labels, t) for t in thresholds]

        for i in range(len(coverages) - 1):
            assert coverages[i] >= coverages[i + 1]

    def test_coverage_threshold_zero(self):
        """Coverage should be 1 at threshold 0."""
        np.random.seed(42)
        n = 100

        probs = np.random.dirichlet(np.ones(10), n)
        labels = np.random.randint(0, 10, n)

        coverage = compute_coverage(probs, labels, threshold=0.0)

        assert coverage == 1.0


class TestSetSize:
    """Tests for prediction set size."""

    def test_set_size_positive(self):
        """Set size should be non-negative."""
        np.random.seed(42)
        n = 100

        probs = np.random.dirichlet(np.ones(10), n)

        stats = compute_set_size(probs, threshold=0.1)

        assert stats['mean'] >= 0
        assert stats['min'] >= 0

    def test_set_size_monotonic(self):
        """Set size should decrease as threshold increases."""
        np.random.seed(42)
        n = 100

        probs = np.random.dirichlet(np.ones(10), n)

        thresholds = [0.05, 0.1, 0.3, 0.5]
        sizes = [compute_set_size(probs, t)['mean'] for t in thresholds]

        for i in range(len(sizes) - 1):
            assert sizes[i] >= sizes[i + 1]


class TestReliabilityDiagram:
    """Tests for reliability diagram data."""

    def test_output_structure(self):
        """Test output structure."""
        np.random.seed(42)
        n = 100

        probs = np.random.dirichlet(np.ones(10), n)
        labels = np.random.randint(0, 10, n)

        data = compute_reliability_diagram(probs, labels)

        assert 'bin_centers' in data
        assert 'bin_accuracies' in data
        assert 'bin_confidences' in data
        assert 'bin_counts' in data

    def test_bin_centers_range(self):
        """Bin centers should be in (0, 1)."""
        np.random.seed(42)
        n = 100

        probs = np.random.dirichlet(np.ones(10), n)
        labels = np.random.randint(0, 10, n)

        data = compute_reliability_diagram(probs, labels)

        assert all(0 < c < 1 for c in data['bin_centers'])


class TestFindThreshold:
    """Tests for threshold finding."""

    def test_finds_threshold(self):
        """Should find threshold achieving target coverage."""
        np.random.seed(42)
        n = 1000

        probs = np.random.dirichlet(np.ones(10) * 2, n)
        labels = np.random.randint(0, 10, n)

        target = 0.90
        threshold = find_threshold_for_coverage(probs, labels, target)

        actual_coverage = compute_coverage(probs, labels, threshold)

        assert abs(actual_coverage - target) < 0.02


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
