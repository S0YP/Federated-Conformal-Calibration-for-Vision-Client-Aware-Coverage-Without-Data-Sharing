"""Tests for FCC implementation."""

import pytest
import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from calibration.fcc import ClientFCC, ServerFCC, FCCCalibrator


class TestClientFCC:
    """Tests for client-side FCC."""

    def test_compute_scores(self):
        """Test score computation."""
        np.random.seed(42)
        n = 100
        num_classes = 10

        probs = np.random.dirichlet(np.ones(num_classes), n)
        labels = np.random.randint(0, num_classes, n)

        client = ClientFCC(client_id=0)
        scores = client.compute_scores(probs, labels)

        # Scores should be 1 - p_true
        expected = 1 - probs[np.arange(n), labels]

        np.testing.assert_array_almost_equal(scores, expected)

    def test_scores_range(self):
        """Scores should be in [0, 1]."""
        np.random.seed(42)
        n = 100
        num_classes = 10

        probs = np.random.dirichlet(np.ones(num_classes), n)
        labels = np.random.randint(0, num_classes, n)

        client = ClientFCC(client_id=0)
        scores = client.compute_scores(probs, labels)

        assert all(0 <= s <= 1 for s in scores)

    def test_quantile_computation(self):
        """Test quantile computation."""
        np.random.seed(42)
        n = 100
        num_classes = 10

        probs = np.random.dirichlet(np.ones(num_classes), n)
        labels = np.random.randint(0, num_classes, n)

        client = ClientFCC(client_id=0, config={'cushion_beta': 0})
        client.compute_scores(probs, labels)
        quantiles = client.compute_quantiles()

        # Check quantiles are monotonic
        taus = sorted(quantiles.keys())
        values = [quantiles[t] for t in taus]

        for i in range(len(values) - 1):
            assert values[i] <= values[i + 1] + 1e-6, "Quantiles not monotonic"

    def test_quantiles_in_range(self):
        """Quantiles should be in [0, 1]."""
        np.random.seed(42)
        n = 100
        num_classes = 10

        probs = np.random.dirichlet(np.ones(num_classes), n)
        labels = np.random.randint(0, num_classes, n)

        client = ClientFCC(client_id=0)
        client.compute_scores(probs, labels)
        quantiles = client.compute_quantiles()

        for tau, q in quantiles.items():
            assert 0 <= q <= 1, f"Quantile {tau} = {q} out of range"

    def test_summary_structure(self):
        """Test summary structure."""
        np.random.seed(42)
        n = 100
        num_classes = 10

        probs = np.random.dirichlet(np.ones(num_classes), n)
        labels = np.random.randint(0, num_classes, n)

        client = ClientFCC(client_id=5)
        summary = client.compute_and_get_summary(probs, labels)

        assert summary['client_id'] == 5
        assert summary['n_samples'] == n
        assert 'quantiles' in summary
        assert len(summary['quantiles']) > 0

    def test_ldp_noise(self):
        """Test LDP noise addition."""
        np.random.seed(42)
        n = 100
        num_classes = 10

        probs = np.random.dirichlet(np.ones(num_classes), n)
        labels = np.random.randint(0, num_classes, n)

        # Without LDP
        client_no_ldp = ClientFCC(client_id=0, config={'enable_ldp': False})
        summary_no_ldp = client_no_ldp.compute_and_get_summary(probs, labels)

        # With LDP
        client_ldp = ClientFCC(client_id=0, config={'enable_ldp': True, 'epsilon': 1.0})
        client_ldp.compute_scores(probs, labels)
        client_ldp.compute_quantiles()

        # Run multiple times to check noise is added
        noisy_samples = []
        for _ in range(10):
            np.random.seed(None)  # Reset seed
            noisy = client_ldp.add_ldp_noise()
            noisy_samples.append(list(noisy.values()))

        # Noisy samples should vary
        noisy_arr = np.array(noisy_samples)
        assert noisy_arr.std(axis=0).mean() > 0, "LDP noise not being added"


class TestServerFCC:
    """Tests for server-side FCC."""

    def setup_method(self):
        """Create test data for each test."""
        np.random.seed(42)
        self.num_clients = 5
        self.n_per_client = 100
        self.num_classes = 10

        self.summaries = []
        for cid in range(self.num_clients):
            probs = np.random.dirichlet(np.ones(self.num_classes), self.n_per_client)
            labels = np.random.randint(0, self.num_classes, self.n_per_client)

            client = ClientFCC(client_id=cid, config={'enable_ldp': False})
            summary = client.compute_and_get_summary(probs, labels)
            self.summaries.append(summary)

    def test_weight_computation(self):
        """Test weight computation."""
        server = ServerFCC()
        server.receive_summaries(self.summaries)
        weights = server.compute_weights()

        # Weights should sum to 1
        assert abs(sum(weights.values()) - 1.0) < 1e-6

        # All weights positive
        assert all(w > 0 for w in weights.values())

    def test_quantile_fusion(self):
        """Test quantile fusion."""
        server = ServerFCC(config={'trim_kappa': 0})
        server.receive_summaries(self.summaries)
        fused = server.fuse_quantiles()

        # Fused quantiles should be monotonic
        taus = sorted(fused.keys())
        values = [fused[t] for t in taus]

        for i in range(len(values) - 1):
            assert values[i] <= values[i + 1] + 1e-6, "Fused quantiles not monotonic"

    def test_fused_quantiles_in_range(self):
        """Fused quantiles should be in [0, 1]."""
        server = ServerFCC()
        server.receive_summaries(self.summaries)
        fused = server.fuse_quantiles()

        for tau, q in fused.items():
            assert 0 <= q <= 1, f"Fused quantile {tau} = {q} out of range"

    def test_threshold_computation(self):
        """Test client threshold computation."""
        server = ServerFCC(config={'target_coverage': 0.90, 'blend_lambda': 0.5})
        server.receive_summaries(self.summaries)
        thresholds = server.compute_thresholds()

        # Should have threshold for each client
        assert len(thresholds) == self.num_clients

        # Thresholds should be in (0, 1)
        for cid, thresh in thresholds.items():
            assert 0 < thresh < 1, f"Threshold for client {cid} = {thresh} out of range"

    def test_blend_lambda_extremes(self):
        """Test blending at extreme values."""
        # lambda = 0: pure local
        server_local = ServerFCC(config={'blend_lambda': 0.0, 'target_coverage': 0.90})
        server_local.receive_summaries(self.summaries)
        thresholds_local = server_local.compute_thresholds()

        # lambda = 1: pure global
        server_global = ServerFCC(config={'blend_lambda': 1.0, 'target_coverage': 0.90})
        server_global.receive_summaries(self.summaries)
        thresholds_global = server_global.compute_thresholds()

        # Global should have less variance
        var_local = np.var(list(thresholds_local.values()))
        var_global = np.var(list(thresholds_global.values()))

        # Pure global should have zero variance (all same threshold)
        assert var_global < 1e-6, "Pure global should have same threshold for all"

    def test_calibration_card(self):
        """Test calibration card creation."""
        server = ServerFCC(config={'target_coverage': 0.90})
        server.receive_summaries(self.summaries)
        server.compute_thresholds()
        card = server.create_calibration_card()

        assert 'temperature' in card
        assert 'target_coverage' in card
        assert 'client_thresholds' in card
        assert 'fused_quantiles' in card


class TestFCCCalibrator:
    """Tests for end-to-end FCC calibrator."""

    def test_calibration_pipeline(self):
        """Test full calibration pipeline."""
        np.random.seed(42)
        num_clients = 5
        n_per_client = 100
        num_classes = 10

        client_probs = {}
        client_labels = {}

        for cid in range(num_clients):
            probs = np.random.dirichlet(np.ones(num_classes), n_per_client)
            labels = np.random.randint(0, num_classes, n_per_client)
            client_probs[cid] = probs
            client_labels[cid] = labels

        calibrator = FCCCalibrator(config={'target_coverage': 0.90})
        card = calibrator.calibrate(client_probs, client_labels)

        # Check card structure
        assert 'temperature' in card
        assert 'client_thresholds' in card
        assert len(card['client_thresholds']) == num_clients

    def test_get_threshold(self):
        """Test threshold retrieval."""
        np.random.seed(42)
        num_clients = 3
        n_per_client = 50
        num_classes = 10

        client_probs = {}
        client_labels = {}

        for cid in range(num_clients):
            probs = np.random.dirichlet(np.ones(num_classes), n_per_client)
            labels = np.random.randint(0, num_classes, n_per_client)
            client_probs[cid] = probs
            client_labels[cid] = labels

        calibrator = FCCCalibrator()
        calibrator.calibrate(client_probs, client_labels)

        for cid in range(num_clients):
            thresh = calibrator.get_threshold(cid)
            assert 0 < thresh < 1

    def test_predict_with_calibration(self):
        """Test calibrated prediction."""
        np.random.seed(42)
        num_clients = 2
        n_per_client = 50
        num_classes = 10

        client_probs = {}
        client_labels = {}

        for cid in range(num_clients):
            probs = np.random.dirichlet(np.ones(num_classes), n_per_client)
            labels = np.random.randint(0, num_classes, n_per_client)
            client_probs[cid] = probs
            client_labels[cid] = labels

        calibrator = FCCCalibrator()
        calibrator.calibrate(client_probs, client_labels)

        # Make prediction
        test_logits = np.random.randn(10, num_classes)
        result = calibrator.predict_with_calibration(test_logits, client_id=0)

        assert 'probabilities' in result
        assert 'predictions' in result
        assert 'prediction_sets' in result
        assert result['probabilities'].shape == (10, num_classes)
        assert len(result['prediction_sets']) == 10


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
