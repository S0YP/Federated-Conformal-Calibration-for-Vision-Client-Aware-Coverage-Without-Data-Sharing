"""Baseline calibration methods."""

from typing import Dict, List, Optional, Tuple, Union
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import minimize

from .metrics import compute_nll, compute_coverage


class Uncalibrated:
    """Uncalibrated baseline - just returns raw softmax probabilities."""

    def __init__(self):
        self.name = "Uncalibrated"

    def fit(self, logits: np.ndarray, labels: np.ndarray):
        """No fitting needed for uncalibrated."""
        pass

    def calibrate(self, logits: np.ndarray) -> np.ndarray:
        """Return softmax probabilities without calibration."""
        if isinstance(logits, torch.Tensor):
            logits = logits.detach().cpu().numpy()

        # Softmax
        exp_logits = np.exp(logits - np.max(logits, axis=1, keepdims=True))
        probs = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)

        return probs

    def get_threshold(self, target_coverage: float = 0.90) -> float:
        """Return default threshold (1 - target_coverage for conformal)."""
        return 1 - target_coverage


class GlobalTemperatureScaling:
    """
    Global Temperature Scaling.

    Fits a single temperature parameter T on validation data.
    Calibrated probabilities: softmax(logits / T)
    """

    def __init__(self):
        self.name = "Global_TS"
        self.temperature = 1.0

    def fit(
        self,
        logits: Union[np.ndarray, torch.Tensor],
        labels: Union[np.ndarray, torch.Tensor],
        method: str = 'minimize',
    ):
        """
        Fit temperature on validation data.

        Args:
            logits: Validation logits [N, C]
            labels: Validation labels [N]
            method: Optimization method ('minimize' or 'grid')
        """
        if isinstance(logits, torch.Tensor):
            logits = logits.detach().cpu().numpy()
        if isinstance(labels, torch.Tensor):
            labels = labels.detach().cpu().numpy()

        if method == 'grid':
            self._fit_grid_search(logits, labels)
        else:
            self._fit_minimize(logits, labels)

    def _fit_minimize(self, logits: np.ndarray, labels: np.ndarray):
        """Fit using scipy.optimize.minimize."""

        def nll_loss(temperature):
            scaled_logits = logits / temperature
            probs = self._softmax(scaled_logits)
            return compute_nll(probs, labels)

        result = minimize(
            nll_loss,
            x0=1.0,
            bounds=[(0.01, 10.0)],
            method='L-BFGS-B',
        )

        self.temperature = float(result.x[0])

    def _fit_grid_search(self, logits: np.ndarray, labels: np.ndarray):
        """Fit using grid search."""
        best_nll = float('inf')
        best_temp = 1.0

        for temp in np.linspace(0.1, 5.0, 50):
            scaled_logits = logits / temp
            probs = self._softmax(scaled_logits)
            nll = compute_nll(probs, labels)

            if nll < best_nll:
                best_nll = nll
                best_temp = temp

        self.temperature = best_temp

    def _softmax(self, logits: np.ndarray) -> np.ndarray:
        """Compute softmax."""
        exp_logits = np.exp(logits - np.max(logits, axis=1, keepdims=True))
        return exp_logits / np.sum(exp_logits, axis=1, keepdims=True)

    def calibrate(self, logits: Union[np.ndarray, torch.Tensor]) -> np.ndarray:
        """Apply temperature scaling."""
        if isinstance(logits, torch.Tensor):
            logits = logits.detach().cpu().numpy()

        scaled_logits = logits / self.temperature
        return self._softmax(scaled_logits)

    def get_params(self) -> Dict:
        """Get calibration parameters."""
        return {'temperature': self.temperature}


class PerClientTemperatureScaling:
    """
    Per-Client Temperature Scaling.

    Fits a separate temperature T_c for each client on their local calibration data.
    """

    def __init__(self):
        self.name = "Per_Client_TS"
        self.temperatures = {}  # client_id -> temperature

    def fit(
        self,
        client_logits: Dict[int, np.ndarray],
        client_labels: Dict[int, np.ndarray],
    ):
        """
        Fit temperature for each client.

        Args:
            client_logits: Dict mapping client_id -> logits [N_c, C]
            client_labels: Dict mapping client_id -> labels [N_c]
        """
        for client_id in client_logits.keys():
            logits = client_logits[client_id]
            labels = client_labels[client_id]

            if isinstance(logits, torch.Tensor):
                logits = logits.detach().cpu().numpy()
            if isinstance(labels, torch.Tensor):
                labels = labels.detach().cpu().numpy()

            # Fit temperature for this client
            ts = GlobalTemperatureScaling()
            ts.fit(logits, labels)
            self.temperatures[client_id] = ts.temperature

    def calibrate(
        self,
        logits: Union[np.ndarray, torch.Tensor],
        client_id: int,
    ) -> np.ndarray:
        """
        Apply client-specific temperature scaling.

        Args:
            logits: Logits [N, C]
            client_id: Client ID

        Returns:
            Calibrated probabilities
        """
        if isinstance(logits, torch.Tensor):
            logits = logits.detach().cpu().numpy()

        temp = self.temperatures.get(client_id, 1.0)
        scaled_logits = logits / temp

        exp_logits = np.exp(scaled_logits - np.max(scaled_logits, axis=1, keepdims=True))
        return exp_logits / np.sum(exp_logits, axis=1, keepdims=True)

    def get_params(self) -> Dict:
        """Get calibration parameters."""
        return {'temperatures': self.temperatures}


class PerClientConformal:
    """
    Per-Client Split Conformal Prediction (PCP).

    Each client computes their own threshold based on local calibration data.
    """

    def __init__(self, target_coverage: float = 0.90):
        self.name = "PCP"
        self.target_coverage = target_coverage
        self.thresholds = {}  # client_id -> threshold

    def fit(
        self,
        client_probabilities: Dict[int, np.ndarray],
        client_labels: Dict[int, np.ndarray],
    ):
        """
        Fit conformal threshold for each client.

        Args:
            client_probabilities: Dict mapping client_id -> probabilities [N_c, C]
            client_labels: Dict mapping client_id -> labels [N_c]
        """
        for client_id in client_probabilities.keys():
            probs = client_probabilities[client_id]
            labels = client_labels[client_id]

            if isinstance(probs, torch.Tensor):
                probs = probs.detach().cpu().numpy()
            if isinstance(labels, torch.Tensor):
                labels = labels.detach().cpu().numpy()

            # Compute nonconformity scores: s_i = 1 - p_true
            n_samples = len(labels)
            true_probs = probs[np.arange(n_samples), labels]
            scores = 1 - true_probs

            # Compute threshold: quantile at (1 - target_coverage)
            # With finite sample correction: (ceil((n+1)(1-α)) / n)-th quantile
            n = len(scores)
            q_level = np.ceil((n + 1) * self.target_coverage) / n
            q_level = min(q_level, 1.0)

            tau = np.quantile(scores, q_level)
            self.thresholds[client_id] = 1 - tau  # Convert back to probability threshold

    def get_prediction_set(
        self,
        probabilities: np.ndarray,
        client_id: int,
    ) -> List[np.ndarray]:
        """
        Get prediction sets for client.

        Args:
            probabilities: Probabilities [N, C]
            client_id: Client ID

        Returns:
            List of prediction sets
        """
        threshold = self.thresholds.get(client_id, 0.1)

        prediction_sets = []
        for i in range(len(probabilities)):
            pred_set = np.where(probabilities[i] >= threshold)[0]
            prediction_sets.append(pred_set)

        return prediction_sets

    def get_threshold(self, client_id: int) -> float:
        """Get threshold for client."""
        return self.thresholds.get(client_id, 0.1)

    def get_params(self) -> Dict:
        """Get calibration parameters."""
        return {
            'target_coverage': self.target_coverage,
            'thresholds': self.thresholds,
        }


class OraclePooledConformal:
    """
    Oracle Pooled Conformal Prediction.

    Pools all calibration data to compute a single global threshold.
    NOT deployable in practice (requires data sharing), but useful as baseline.
    """

    def __init__(self, target_coverage: float = 0.90):
        self.name = "Oracle_Pooled"
        self.target_coverage = target_coverage
        self.threshold = 0.1

    def fit(
        self,
        probabilities: np.ndarray,
        labels: np.ndarray,
    ):
        """
        Fit conformal threshold on pooled data.

        Args:
            probabilities: Pooled probabilities [N, C]
            labels: Pooled labels [N]
        """
        if isinstance(probabilities, torch.Tensor):
            probabilities = probabilities.detach().cpu().numpy()
        if isinstance(labels, torch.Tensor):
            labels = labels.detach().cpu().numpy()

        # Compute nonconformity scores
        n_samples = len(labels)
        true_probs = probabilities[np.arange(n_samples), labels]
        scores = 1 - true_probs

        # Compute threshold with finite sample correction
        n = len(scores)
        q_level = np.ceil((n + 1) * self.target_coverage) / n
        q_level = min(q_level, 1.0)

        tau = np.quantile(scores, q_level)
        self.threshold = 1 - tau

    def fit_from_clients(
        self,
        client_probabilities: Dict[int, np.ndarray],
        client_labels: Dict[int, np.ndarray],
    ):
        """
        Fit by pooling client data.

        Args:
            client_probabilities: Dict mapping client_id -> probabilities
            client_labels: Dict mapping client_id -> labels
        """
        # Pool all data
        all_probs = []
        all_labels = []

        for client_id in client_probabilities.keys():
            probs = client_probabilities[client_id]
            labels = client_labels[client_id]

            if isinstance(probs, torch.Tensor):
                probs = probs.detach().cpu().numpy()
            if isinstance(labels, torch.Tensor):
                labels = labels.detach().cpu().numpy()

            all_probs.append(probs)
            all_labels.append(labels)

        pooled_probs = np.concatenate(all_probs, axis=0)
        pooled_labels = np.concatenate(all_labels, axis=0)

        self.fit(pooled_probs, pooled_labels)

    def get_threshold(self) -> float:
        """Get the global threshold."""
        return self.threshold

    def get_params(self) -> Dict:
        """Get calibration parameters."""
        return {
            'target_coverage': self.target_coverage,
            'threshold': self.threshold,
        }


class PlattScaling:
    """
    Platt Scaling (logistic regression calibration).

    Fits A and B such that calibrated_prob = sigmoid(A * logit + B).
    Works best for binary classification.
    """

    def __init__(self):
        self.name = "Platt"
        self.A = 1.0
        self.B = 0.0

    def fit(
        self,
        logits: np.ndarray,
        labels: np.ndarray,
    ):
        """
        Fit Platt scaling parameters.

        For multi-class, applies to max logit.

        Args:
            logits: Logits [N, C]
            labels: Labels [N]
        """
        if isinstance(logits, torch.Tensor):
            logits = logits.detach().cpu().numpy()
        if isinstance(labels, torch.Tensor):
            labels = labels.detach().cpu().numpy()

        # For multi-class, use max logit
        max_logits = np.max(logits, axis=1)
        predictions = np.argmax(logits, axis=1)
        correct = (predictions == labels).astype(float)

        # Fit logistic regression
        from scipy.optimize import minimize

        def loss(params):
            A, B = params
            scaled = A * max_logits + B
            probs = 1 / (1 + np.exp(-scaled))
            # Binary cross-entropy
            eps = 1e-10
            return -np.mean(
                correct * np.log(probs + eps) +
                (1 - correct) * np.log(1 - probs + eps)
            )

        result = minimize(loss, x0=[1.0, 0.0], method='L-BFGS-B')
        self.A, self.B = result.x

    def calibrate(self, logits: np.ndarray) -> np.ndarray:
        """Apply Platt scaling."""
        if isinstance(logits, torch.Tensor):
            logits = logits.detach().cpu().numpy()

        # Scale max logit, keep relative differences
        scaled_logits = self.A * logits + self.B

        exp_logits = np.exp(scaled_logits - np.max(scaled_logits, axis=1, keepdims=True))
        return exp_logits / np.sum(exp_logits, axis=1, keepdims=True)

    def get_params(self) -> Dict:
        """Get calibration parameters."""
        return {'A': self.A, 'B': self.B}


def get_baseline_method(name: str, **kwargs):
    """
    Factory function for baseline calibration methods.

    Args:
        name: Method name
        **kwargs: Method-specific arguments

    Returns:
        Calibration method instance
    """
    name = name.lower().replace('-', '_').replace(' ', '_')

    if name in ['uncal', 'uncalibrated', 'none']:
        return Uncalibrated()
    elif name in ['global_ts', 'temperature_scaling', 'ts']:
        return GlobalTemperatureScaling()
    elif name in ['per_client_ts', 'local_ts']:
        return PerClientTemperatureScaling()
    elif name in ['pcp', 'per_client_conformal', 'split_conformal']:
        return PerClientConformal(**kwargs)
    elif name in ['oracle', 'oracle_pooled', 'pooled_conformal']:
        return OraclePooledConformal(**kwargs)
    elif name in ['platt', 'platt_scaling']:
        return PlattScaling()
    else:
        raise ValueError(f"Unknown calibration method: {name}")
