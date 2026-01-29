"""
Federated Conformal Calibration (FCC) Implementation.

Main algorithm components:
1. ClientFCC: Client-side quantile computation and privacy
2. ServerFCC: Server-side quantile fusion and threshold computation
3. FCCCalibrator: End-to-end calibration pipeline
"""

from typing import Dict, List, Optional, Tuple, Union, Any
import numpy as np
import torch
from scipy.interpolate import interp1d
from sklearn.isotonic import IsotonicRegression


class ClientFCC:
    """
    Client-side FCC calibration.

    Computes quantiles of nonconformity scores on local calibration data.
    Optionally adds LDP noise for privacy.
    """

    def __init__(
        self,
        client_id: int,
        config: Optional[Dict] = None,
    ):
        """
        Initialize client FCC.

        Args:
            client_id: Unique client identifier
            config: Configuration with:
                - quantile_grid: List of quantile levels (default: [0.5, 0.6, ..., 0.99])
                - cushion_beta: Cushion parameter for small samples
                - epsilon: LDP privacy parameter (None or inf for no privacy)
        """
        self.client_id = client_id
        self.config = config or {}

        # Quantile grid
        self.quantile_grid = self.config.get(
            'quantile_grid',
            [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 0.99]
        )

        # Cushion parameter
        self.cushion_beta = self.config.get('cushion_beta', 0.03)

        # Privacy parameters
        self.epsilon = self.config.get('epsilon', float('inf'))
        self.enable_ldp = self.config.get('enable_ldp', False)

        # Computed values
        self.scores = None
        self.quantiles = None
        self.n_samples = 0

    def compute_scores(
        self,
        probabilities: Union[np.ndarray, torch.Tensor],
        labels: Union[np.ndarray, torch.Tensor],
    ) -> np.ndarray:
        """
        Compute nonconformity scores.

        Score s_i = 1 - p_true (probability of true class).

        Args:
            probabilities: Predicted probabilities [N, C]
            labels: True labels [N]

        Returns:
            Array of scores [N]
        """
        if isinstance(probabilities, torch.Tensor):
            probabilities = probabilities.detach().cpu().numpy()
        if isinstance(labels, torch.Tensor):
            labels = labels.detach().cpu().numpy()

        n_samples = len(labels)
        true_probs = probabilities[np.arange(n_samples), labels]
        self.scores = 1 - true_probs
        self.n_samples = n_samples

        return self.scores

    def compute_quantiles(
        self,
        scores: Optional[np.ndarray] = None,
    ) -> Dict[float, float]:
        """
        Compute quantiles on the quantile grid.

        Applies cushion adjustment for small samples:
        q̃(τ) = q(min(τ + β/√n, 1))

        Args:
            scores: Nonconformity scores (default: self.scores)

        Returns:
            Dictionary mapping quantile level -> quantile value
        """
        if scores is None:
            scores = self.scores

        if scores is None or len(scores) == 0:
            raise ValueError("No scores available. Call compute_scores first.")

        n = len(scores)
        quantiles = {}

        for tau in self.quantile_grid:
            # Apply cushion adjustment
            adjusted_tau = min(tau + self.cushion_beta / np.sqrt(n), 1.0)
            q_value = np.quantile(scores, adjusted_tau)
            quantiles[tau] = q_value

        self.quantiles = quantiles
        return quantiles

    def add_ldp_noise(
        self,
        quantiles: Optional[Dict[float, float]] = None,
    ) -> Dict[float, float]:
        """
        Add Local Differential Privacy noise to quantiles.

        Noise: Lap(Δ/ε) where Δ = 1/n_c (sensitivity for quantiles).

        Args:
            quantiles: Quantile dictionary (default: self.quantiles)

        Returns:
            Noisy quantile dictionary
        """
        if quantiles is None:
            quantiles = self.quantiles

        if not self.enable_ldp or self.epsilon == float('inf'):
            return quantiles

        # Sensitivity for quantiles: Δ = 1/n
        sensitivity = 1.0 / max(self.n_samples, 1)

        # Laplace scale
        scale = sensitivity / self.epsilon

        noisy_quantiles = {}
        for tau, q_value in quantiles.items():
            noise = np.random.laplace(0, scale)
            noisy_q = np.clip(q_value + noise, 0, 1)  # Scores in [0, 1]
            noisy_quantiles[tau] = noisy_q

        return noisy_quantiles

    def get_summary(self) -> Dict[str, Any]:
        """
        Get client summary to send to server.

        Returns:
            Dictionary with:
                - client_id: Client identifier
                - n_samples: Number of calibration samples
                - quantiles: (Possibly noisy) quantile values
        """
        if self.quantiles is None:
            raise ValueError("Quantiles not computed. Call compute_quantiles first.")

        # Apply LDP if enabled
        if self.enable_ldp:
            quantiles = self.add_ldp_noise(self.quantiles)
        else:
            quantiles = self.quantiles

        return {
            'client_id': self.client_id,
            'n_samples': self.n_samples,
            'quantiles': quantiles,
        }

    def compute_and_get_summary(
        self,
        probabilities: Union[np.ndarray, torch.Tensor],
        labels: Union[np.ndarray, torch.Tensor],
    ) -> Dict[str, Any]:
        """
        Convenience method: compute scores, quantiles, and return summary.

        Args:
            probabilities: Predicted probabilities [N, C]
            labels: True labels [N]

        Returns:
            Client summary dictionary
        """
        self.compute_scores(probabilities, labels)
        self.compute_quantiles()
        return self.get_summary()


class ServerFCC:
    """
    Server-side FCC calibration.

    Fuses client quantiles into global estimates and computes
    client-specific thresholds via blending.
    """

    def __init__(self, config: Optional[Dict] = None):
        """
        Initialize server FCC.

        Args:
            config: Configuration with:
                - blend_lambda: Blending parameter (0=local, 1=global)
                - trim_kappa: Fraction to trim from each end
                - weight_rho: Exponent for size-based weighting
                - target_coverage: Target coverage level (e.g., 0.90)
        """
        self.config = config or {}

        self.blend_lambda = self.config.get('blend_lambda', 0.6)
        self.trim_kappa = self.config.get('trim_kappa', 0.05)
        self.weight_rho = self.config.get('weight_rho', 0.75)
        self.target_coverage = self.config.get('target_coverage', 0.90)

        # Computed values
        self.client_summaries = {}
        self.weights = {}
        self.fused_quantiles = {}
        self.client_thresholds = {}
        self.global_temperature = 1.0

    def receive_summaries(self, summaries: List[Dict[str, Any]]):
        """
        Receive client summaries.

        Args:
            summaries: List of client summary dictionaries
        """
        self.client_summaries = {
            s['client_id']: s for s in summaries
        }

    def compute_weights(self) -> Dict[int, float]:
        """
        Compute aggregation weights for clients.

        Weight: w_c = n_c^ρ / Σ n_j^ρ

        Returns:
            Dictionary mapping client_id -> weight
        """
        sizes = {
            cid: s['n_samples'] ** self.weight_rho
            for cid, s in self.client_summaries.items()
        }

        total = sum(sizes.values())

        self.weights = {
            cid: size / total for cid, size in sizes.items()
        }

        return self.weights

    def fuse_quantiles(self) -> Dict[float, float]:
        """
        Fuse client quantiles into global estimates.

        For each τ in grid:
        1. Collect client quantiles q_c(τ)
        2. Sort by value
        3. Trim top/bottom κ weight
        4. Weighted interpolation to get Q(τ)
        5. Apply isotonic regression for monotonicity

        Returns:
            Dictionary mapping quantile level -> fused quantile value
        """
        if not self.weights:
            self.compute_weights()

        # Get quantile grid from first client
        first_client = next(iter(self.client_summaries.values()))
        quantile_grid = list(first_client['quantiles'].keys())

        fused = {}

        for tau in quantile_grid:
            # Collect (quantile_value, weight) pairs
            values_weights = []
            for cid, summary in self.client_summaries.items():
                q_value = summary['quantiles'].get(tau, 0.5)
                weight = self.weights[cid]
                values_weights.append((q_value, weight, cid))

            # Sort by quantile value
            values_weights.sort(key=lambda x: x[0])

            # Trimmed weighted mean
            fused[tau] = self._trimmed_weighted_mean(values_weights)

        # Apply isotonic regression for monotonicity
        self.fused_quantiles = self._isotonic_regression(fused)

        return self.fused_quantiles

    def _trimmed_weighted_mean(
        self,
        values_weights: List[Tuple[float, float, int]],
    ) -> float:
        """
        Compute trimmed weighted mean.

        Args:
            values_weights: List of (value, weight, client_id) tuples, sorted by value

        Returns:
            Trimmed weighted mean
        """
        if not values_weights:
            return 0.5

        # Compute cumulative weights
        total_weight = sum(vw[1] for vw in values_weights)
        trim_weight = self.trim_kappa * total_weight

        # Find trim boundaries
        cumsum = 0
        start_idx = 0
        for i, (_, w, _) in enumerate(values_weights):
            cumsum += w
            if cumsum >= trim_weight:
                start_idx = i
                break

        cumsum = 0
        end_idx = len(values_weights) - 1
        for i in range(len(values_weights) - 1, -1, -1):
            cumsum += values_weights[i][1]
            if cumsum >= trim_weight:
                end_idx = i
                break

        # Ensure valid range
        if start_idx >= end_idx:
            start_idx = 0
            end_idx = len(values_weights) - 1

        # Compute weighted mean on trimmed set
        trimmed = values_weights[start_idx:end_idx + 1]
        total = sum(vw[1] for vw in trimmed)

        if total == 0:
            return np.mean([vw[0] for vw in trimmed])

        weighted_sum = sum(vw[0] * vw[1] for vw in trimmed)
        return weighted_sum / total

    def _isotonic_regression(
        self,
        quantiles: Dict[float, float],
    ) -> Dict[float, float]:
        """
        Apply isotonic regression for monotonicity.

        Args:
            quantiles: Raw fused quantiles

        Returns:
            Monotonic quantiles
        """
        taus = sorted(quantiles.keys())
        values = [quantiles[tau] for tau in taus]

        # Fit isotonic regression
        ir = IsotonicRegression(increasing=True, out_of_bounds='clip')
        monotonic_values = ir.fit_transform(taus, values)

        return {tau: val for tau, val in zip(taus, monotonic_values)}

    def compute_thresholds(self) -> Dict[int, float]:
        """
        Compute client-specific thresholds via blending.

        For target τ* = 1 - α:
        - Get Q(τ*) from fused quantiles
        - For each client c:
          t_c = (1-λ)·q_c(τ*) + λ·Q(τ*)
          ϑ_c = 1 - t_c

        Returns:
            Dictionary mapping client_id -> threshold
        """
        if not self.fused_quantiles:
            self.fuse_quantiles()

        # Target quantile level
        target_tau = self.target_coverage

        # Get global quantile via interpolation
        global_q = self._interpolate_quantile(self.fused_quantiles, target_tau)

        self.client_thresholds = {}

        for cid, summary in self.client_summaries.items():
            # Get local quantile
            local_q = self._interpolate_quantile(summary['quantiles'], target_tau)

            # Blend local and global
            blended_q = (1 - self.blend_lambda) * local_q + self.blend_lambda * global_q

            # Convert to confidence threshold
            threshold = 1 - blended_q
            self.client_thresholds[cid] = threshold

        return self.client_thresholds

    def _interpolate_quantile(
        self,
        quantiles: Dict[float, float],
        target_tau: float,
    ) -> float:
        """
        Interpolate quantile value for target level.

        Args:
            quantiles: Quantile dictionary
            target_tau: Target quantile level

        Returns:
            Interpolated quantile value
        """
        taus = sorted(quantiles.keys())
        values = [quantiles[tau] for tau in taus]

        if target_tau in quantiles:
            return quantiles[target_tau]

        # Linear interpolation
        f = interp1d(taus, values, kind='linear', fill_value='extrapolate')
        return float(f(target_tau))

    def fit_global_temperature(
        self,
        logits: Optional[np.ndarray] = None,
        labels: Optional[np.ndarray] = None,
    ) -> float:
        """
        Fit global temperature from fused quantiles or validation data.

        Args:
            logits: Optional pooled validation logits
            labels: Optional pooled validation labels

        Returns:
            Optimal temperature
        """
        if logits is not None and labels is not None:
            # Fit temperature on validation data
            from .baselines import GlobalTemperatureScaling
            ts = GlobalTemperatureScaling()
            ts.fit(logits, labels)
            self.global_temperature = ts.temperature
        else:
            # Estimate from fused quantiles
            # Match operating points at u ∈ {0.80, 0.95}
            # This is a simplified heuristic
            self.global_temperature = 1.0

        return self.global_temperature

    def create_calibration_card(self) -> Dict[str, Any]:
        """
        Create calibration card for deployment.

        Returns:
            Dictionary with all calibration parameters
        """
        return {
            'temperature': self.global_temperature,
            'target_coverage': self.target_coverage,
            'blend_lambda': self.blend_lambda,
            'client_thresholds': self.client_thresholds,
            'fused_quantiles': self.fused_quantiles,
            'weights': self.weights,
        }


class FCCCalibrator:
    """
    End-to-end FCC calibration pipeline.

    Coordinates client-side and server-side calibration.
    """

    def __init__(self, config: Optional[Dict] = None):
        """
        Initialize FCC calibrator.

        Args:
            config: Configuration dictionary
        """
        self.config = config or {}
        self.client_fccs = {}
        self.server_fcc = None
        self.calibration_card = None

    def calibrate(
        self,
        client_probabilities: Dict[int, np.ndarray],
        client_labels: Dict[int, np.ndarray],
        pooled_logits: Optional[np.ndarray] = None,
        pooled_labels: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """
        Run full FCC calibration pipeline.

        Args:
            client_probabilities: Dict mapping client_id -> probabilities [N_c, C]
            client_labels: Dict mapping client_id -> labels [N_c]
            pooled_logits: Optional pooled logits for temperature fitting
            pooled_labels: Optional pooled labels

        Returns:
            Calibration card
        """
        # Step 1: Client-side computation
        summaries = []
        for client_id in client_probabilities.keys():
            client_fcc = ClientFCC(
                client_id=client_id,
                config=self.config,
            )
            summary = client_fcc.compute_and_get_summary(
                client_probabilities[client_id],
                client_labels[client_id],
            )
            summaries.append(summary)
            self.client_fccs[client_id] = client_fcc

        # Step 2: Server-side fusion
        self.server_fcc = ServerFCC(self.config)
        self.server_fcc.receive_summaries(summaries)
        self.server_fcc.compute_weights()
        self.server_fcc.fuse_quantiles()
        self.server_fcc.compute_thresholds()

        # Step 3: Fit global temperature (optional)
        if pooled_logits is not None and pooled_labels is not None:
            self.server_fcc.fit_global_temperature(pooled_logits, pooled_labels)

        # Create calibration card
        self.calibration_card = self.server_fcc.create_calibration_card()

        return self.calibration_card

    def get_threshold(self, client_id: int) -> float:
        """Get calibration threshold for a client."""
        if self.calibration_card is None:
            raise ValueError("Calibration not performed. Call calibrate first.")

        return self.calibration_card['client_thresholds'].get(client_id, 0.1)

    def get_temperature(self) -> float:
        """Get global temperature."""
        if self.calibration_card is None:
            raise ValueError("Calibration not performed. Call calibrate first.")

        return self.calibration_card['temperature']

    def predict_with_calibration(
        self,
        logits: np.ndarray,
        client_id: int,
    ) -> Dict[str, np.ndarray]:
        """
        Make calibrated predictions.

        Args:
            logits: Input logits [N, C]
            client_id: Client ID for threshold lookup

        Returns:
            Dictionary with probabilities, prediction sets, etc.
        """
        if isinstance(logits, torch.Tensor):
            logits = logits.detach().cpu().numpy()

        # Apply temperature scaling
        temp = self.get_temperature()
        scaled_logits = logits / temp

        # Compute probabilities
        exp_logits = np.exp(scaled_logits - np.max(scaled_logits, axis=1, keepdims=True))
        probs = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)

        # Get threshold and compute prediction sets
        threshold = self.get_threshold(client_id)
        prediction_sets = [
            np.where(probs[i] >= threshold)[0]
            for i in range(len(probs))
        ]

        return {
            'probabilities': probs,
            'predictions': np.argmax(probs, axis=1),
            'confidence': np.max(probs, axis=1),
            'prediction_sets': prediction_sets,
            'set_sizes': np.array([len(s) for s in prediction_sets]),
            'threshold': threshold,
            'temperature': temp,
        }


def run_fcc_calibration(
    model,
    federated_data,
    config: Dict,
    device: torch.device = torch.device('cpu'),
) -> Dict[str, Any]:
    """
    Run FCC calibration on federated data.

    Convenience function for common use case.

    Args:
        model: Trained model
        federated_data: FederatedDataset instance
        config: Calibration configuration
        device: Computation device

    Returns:
        Calibration card
    """
    model.eval()

    # Collect predictions from all clients
    client_probs = {}
    client_labels = {}

    for client_id in range(federated_data.num_clients):
        cal_loader = federated_data.get_client_loader(client_id, split='cal')

        all_probs = []
        all_labels = []

        with torch.no_grad():
            for batch in cal_loader:
                if len(batch) == 2:
                    inputs, targets = batch
                else:
                    inputs, targets, _ = batch

                inputs = inputs.to(device)
                logits = model(inputs)
                probs = torch.softmax(logits, dim=-1)

                all_probs.append(probs.cpu().numpy())
                all_labels.append(targets.numpy())

        client_probs[client_id] = np.concatenate(all_probs, axis=0)
        client_labels[client_id] = np.concatenate(all_labels, axis=0)

    # Run FCC calibration
    calibrator = FCCCalibrator(config)
    calibration_card = calibrator.calibrate(client_probs, client_labels)

    return calibration_card
