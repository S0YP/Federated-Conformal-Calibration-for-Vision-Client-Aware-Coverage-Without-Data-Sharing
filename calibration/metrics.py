"""Calibration metrics implementation."""

from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import torch
import torch.nn.functional as F


def compute_ece(
    probabilities: Union[np.ndarray, torch.Tensor],
    labels: Union[np.ndarray, torch.Tensor],
    num_bins: int = 15,
    return_bin_data: bool = False,
) -> Union[float, Tuple[float, Dict]]:
    """
    Compute Expected Calibration Error (ECE).

    ECE measures the weighted average of |accuracy - confidence| across bins.

    Args:
        probabilities: Predicted probabilities [N, C] or confidence scores [N]
        labels: True labels [N]
        num_bins: Number of bins for binning by confidence
        return_bin_data: Whether to return bin-level data

    Returns:
        ECE value (as percentage, 0-100), optionally with bin data
    """
    # Convert to numpy
    if isinstance(probabilities, torch.Tensor):
        probabilities = probabilities.detach().cpu().numpy()
    if isinstance(labels, torch.Tensor):
        labels = labels.detach().cpu().numpy()

    # Get confidences and predictions
    if probabilities.ndim == 2:
        confidences = np.max(probabilities, axis=1)
        predictions = np.argmax(probabilities, axis=1)
    else:
        confidences = probabilities
        predictions = labels  # Assume binary or already predictions

    # Compute accuracy
    accuracies = (predictions == labels).astype(float)

    # Bin by confidence
    bin_boundaries = np.linspace(0, 1, num_bins + 1)
    bin_indices = np.digitize(confidences, bin_boundaries[1:-1])

    # Compute ECE
    ece = 0.0
    bin_data = {
        'bin_confidences': [],
        'bin_accuracies': [],
        'bin_counts': [],
    }

    for bin_idx in range(num_bins):
        mask = bin_indices == bin_idx
        bin_count = mask.sum()

        if bin_count > 0:
            bin_conf = confidences[mask].mean()
            bin_acc = accuracies[mask].mean()
            bin_data['bin_confidences'].append(bin_conf)
            bin_data['bin_accuracies'].append(bin_acc)
            bin_data['bin_counts'].append(bin_count)

            # Weighted contribution to ECE
            ece += (bin_count / len(confidences)) * np.abs(bin_acc - bin_conf)
        else:
            bin_data['bin_confidences'].append(0)
            bin_data['bin_accuracies'].append(0)
            bin_data['bin_counts'].append(0)

    ece_percentage = ece * 100  # Convert to percentage

    if return_bin_data:
        return ece_percentage, bin_data
    return ece_percentage


def compute_mce(
    probabilities: Union[np.ndarray, torch.Tensor],
    labels: Union[np.ndarray, torch.Tensor],
    num_bins: int = 15,
) -> float:
    """
    Compute Maximum Calibration Error (MCE).

    MCE is the maximum |accuracy - confidence| across bins.

    Args:
        probabilities: Predicted probabilities [N, C]
        labels: True labels [N]
        num_bins: Number of bins

    Returns:
        MCE value (as percentage)
    """
    _, bin_data = compute_ece(probabilities, labels, num_bins, return_bin_data=True)

    max_error = 0.0
    for conf, acc, count in zip(
        bin_data['bin_confidences'],
        bin_data['bin_accuracies'],
        bin_data['bin_counts'],
    ):
        if count > 0:
            error = np.abs(acc - conf)
            max_error = max(max_error, error)

    return max_error * 100


def compute_nll(
    probabilities: Union[np.ndarray, torch.Tensor],
    labels: Union[np.ndarray, torch.Tensor],
    epsilon: float = 1e-10,
) -> float:
    """
    Compute Negative Log-Likelihood (NLL).

    Args:
        probabilities: Predicted probabilities [N, C]
        labels: True labels [N]
        epsilon: Small value for numerical stability

    Returns:
        Average NLL
    """
    if isinstance(probabilities, torch.Tensor):
        probabilities = probabilities.detach().cpu().numpy()
    if isinstance(labels, torch.Tensor):
        labels = labels.detach().cpu().numpy()

    # Get probability of true class
    n_samples = len(labels)
    true_probs = probabilities[np.arange(n_samples), labels]

    # Compute NLL
    nll = -np.log(np.clip(true_probs, epsilon, 1.0))

    return nll.mean()


def compute_brier_score(
    probabilities: Union[np.ndarray, torch.Tensor],
    labels: Union[np.ndarray, torch.Tensor],
) -> float:
    """
    Compute Brier Score.

    Brier Score = mean((p - y)^2) where y is one-hot labels.

    Args:
        probabilities: Predicted probabilities [N, C]
        labels: True labels [N]

    Returns:
        Brier score
    """
    if isinstance(probabilities, torch.Tensor):
        probabilities = probabilities.detach().cpu().numpy()
    if isinstance(labels, torch.Tensor):
        labels = labels.detach().cpu().numpy()

    n_samples, n_classes = probabilities.shape

    # One-hot encode labels
    one_hot = np.zeros((n_samples, n_classes))
    one_hot[np.arange(n_samples), labels] = 1

    # Compute Brier score
    brier = np.mean(np.sum((probabilities - one_hot) ** 2, axis=1))

    return brier


def compute_coverage(
    probabilities: Union[np.ndarray, torch.Tensor],
    labels: Union[np.ndarray, torch.Tensor],
    threshold: float,
) -> float:
    """
    Compute coverage at given confidence threshold.

    Coverage = P[y ∈ C] where C = {j : p_j >= threshold}.

    Args:
        probabilities: Predicted probabilities [N, C]
        labels: True labels [N]
        threshold: Confidence threshold for prediction sets

    Returns:
        Coverage (fraction of samples where true label is in prediction set)
    """
    if isinstance(probabilities, torch.Tensor):
        probabilities = probabilities.detach().cpu().numpy()
    if isinstance(labels, torch.Tensor):
        labels = labels.detach().cpu().numpy()

    n_samples = len(labels)

    # Get probability of true class
    true_probs = probabilities[np.arange(n_samples), labels]

    # Coverage: true class has probability >= threshold
    coverage = (true_probs >= threshold).mean()

    return coverage


def compute_prediction_sets(
    probabilities: Union[np.ndarray, torch.Tensor],
    threshold: float,
) -> List[np.ndarray]:
    """
    Compute prediction sets at given threshold.

    Args:
        probabilities: Predicted probabilities [N, C]
        threshold: Confidence threshold

    Returns:
        List of prediction sets (arrays of class indices)
    """
    if isinstance(probabilities, torch.Tensor):
        probabilities = probabilities.detach().cpu().numpy()

    n_samples = probabilities.shape[0]
    prediction_sets = []

    for i in range(n_samples):
        pred_set = np.where(probabilities[i] >= threshold)[0]
        prediction_sets.append(pred_set)

    return prediction_sets


def compute_set_size(
    probabilities: Union[np.ndarray, torch.Tensor],
    threshold: float,
) -> Dict[str, float]:
    """
    Compute prediction set size statistics.

    Args:
        probabilities: Predicted probabilities [N, C]
        threshold: Confidence threshold

    Returns:
        Dictionary with size statistics
    """
    prediction_sets = compute_prediction_sets(probabilities, threshold)

    sizes = [len(s) for s in prediction_sets]
    sizes = np.array(sizes)

    return {
        'mean': float(sizes.mean()),
        'std': float(sizes.std()),
        'min': int(sizes.min()),
        'max': int(sizes.max()),
        'median': float(np.median(sizes)),
        'empty_rate': float((sizes == 0).mean()),
        'singleton_rate': float((sizes == 1).mean()),
    }


def compute_per_client_coverage(
    client_probabilities: Dict[int, np.ndarray],
    client_labels: Dict[int, np.ndarray],
    threshold: Union[float, Dict[int, float]],
    target_coverage: float = 0.90,
) -> Dict[str, Any]:
    """
    Compute coverage for each client.

    Args:
        client_probabilities: Dict mapping client_id -> probabilities [N_c, C]
        client_labels: Dict mapping client_id -> labels [N_c]
        threshold: Single threshold or per-client thresholds
        target_coverage: Target coverage level

    Returns:
        Dictionary with per-client and aggregate coverage metrics
    """
    coverages = []
    set_sizes = []
    client_results = {}

    for client_id in client_probabilities.keys():
        probs = client_probabilities[client_id]
        labels = client_labels[client_id]

        # Get threshold for this client
        if isinstance(threshold, dict):
            thresh = threshold[client_id]
        else:
            thresh = threshold

        # Compute coverage
        cov = compute_coverage(probs, labels, thresh)
        coverages.append(cov)

        # Compute set size
        size_stats = compute_set_size(probs, thresh)
        set_sizes.append(size_stats['mean'])

        client_results[client_id] = {
            'coverage': cov,
            'coverage_error': abs(cov - target_coverage),
            'set_size': size_stats['mean'],
            'threshold': thresh,
            'n_samples': len(labels),
        }

    coverages = np.array(coverages)
    set_sizes = np.array(set_sizes)

    return {
        'per_client': client_results,
        'coverage_mean': float(coverages.mean()),
        'coverage_std': float(coverages.std()),
        'coverage_min': float(coverages.min()),
        'coverage_max': float(coverages.max()),
        'coverage_error_mean': float(np.abs(coverages - target_coverage).mean()),
        'coverage_dispersion': float(coverages.std()),
        'worst_case_gap': float(np.abs(coverages - target_coverage).max()),
        'set_size_mean': float(set_sizes.mean()),
        'set_size_std': float(set_sizes.std()),
    }


def compute_reliability_diagram(
    probabilities: Union[np.ndarray, torch.Tensor],
    labels: Union[np.ndarray, torch.Tensor],
    num_bins: int = 15,
) -> Dict[str, np.ndarray]:
    """
    Compute data for reliability diagram.

    Args:
        probabilities: Predicted probabilities [N, C]
        labels: True labels [N]
        num_bins: Number of bins

    Returns:
        Dictionary with bin centers, accuracies, confidences, and counts
    """
    _, bin_data = compute_ece(probabilities, labels, num_bins, return_bin_data=True)

    bin_centers = np.linspace(1 / (2 * num_bins), 1 - 1 / (2 * num_bins), num_bins)

    return {
        'bin_centers': bin_centers,
        'bin_accuracies': np.array(bin_data['bin_accuracies']),
        'bin_confidences': np.array(bin_data['bin_confidences']),
        'bin_counts': np.array(bin_data['bin_counts']),
    }


def compute_calibration_metrics(
    probabilities: Union[np.ndarray, torch.Tensor],
    labels: Union[np.ndarray, torch.Tensor],
    threshold: Optional[float] = None,
    target_coverage: float = 0.90,
    num_bins: int = 15,
) -> Dict[str, float]:
    """
    Compute all calibration metrics.

    Args:
        probabilities: Predicted probabilities [N, C]
        labels: True labels [N]
        threshold: Confidence threshold for prediction sets
        target_coverage: Target coverage level
        num_bins: Number of bins for ECE

    Returns:
        Dictionary with all metrics
    """
    metrics = {
        'ece': compute_ece(probabilities, labels, num_bins),
        'mce': compute_mce(probabilities, labels, num_bins),
        'nll': compute_nll(probabilities, labels),
        'brier': compute_brier_score(probabilities, labels),
    }

    # Add prediction set metrics if threshold provided
    if threshold is not None:
        metrics['coverage'] = compute_coverage(probabilities, labels, threshold)
        metrics['coverage_error'] = abs(metrics['coverage'] - target_coverage)

        size_stats = compute_set_size(probabilities, threshold)
        metrics['set_size'] = size_stats['mean']
        metrics['empty_rate'] = size_stats['empty_rate']
        metrics['singleton_rate'] = size_stats['singleton_rate']

    # Add accuracy
    if isinstance(probabilities, torch.Tensor):
        probabilities = probabilities.detach().cpu().numpy()
    if isinstance(labels, torch.Tensor):
        labels = labels.detach().cpu().numpy()

    predictions = np.argmax(probabilities, axis=1)
    metrics['accuracy'] = (predictions == labels).mean()

    return metrics


def find_threshold_for_coverage(
    probabilities: Union[np.ndarray, torch.Tensor],
    labels: Union[np.ndarray, torch.Tensor],
    target_coverage: float = 0.90,
    tolerance: float = 0.005,
) -> float:
    """
    Find threshold that achieves target coverage.

    Uses binary search to find optimal threshold.

    Args:
        probabilities: Predicted probabilities [N, C]
        labels: True labels [N]
        target_coverage: Target coverage
        tolerance: Acceptable tolerance around target

    Returns:
        Threshold achieving target coverage
    """
    if isinstance(probabilities, torch.Tensor):
        probabilities = probabilities.detach().cpu().numpy()
    if isinstance(labels, torch.Tensor):
        labels = labels.detach().cpu().numpy()

    n_samples = len(labels)
    true_probs = probabilities[np.arange(n_samples), labels]

    # Binary search for threshold
    low, high = 0.0, 1.0

    for _ in range(50):  # Max iterations
        mid = (low + high) / 2
        cov = compute_coverage(probabilities, labels, mid)

        if abs(cov - target_coverage) < tolerance:
            return mid

        if cov > target_coverage:
            low = mid  # Need higher threshold
        else:
            high = mid  # Need lower threshold

    return mid
