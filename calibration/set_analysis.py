"""Prediction set efficiency analysis."""

from typing import Dict, List, Optional, Tuple, Any
import numpy as np
from scipy.integrate import trapezoid


def compute_prediction_sets(
    probabilities: np.ndarray,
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
    n_samples = probabilities.shape[0]
    prediction_sets = []

    for i in range(n_samples):
        pred_set = np.where(probabilities[i] >= threshold)[0]
        prediction_sets.append(pred_set)

    return prediction_sets


def compute_set_metrics(
    prediction_sets: List[np.ndarray],
    labels: np.ndarray,
) -> Dict[str, float]:
    """
    Compute prediction set metrics.

    Args:
        prediction_sets: List of prediction sets
        labels: True labels

    Returns:
        Dictionary with set metrics
    """
    sizes = np.array([len(s) for s in prediction_sets])

    # Coverage: true label in set
    covered = np.array([labels[i] in prediction_sets[i] for i in range(len(labels))])

    return {
        'average_size': float(sizes.mean()),
        'size_std': float(sizes.std()),
        'size_min': int(sizes.min()),
        'size_max': int(sizes.max()),
        'size_median': float(np.median(sizes)),
        'coverage': float(covered.mean()),
        'empty_rate': float((sizes == 0).mean()),
        'singleton_rate': float((sizes == 1).mean()),
    }


def find_coverage_threshold(
    probabilities: np.ndarray,
    labels: np.ndarray,
    target_coverage: float = 0.90,
    tolerance: float = 0.005,
) -> float:
    """
    Find threshold that achieves target coverage.

    Args:
        probabilities: Predicted probabilities [N, C]
        labels: True labels [N]
        target_coverage: Target coverage level
        tolerance: Acceptable tolerance

    Returns:
        Threshold achieving target coverage
    """
    n_samples = len(labels)
    true_probs = probabilities[np.arange(n_samples), labels]

    # Binary search
    low, high = 0.0, 1.0

    for _ in range(50):
        mid = (low + high) / 2

        # Compute coverage at this threshold
        covered = (true_probs >= mid).mean()

        if abs(covered - target_coverage) < tolerance:
            return mid

        if covered > target_coverage:
            low = mid
        else:
            high = mid

    return mid


def compute_equal_coverage_comparison(
    method_probabilities: Dict[str, np.ndarray],
    labels: np.ndarray,
    target_coverage: float = 0.90,
) -> Dict[str, Dict[str, float]]:
    """
    Compare methods at equal coverage.

    Args:
        method_probabilities: Dict mapping method -> probabilities
        labels: True labels
        target_coverage: Target coverage level

    Returns:
        Comparison results
    """
    results = {}

    for method, probs in method_probabilities.items():
        # Find threshold for target coverage
        threshold = find_coverage_threshold(probs, labels, target_coverage)

        # Compute prediction sets
        pred_sets = compute_prediction_sets(probs, threshold)

        # Compute metrics
        metrics = compute_set_metrics(pred_sets, labels)
        metrics['threshold'] = threshold

        results[method] = metrics

    return results


def compute_risk_coverage_curve(
    probabilities: np.ndarray,
    labels: np.ndarray,
    num_thresholds: int = 100,
) -> Dict[str, np.ndarray]:
    """
    Compute risk-coverage curve.

    Args:
        probabilities: Predicted probabilities [N, C]
        labels: True labels [N]
        num_thresholds: Number of threshold values

    Returns:
        Dictionary with coverage and risk arrays
    """
    n_samples = len(labels)
    predictions = np.argmax(probabilities, axis=1)
    confidences = np.max(probabilities, axis=1)
    correct = (predictions == labels)

    thresholds = np.linspace(0, 1, num_thresholds)
    coverages = []
    risks = []

    for thresh in thresholds:
        # Coverage: fraction of samples above threshold
        mask = confidences >= thresh
        coverage = mask.mean()
        coverages.append(coverage)

        # Risk: error rate on samples above threshold
        if mask.sum() > 0:
            risk = 1 - correct[mask].mean()
        else:
            risk = 0.0
        risks.append(risk)

    return {
        'thresholds': thresholds,
        'coverage': np.array(coverages),
        'risk': np.array(risks),
    }


def compute_risk_coverage_auc(
    coverage: np.ndarray,
    risk: np.ndarray,
) -> float:
    """
    Compute area under risk-coverage curve.

    Lower AUC = better selective prediction.

    Args:
        coverage: Coverage values
        risk: Risk values

    Returns:
        AUC value
    """
    # Sort by coverage (ascending)
    sorted_indices = np.argsort(coverage)
    sorted_coverage = coverage[sorted_indices]
    sorted_risk = risk[sorted_indices]

    # Compute AUC using trapezoidal rule
    auc = trapezoid(sorted_risk, sorted_coverage)

    return float(auc)


def compute_selective_risk_at_coverage(
    probabilities: np.ndarray,
    labels: np.ndarray,
    target_coverage: float = 0.90,
) -> float:
    """
    Compute selective risk at specified coverage.

    Args:
        probabilities: Predicted probabilities [N, C]
        labels: True labels [N]
        target_coverage: Target coverage level

    Returns:
        Selective risk (error rate)
    """
    predictions = np.argmax(probabilities, axis=1)
    confidences = np.max(probabilities, axis=1)
    correct = (predictions == labels)

    # Find threshold for target coverage
    threshold = np.percentile(confidences, (1 - target_coverage) * 100)

    # Compute risk on selected samples
    mask = confidences >= threshold
    if mask.sum() > 0:
        risk = 1 - correct[mask].mean()
    else:
        risk = 0.0

    return float(risk)


def analyze_set_efficiency(
    method_results: Dict[str, Dict[str, Any]],
    target_coverage: float = 0.90,
) -> Dict[str, Any]:
    """
    Analyze prediction set efficiency across methods.

    Args:
        method_results: Results from evaluate_all_methods
        target_coverage: Target coverage level

    Returns:
        Efficiency analysis
    """
    analysis = {
        'equal_coverage_comparison': {},
        'set_size_reduction': {},
    }

    # Get set sizes at equal coverage
    baseline_size = None
    for method, res in method_results.items():
        if 'global' in res:
            size = res['global'].get('set_size_mean', 0)
            analysis['equal_coverage_comparison'][method] = {
                'set_size': size,
                'coverage': res['global'].get('coverage_mean', 0),
            }

            if method == 'Uncalibrated':
                baseline_size = size

    # Compute reduction vs baseline
    if baseline_size and baseline_size > 0:
        for method in analysis['equal_coverage_comparison']:
            size = analysis['equal_coverage_comparison'][method]['set_size']
            reduction = (baseline_size - size) / baseline_size * 100
            analysis['set_size_reduction'][method] = reduction

    return analysis
