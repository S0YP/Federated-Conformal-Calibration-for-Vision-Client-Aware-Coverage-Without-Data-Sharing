"""Fairness metrics for federated calibration."""

from typing import Dict, List, Optional, Any, Tuple
import numpy as np


def compute_worst_case_gap(
    per_client_coverage: Dict[int, float],
    target: float = 0.90,
) -> float:
    """
    Compute worst-case coverage gap.

    Worst-case gap = max_c |Coverage_c - target|

    Args:
        per_client_coverage: Dict mapping client_id -> coverage
        target: Target coverage level

    Returns:
        Worst-case gap (higher is worse)
    """
    coverages = list(per_client_coverage.values())
    gaps = [abs(c - target) for c in coverages]
    return max(gaps)


def compute_equity_ratio(
    per_client_coverage: Dict[int, float],
) -> float:
    """
    Compute equity ratio.

    Equity ratio = min_c(Coverage_c) / max_c(Coverage_c)

    Args:
        per_client_coverage: Dict mapping client_id -> coverage

    Returns:
        Equity ratio in [0, 1], 1.0 is perfect equity
    """
    coverages = list(per_client_coverage.values())
    if max(coverages) == 0:
        return 0.0
    return min(coverages) / max(coverages)


def compute_coverage_dispersion(
    per_client_coverage: Dict[int, float],
) -> float:
    """
    Compute coverage dispersion (standard deviation).

    Args:
        per_client_coverage: Dict mapping client_id -> coverage

    Returns:
        Standard deviation of coverage across clients
    """
    coverages = list(per_client_coverage.values())
    return float(np.std(coverages))


def compute_coverage_iqr(
    per_client_coverage: Dict[int, float],
) -> float:
    """
    Compute interquartile range of coverage.

    Args:
        per_client_coverage: Dict mapping client_id -> coverage

    Returns:
        IQR (Q3 - Q1)
    """
    coverages = list(per_client_coverage.values())
    q1 = np.percentile(coverages, 25)
    q3 = np.percentile(coverages, 75)
    return float(q3 - q1)


def stratify_by_client_size(
    per_client_metrics: Dict[int, Dict[str, float]],
    client_sizes: Dict[int, int],
    num_quantiles: int = 5,
) -> Dict[str, Dict[str, float]]:
    """
    Stratify metrics by client calibration set size.

    Args:
        per_client_metrics: Dict mapping client_id -> metrics dict
        client_sizes: Dict mapping client_id -> size
        num_quantiles: Number of size quantiles (default: 5 for quintiles)

    Returns:
        Dict mapping size_group -> aggregated metrics
    """
    # Get size quantile boundaries
    sizes = list(client_sizes.values())
    quantile_boundaries = np.percentile(
        sizes,
        np.linspace(0, 100, num_quantiles + 1)
    )

    # Assign clients to quantiles
    client_quantiles = {}
    for cid, size in client_sizes.items():
        for q in range(num_quantiles):
            if quantile_boundaries[q] <= size <= quantile_boundaries[q + 1]:
                client_quantiles[cid] = q
                break

    # Aggregate metrics by quantile
    stratified = {}
    for q in range(num_quantiles):
        clients_in_q = [cid for cid, cq in client_quantiles.items() if cq == q]

        if not clients_in_q:
            continue

        q_metrics = {}
        for metric_name in per_client_metrics[clients_in_q[0]].keys():
            values = [per_client_metrics[cid][metric_name] for cid in clients_in_q]
            q_metrics[metric_name] = {
                'mean': float(np.mean(values)),
                'std': float(np.std(values)),
                'min': float(np.min(values)),
                'max': float(np.max(values)),
                'n_clients': len(clients_in_q),
            }

        size_range = (int(quantile_boundaries[q]), int(quantile_boundaries[q + 1]))
        stratified[f'Q{q+1} ({size_range[0]}-{size_range[1]})'] = q_metrics

    return stratified


def stratify_by_label_skew(
    per_client_metrics: Dict[int, Dict[str, float]],
    client_label_skew: Dict[int, float],
    thresholds: Tuple[float, float] = (0.5, 1.5),
) -> Dict[str, Dict[str, float]]:
    """
    Stratify metrics by label skew level.

    Args:
        per_client_metrics: Dict mapping client_id -> metrics dict
        client_label_skew: Dict mapping client_id -> KL divergence from uniform
        thresholds: (low_threshold, high_threshold) for categorization

    Returns:
        Dict mapping skew_level -> aggregated metrics
    """
    low_thresh, high_thresh = thresholds

    # Categorize clients
    categories = {'low': [], 'medium': [], 'high': []}

    for cid, skew in client_label_skew.items():
        if skew < low_thresh:
            categories['low'].append(cid)
        elif skew < high_thresh:
            categories['medium'].append(cid)
        else:
            categories['high'].append(cid)

    # Aggregate metrics
    stratified = {}
    for level, clients in categories.items():
        if not clients:
            continue

        level_metrics = {}
        for metric_name in per_client_metrics[clients[0]].keys():
            values = [per_client_metrics[cid][metric_name] for cid in clients]
            level_metrics[metric_name] = {
                'mean': float(np.mean(values)),
                'std': float(np.std(values)),
                'n_clients': len(clients),
            }

        stratified[f'{level}_skew'] = level_metrics

    return stratified


def stratify_by_domain(
    per_client_metrics: Dict[int, Dict[str, float]],
    client_domains: Dict[int, str],
) -> Dict[str, Dict[str, float]]:
    """
    Stratify metrics by domain (for multi-domain datasets).

    Args:
        per_client_metrics: Dict mapping client_id -> metrics dict
        client_domains: Dict mapping client_id -> domain name

    Returns:
        Dict mapping domain -> aggregated metrics
    """
    # Group by domain
    domain_clients = {}
    for cid, domain in client_domains.items():
        if domain not in domain_clients:
            domain_clients[domain] = []
        domain_clients[domain].append(cid)

    # Aggregate
    stratified = {}
    for domain, clients in domain_clients.items():
        if not clients:
            continue

        domain_metrics = {}
        for metric_name in per_client_metrics[clients[0]].keys():
            values = [per_client_metrics[cid][metric_name] for cid in clients]
            domain_metrics[metric_name] = {
                'mean': float(np.mean(values)),
                'std': float(np.std(values)),
                'n_clients': len(clients),
            }

        stratified[domain] = domain_metrics

    return stratified


def compute_fairness_metrics(
    per_client_coverage: Dict[int, float],
    target_coverage: float = 0.90,
) -> Dict[str, float]:
    """
    Compute all fairness metrics.

    Args:
        per_client_coverage: Dict mapping client_id -> coverage
        target_coverage: Target coverage level

    Returns:
        Dictionary with all fairness metrics
    """
    coverages = list(per_client_coverage.values())

    return {
        'worst_case_gap': compute_worst_case_gap(per_client_coverage, target_coverage),
        'equity_ratio': compute_equity_ratio(per_client_coverage),
        'dispersion': compute_coverage_dispersion(per_client_coverage),
        'iqr': compute_coverage_iqr(per_client_coverage),
        'coverage_mean': float(np.mean(coverages)),
        'coverage_std': float(np.std(coverages)),
        'coverage_min': float(np.min(coverages)),
        'coverage_max': float(np.max(coverages)),
        'coverage_median': float(np.median(coverages)),
        'abs_error_mean': float(np.mean([abs(c - target_coverage) for c in coverages])),
        'n_clients': len(coverages),
    }


def compute_fairness_score(
    metrics: Dict[str, float],
    weights: Optional[Dict[str, float]] = None,
) -> float:
    """
    Compute aggregate fairness score.

    Higher score = more fair (range 0-100).

    Args:
        metrics: Fairness metrics dictionary
        weights: Optional weights for each component

    Returns:
        Fairness score in [0, 100]
    """
    if weights is None:
        weights = {
            'equity_ratio': 0.4,
            'dispersion': 0.3,
            'worst_case_gap': 0.3,
        }

    score = 0.0

    # Equity ratio: higher is better (already in [0, 1])
    if 'equity_ratio' in weights:
        score += weights['equity_ratio'] * metrics['equity_ratio'] * 100

    # Dispersion: lower is better (normalize assuming max ~0.2)
    if 'dispersion' in weights:
        disp_score = max(0, 1 - metrics['dispersion'] / 0.2) * 100
        score += weights['dispersion'] * disp_score

    # Worst case gap: lower is better (normalize assuming max ~0.2)
    if 'worst_case_gap' in weights:
        gap_score = max(0, 1 - metrics['worst_case_gap'] / 0.2) * 100
        score += weights['worst_case_gap'] * gap_score

    return score


def compare_fairness_across_methods(
    method_results: Dict[str, Dict[int, float]],
    target_coverage: float = 0.90,
) -> Dict[str, Dict[str, float]]:
    """
    Compare fairness metrics across calibration methods.

    Args:
        method_results: Dict mapping method_name -> per_client_coverage
        target_coverage: Target coverage level

    Returns:
        Dict mapping method_name -> fairness metrics
    """
    comparison = {}

    for method, coverage_dict in method_results.items():
        metrics = compute_fairness_metrics(coverage_dict, target_coverage)
        metrics['fairness_score'] = compute_fairness_score(metrics)
        comparison[method] = metrics

    return comparison
