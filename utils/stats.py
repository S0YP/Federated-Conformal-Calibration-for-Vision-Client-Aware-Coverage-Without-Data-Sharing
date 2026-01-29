"""Statistical testing and analysis utilities."""

from typing import Dict, List, Optional, Tuple, Union, Any
import numpy as np
from scipy import stats


def compute_statistics(
    values: Union[List[float], np.ndarray],
    confidence_level: float = 0.95,
) -> Dict[str, float]:
    """
    Compute summary statistics for a list of values.

    Args:
        values: List or array of values
        confidence_level: Confidence level for CI (default: 0.95)

    Returns:
        Dictionary with mean, std, ci_lower, ci_upper, median, min, max
    """
    values = np.array(values)
    n = len(values)

    if n == 0:
        return {
            'mean': np.nan,
            'std': np.nan,
            'ci_lower': np.nan,
            'ci_upper': np.nan,
            'median': np.nan,
            'min': np.nan,
            'max': np.nan,
            'n': 0,
        }

    mean = np.mean(values)
    std = np.std(values, ddof=1) if n > 1 else 0.0
    median = np.median(values)

    # Confidence interval using t-distribution
    if n > 1:
        t_value = stats.t.ppf((1 + confidence_level) / 2, n - 1)
        margin = t_value * std / np.sqrt(n)
        ci_lower = mean - margin
        ci_upper = mean + margin
    else:
        ci_lower = mean
        ci_upper = mean

    return {
        'mean': float(mean),
        'std': float(std),
        'ci_lower': float(ci_lower),
        'ci_upper': float(ci_upper),
        'median': float(median),
        'min': float(np.min(values)),
        'max': float(np.max(values)),
        'n': n,
    }


def paired_t_test(
    values_a: Union[List[float], np.ndarray],
    values_b: Union[List[float], np.ndarray],
    alternative: str = 'two-sided',
) -> Dict[str, float]:
    """
    Perform paired t-test comparing two methods.

    Args:
        values_a: Values from method A (e.g., across seeds)
        values_b: Values from method B
        alternative: 'two-sided', 'less', or 'greater'

    Returns:
        Dictionary with statistic, p_value, and significance markers
    """
    values_a = np.array(values_a)
    values_b = np.array(values_b)

    if len(values_a) != len(values_b):
        raise ValueError("Arrays must have same length for paired t-test")

    if len(values_a) < 2:
        return {
            'statistic': np.nan,
            'p_value': 1.0,
            'significant_0.05': False,
            'significant_0.01': False,
            'significant_0.001': False,
            'effect_size': np.nan,
        }

    # Perform paired t-test
    statistic, p_value = stats.ttest_rel(values_a, values_b, alternative=alternative)

    # Compute Cohen's d (effect size)
    diff = values_a - values_b
    effect_size = np.mean(diff) / np.std(diff, ddof=1)

    return {
        'statistic': float(statistic),
        'p_value': float(p_value),
        'significant_0.05': p_value < 0.05,
        'significant_0.01': p_value < 0.01,
        'significant_0.001': p_value < 0.001,
        'effect_size': float(effect_size),
    }


def wilcoxon_test(
    values_a: Union[List[float], np.ndarray],
    values_b: Union[List[float], np.ndarray],
    alternative: str = 'two-sided',
) -> Dict[str, float]:
    """
    Perform Wilcoxon signed-rank test (non-parametric alternative to paired t-test).

    Args:
        values_a: Values from method A
        values_b: Values from method B
        alternative: 'two-sided', 'less', or 'greater'

    Returns:
        Dictionary with statistic, p_value, and significance markers
    """
    values_a = np.array(values_a)
    values_b = np.array(values_b)

    if len(values_a) != len(values_b):
        raise ValueError("Arrays must have same length")

    if len(values_a) < 2:
        return {
            'statistic': np.nan,
            'p_value': 1.0,
            'significant_0.05': False,
        }

    try:
        statistic, p_value = stats.wilcoxon(values_a, values_b, alternative=alternative)
    except ValueError:
        # All differences might be zero
        return {
            'statistic': np.nan,
            'p_value': 1.0,
            'significant_0.05': False,
        }

    return {
        'statistic': float(statistic),
        'p_value': float(p_value),
        'significant_0.05': p_value < 0.05,
        'significant_0.01': p_value < 0.01,
        'significant_0.001': p_value < 0.001,
    }


def bootstrap_ci(
    values: Union[List[float], np.ndarray],
    statistic_func: callable = np.mean,
    n_bootstrap: int = 10000,
    confidence_level: float = 0.95,
    seed: Optional[int] = None,
) -> Tuple[float, float]:
    """
    Compute bootstrap confidence interval.

    Args:
        values: Sample values
        statistic_func: Function to compute statistic (default: mean)
        n_bootstrap: Number of bootstrap samples
        confidence_level: Confidence level
        seed: Random seed

    Returns:
        Tuple of (ci_lower, ci_upper)
    """
    if seed is not None:
        np.random.seed(seed)

    values = np.array(values)
    n = len(values)

    if n < 2:
        stat = statistic_func(values)
        return (stat, stat)

    # Generate bootstrap samples
    bootstrap_stats = []
    for _ in range(n_bootstrap):
        sample = np.random.choice(values, size=n, replace=True)
        bootstrap_stats.append(statistic_func(sample))

    bootstrap_stats = np.array(bootstrap_stats)

    # Compute percentiles
    alpha = 1 - confidence_level
    ci_lower = np.percentile(bootstrap_stats, alpha / 2 * 100)
    ci_upper = np.percentile(bootstrap_stats, (1 - alpha / 2) * 100)

    return (float(ci_lower), float(ci_upper))


def aggregate_results(
    results_list: List[Dict[str, Any]],
    metrics: Optional[List[str]] = None,
) -> Dict[str, Dict[str, float]]:
    """
    Aggregate results across multiple seeds.

    Args:
        results_list: List of result dictionaries (one per seed)
        metrics: List of metric names to aggregate (default: auto-detect)

    Returns:
        Dictionary mapping metric -> statistics
    """
    if not results_list:
        return {}

    # Auto-detect metrics from first result
    if metrics is None:
        # Assume nested structure: results['global']['metric']
        if 'global' in results_list[0]:
            metrics = list(results_list[0]['global'].keys())
        else:
            metrics = [k for k in results_list[0].keys() if isinstance(results_list[0][k], (int, float))]

    aggregated = {}

    for metric in metrics:
        values = []
        for res in results_list:
            if 'global' in res and metric in res['global']:
                val = res['global'][metric]
            elif metric in res:
                val = res[metric]
            else:
                continue

            if isinstance(val, (int, float)) and not np.isnan(val):
                values.append(val)

        if values:
            aggregated[metric] = compute_statistics(values)
        else:
            aggregated[metric] = compute_statistics([])

    return aggregated


def compare_methods(
    results_by_method: Dict[str, List[Dict[str, Any]]],
    baseline: str = 'Uncalibrated',
    metrics: Optional[List[str]] = None,
) -> Dict[str, Dict[str, Dict[str, Any]]]:
    """
    Compare methods against a baseline with statistical testing.

    Args:
        results_by_method: Dict mapping method -> list of results (per seed)
        baseline: Name of baseline method for comparison
        metrics: Metrics to compare

    Returns:
        Dictionary with aggregated results and comparisons
    """
    if baseline not in results_by_method:
        raise ValueError(f"Baseline {baseline} not found")

    # Auto-detect metrics
    if metrics is None:
        first_method = next(iter(results_by_method.values()))
        if first_method and 'global' in first_method[0]:
            metrics = list(first_method[0]['global'].keys())
        else:
            metrics = []

    comparison = {}

    for method, results_list in results_by_method.items():
        comparison[method] = {
            'aggregated': aggregate_results(results_list, metrics),
            'vs_baseline': {},
        }

        if method != baseline:
            # Statistical comparison against baseline
            baseline_results = results_by_method[baseline]

            for metric in metrics:
                method_values = []
                baseline_values = []

                for res_m, res_b in zip(results_list, baseline_results):
                    if 'global' in res_m and metric in res_m['global']:
                        method_values.append(res_m['global'][metric])
                    if 'global' in res_b and metric in res_b['global']:
                        baseline_values.append(res_b['global'][metric])

                if len(method_values) == len(baseline_values) and len(method_values) > 1:
                    comparison[method]['vs_baseline'][metric] = paired_t_test(
                        method_values,
                        baseline_values,
                    )

    return comparison


def format_mean_std(
    mean: float,
    std: float,
    precision: int = 2,
    multiplier: float = 1.0,
) -> str:
    """
    Format mean ± std string.

    Args:
        mean: Mean value
        std: Standard deviation
        precision: Decimal places
        multiplier: Multiplier (e.g., 100 for percentage)

    Returns:
        Formatted string like "2.5±0.3"
    """
    mean_val = mean * multiplier
    std_val = std * multiplier
    return f"{mean_val:.{precision}f}±{std_val:.{precision}f}"


def add_significance_markers(
    value_str: str,
    p_value: float,
) -> str:
    """
    Add significance markers to a value string.

    Args:
        value_str: Formatted value string
        p_value: P-value from statistical test

    Returns:
        String with significance markers (*, **, ***)
    """
    if p_value < 0.001:
        return value_str + "***"
    elif p_value < 0.01:
        return value_str + "**"
    elif p_value < 0.05:
        return value_str + "*"
    return value_str


def bonferroni_correction(
    p_values: List[float],
) -> List[float]:
    """
    Apply Bonferroni correction for multiple testing.

    Args:
        p_values: List of p-values

    Returns:
        List of corrected p-values
    """
    n = len(p_values)
    return [min(p * n, 1.0) for p in p_values]


def holm_bonferroni_correction(
    p_values: List[float],
) -> List[float]:
    """
    Apply Holm-Bonferroni correction for multiple testing.

    Args:
        p_values: List of p-values

    Returns:
        List of corrected p-values
    """
    n = len(p_values)
    sorted_indices = np.argsort(p_values)
    sorted_p = np.array(p_values)[sorted_indices]

    corrected = np.zeros(n)
    for i, idx in enumerate(sorted_indices):
        corrected[idx] = min(sorted_p[i] * (n - i), 1.0)

    # Enforce monotonicity
    for i in range(1, n):
        corrected[sorted_indices[i]] = max(
            corrected[sorted_indices[i]],
            corrected[sorted_indices[i-1]]
        )

    return corrected.tolist()
