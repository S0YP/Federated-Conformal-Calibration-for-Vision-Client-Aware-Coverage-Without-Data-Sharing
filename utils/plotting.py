"""Plotting utilities for visualization."""

from typing import Dict, List, Optional, Tuple, Any
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend


# Color scheme for methods
METHOD_COLORS = {
    'Uncalibrated': '#7f7f7f',  # Gray
    'Uncal': '#7f7f7f',
    'Global_TS': '#ff7f0e',     # Orange
    'Global TS': '#ff7f0e',
    'Per_Client_TS': '#2ca02c', # Green
    'Per-Client TS': '#2ca02c',
    'PCP': '#d62728',           # Red
    'FCC': '#1f77b4',           # Blue
    'Oracle': '#9467bd',        # Purple
}

# Marker styles
METHOD_MARKERS = {
    'Uncalibrated': 'o',
    'Uncal': 'o',
    'Global_TS': 's',
    'Global TS': 's',
    'Per_Client_TS': '^',
    'Per-Client TS': '^',
    'PCP': 'D',
    'FCC': 'v',
    'Oracle': 'p',
}

# Publication-quality plot settings
PLOT_CONFIG = {
    'font.size': 10,
    'axes.labelsize': 11,
    'axes.titlesize': 12,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'legend.fontsize': 9,
    'figure.figsize': (7, 5),
    'figure.dpi': 150,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'lines.linewidth': 1.5,
    'lines.markersize': 6,
}


def setup_plot_style():
    """Configure matplotlib for publication-quality plots."""
    plt.rcParams.update(PLOT_CONFIG)
    plt.style.use('seaborn-v0_8-whitegrid')


def get_method_color(method: str) -> str:
    """Get color for a method."""
    return METHOD_COLORS.get(method, '#333333')


def get_method_marker(method: str) -> str:
    """Get marker for a method."""
    return METHOD_MARKERS.get(method, 'o')


def save_figure(
    fig: plt.Figure,
    path: str,
    formats: List[str] = ['pdf', 'png'],
    dpi: int = 300,
):
    """
    Save figure in multiple formats.

    Args:
        fig: Matplotlib figure
        path: Base path (without extension)
        formats: List of formats to save
        dpi: DPI for raster formats
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    for fmt in formats:
        fig.savefig(f"{path}.{fmt}", dpi=dpi, bbox_inches='tight')


def plot_reliability_diagram(
    reliability_data: Dict[str, np.ndarray],
    title: str = "Reliability Diagram",
    ax: Optional[plt.Axes] = None,
) -> plt.Figure:
    """
    Plot reliability diagram (calibration curve).

    Args:
        reliability_data: Dict with bin_centers, bin_accuracies, bin_confidences
        title: Plot title
        ax: Optional axes to plot on

    Returns:
        Matplotlib figure
    """
    setup_plot_style()

    if ax is None:
        fig, ax = plt.subplots(figsize=(6, 6))
    else:
        fig = ax.figure

    bin_centers = reliability_data['bin_centers']
    bin_accuracies = reliability_data['bin_accuracies']
    bin_counts = reliability_data.get('bin_counts', None)

    # Perfect calibration line
    ax.plot([0, 1], [0, 1], 'k--', label='Perfect calibration', linewidth=1)

    # Reliability curve
    ax.plot(bin_centers, bin_accuracies, 'o-', color='#1f77b4',
            linewidth=2, markersize=8, label='Model')

    # Fill gap
    ax.fill_between(bin_centers, bin_accuracies, bin_centers,
                    alpha=0.3, color='#1f77b4')

    ax.set_xlabel('Confidence')
    ax.set_ylabel('Accuracy')
    ax.set_title(title)
    ax.legend(loc='upper left')
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1])
    ax.set_aspect('equal')

    return fig


def plot_multi_reliability(
    reliability_data_dict: Dict[str, Dict[str, np.ndarray]],
    title: str = "Reliability Comparison",
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Plot reliability diagrams for multiple methods.

    Args:
        reliability_data_dict: Dict mapping method -> reliability data
        title: Plot title
        save_path: Optional path to save figure

    Returns:
        Matplotlib figure
    """
    setup_plot_style()

    fig, ax = plt.subplots(figsize=(7, 6))

    # Perfect calibration line
    ax.plot([0, 1], [0, 1], 'k--', label='Perfect', linewidth=1)

    for method, data in reliability_data_dict.items():
        color = get_method_color(method)
        marker = get_method_marker(method)

        bin_centers = data['bin_centers']
        bin_accuracies = data['bin_accuracies']

        ax.plot(bin_centers, bin_accuracies, marker=marker, color=color,
                linewidth=1.5, markersize=6, label=method)

    ax.set_xlabel('Confidence')
    ax.set_ylabel('Accuracy')
    ax.set_title(title)
    ax.legend(loc='upper left')
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1])

    if save_path:
        save_figure(fig, save_path)

    return fig


def plot_client_coverage(
    coverage_results: Dict[str, Dict[int, float]],
    target_coverage: float = 0.90,
    title: str = "Client-Conditional Coverage",
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Plot client-conditional coverage for multiple methods.

    Args:
        coverage_results: Dict mapping method -> (client_id -> coverage)
        target_coverage: Target coverage level
        title: Plot title
        save_path: Optional path to save figure

    Returns:
        Matplotlib figure
    """
    setup_plot_style()

    fig, ax = plt.subplots(figsize=(10, 5))

    # Sort clients by first method's coverage
    first_method = next(iter(coverage_results.values()))
    client_order = sorted(first_method.keys(), key=lambda c: first_method[c])
    x_positions = np.arange(len(client_order))

    for i, (method, coverages) in enumerate(coverage_results.items()):
        color = get_method_color(method)
        marker = get_method_marker(method)

        y_values = [coverages[c] for c in client_order]
        offset = (i - len(coverage_results) / 2) * 0.15

        ax.scatter(x_positions + offset, y_values, c=color, marker=marker,
                   s=30, label=method, alpha=0.7)

    # Target line
    ax.axhline(y=target_coverage, color='k', linestyle='--',
               linewidth=1, label=f'Target ({target_coverage:.0%})')

    # Target band
    ax.axhspan(target_coverage - 0.05, target_coverage + 0.05,
               alpha=0.1, color='green')

    ax.set_xlabel('Clients (sorted by coverage)')
    ax.set_ylabel('Coverage')
    ax.set_title(title)
    ax.legend(loc='upper left', ncol=2)
    ax.set_ylim([0.5, 1.05])

    if save_path:
        save_figure(fig, save_path)

    return fig


def plot_metric_comparison(
    results: Dict[str, Dict[str, float]],
    metric: str,
    title: Optional[str] = None,
    ylabel: Optional[str] = None,
    lower_is_better: bool = True,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Plot bar chart comparing a metric across methods.

    Args:
        results: Dict mapping method -> metrics dict
        metric: Metric name to plot
        title: Plot title
        ylabel: Y-axis label
        lower_is_better: Whether lower values are better
        save_path: Optional path to save figure

    Returns:
        Matplotlib figure
    """
    setup_plot_style()

    fig, ax = plt.subplots(figsize=(8, 5))

    methods = list(results.keys())
    values = [results[m].get(metric, 0) for m in methods]
    stds = [results[m].get(f'{metric}_std', 0) for m in methods]
    colors = [get_method_color(m) for m in methods]

    x = np.arange(len(methods))
    bars = ax.bar(x, values, yerr=stds, capsize=5, color=colors, alpha=0.8)

    # Highlight best
    if lower_is_better:
        best_idx = np.argmin(values)
    else:
        best_idx = np.argmax(values)

    bars[best_idx].set_edgecolor('black')
    bars[best_idx].set_linewidth(2)

    ax.set_xticks(x)
    ax.set_xticklabels(methods, rotation=45, ha='right')
    ax.set_ylabel(ylabel or metric)
    ax.set_title(title or f'{metric} Comparison')

    if save_path:
        save_figure(fig, save_path)

    return fig


def plot_coverage_vs_size(
    client_coverage: Dict[int, float],
    client_sizes: Dict[int, int],
    method_name: str = "Method",
    target_coverage: float = 0.90,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Scatter plot of coverage vs client calibration set size.

    Args:
        client_coverage: Dict mapping client_id -> coverage
        client_sizes: Dict mapping client_id -> size
        method_name: Method name for title
        target_coverage: Target coverage level
        save_path: Optional path to save figure

    Returns:
        Matplotlib figure
    """
    setup_plot_style()

    fig, ax = plt.subplots(figsize=(8, 6))

    clients = list(client_coverage.keys())
    coverages = [client_coverage[c] for c in clients]
    sizes = [client_sizes[c] for c in clients]

    ax.scatter(sizes, coverages, alpha=0.6, s=50, c=get_method_color(method_name))

    # Target line
    ax.axhline(y=target_coverage, color='k', linestyle='--',
               linewidth=1, label=f'Target ({target_coverage:.0%})')

    # Regression line
    z = np.polyfit(sizes, coverages, 1)
    p = np.poly1d(z)
    x_line = np.linspace(min(sizes), max(sizes), 100)
    ax.plot(x_line, p(x_line), 'r--', alpha=0.5, label='Trend')

    ax.set_xlabel('Calibration Set Size')
    ax.set_ylabel('Coverage')
    ax.set_title(f'{method_name}: Coverage vs Client Size')
    ax.legend()

    if save_path:
        save_figure(fig, save_path)

    return fig


def plot_robustness_panel(
    robustness_results: Dict[str, Dict],
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Create 4-panel robustness figure.

    Expected structure:
    robustness_results = {
        'heterogeneity': {'x': [...], 'methods': {method: {'y': [...], 'yerr': [...]}}},
        'participation': {...},
        'imbalance': {...},
        'sketch_budget': {...},
    }

    Args:
        robustness_results: Robustness experiment results
        save_path: Optional path to save figure

    Returns:
        Matplotlib figure
    """
    setup_plot_style()

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes = axes.flatten()

    subplot_configs = [
        ('heterogeneity', 'Dirichlet α', 'Quantile Error', False),
        ('participation', 'Participation Rate', 'Quantile Error', False),
        ('imbalance', 'Gini Coefficient', 'Coverage Error', False),
        ('sketch_budget', 'Number of Quantiles', 'ECE', False),
    ]

    for ax, (key, xlabel, ylabel, log_x) in zip(axes, subplot_configs):
        if key not in robustness_results:
            ax.set_visible(False)
            continue

        data = robustness_results[key]
        x = data['x']

        for method, method_data in data.get('methods', {}).items():
            y = method_data['y']
            yerr = method_data.get('yerr', None)
            color = get_method_color(method)
            marker = get_method_marker(method)

            if yerr is not None:
                ax.errorbar(x, y, yerr=yerr, color=color, marker=marker,
                            label=method, capsize=3, linewidth=1.5, markersize=6)
            else:
                ax.plot(x, y, color=color, marker=marker, label=method,
                        linewidth=1.5, markersize=6)

        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.legend(loc='best')

        if log_x:
            ax.set_xscale('log')

    plt.tight_layout()

    if save_path:
        save_figure(fig, save_path)

    return fig


def plot_privacy_utility(
    privacy_results: Dict[float, Dict[str, float]],
    metrics: List[str] = ['coverage_error', 'ece', 'set_size'],
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Plot privacy-utility tradeoff curves.

    Args:
        privacy_results: Dict mapping epsilon -> metrics dict
        metrics: Metrics to plot
        save_path: Optional path to save figure

    Returns:
        Matplotlib figure
    """
    setup_plot_style()

    fig, axes = plt.subplots(1, len(metrics), figsize=(4 * len(metrics), 4))
    if len(metrics) == 1:
        axes = [axes]

    epsilons = sorted(privacy_results.keys())
    x = np.arange(len(epsilons))
    x_labels = [str(e) if e != float('inf') else '∞' for e in epsilons]

    for ax, metric in zip(axes, metrics):
        values = [privacy_results[e].get(metric, 0) for e in epsilons]
        errors = [privacy_results[e].get(f'{metric}_std', 0) for e in epsilons]

        ax.errorbar(x, values, yerr=errors, marker='o', capsize=5,
                    linewidth=2, markersize=8, color='#1f77b4')

        ax.set_xticks(x)
        ax.set_xticklabels(x_labels)
        ax.set_xlabel('Privacy Parameter (ε)')
        ax.set_ylabel(metric.replace('_', ' ').title())
        ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        save_figure(fig, save_path)

    return fig


def create_results_table_plot(
    results: Dict[str, Dict[str, float]],
    metrics: List[str],
    title: str = "Results Summary",
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Create a table visualization of results.

    Args:
        results: Dict mapping method -> metrics dict
        metrics: List of metrics to include
        title: Table title
        save_path: Optional path to save figure

    Returns:
        Matplotlib figure
    """
    setup_plot_style()

    methods = list(results.keys())
    n_methods = len(methods)
    n_metrics = len(metrics)

    fig, ax = plt.subplots(figsize=(2 + n_metrics * 2, 1 + n_methods * 0.5))

    # Build table data
    cell_text = []
    for method in methods:
        row = []
        for metric in metrics:
            val = results[method].get(metric, 0)
            std = results[method].get(f'{metric}_std', 0)
            if std > 0:
                row.append(f"{val:.2f}±{std:.2f}")
            else:
                row.append(f"{val:.2f}")
        cell_text.append(row)

    # Create table
    table = ax.table(
        cellText=cell_text,
        rowLabels=methods,
        colLabels=metrics,
        cellLoc='center',
        loc='center',
    )

    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.2, 1.5)

    ax.axis('off')
    ax.set_title(title, fontsize=12, fontweight='bold')

    if save_path:
        save_figure(fig, save_path)

    return fig
