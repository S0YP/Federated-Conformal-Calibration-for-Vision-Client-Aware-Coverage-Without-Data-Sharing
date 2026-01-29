"""Figure generation utilities for publication-quality plots."""

from typing import Dict, List, Optional, Any, Tuple
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')

from .plotting import (
    setup_plot_style, save_figure, get_method_color, get_method_marker,
    METHOD_COLORS, METHOD_MARKERS
)


def plot_figure2_reliability_curves(
    reliability_data: Dict[str, Dict[str, np.ndarray]],
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Generate Figure 2: Reliability curves.

    3 subplots: (a) Global, (b) Client A (skewed), (c) Client B (shifted)

    Args:
        reliability_data: Dict with 'global', 'client_a', 'client_b' keys
        save_path: Optional path to save figure

    Returns:
        Matplotlib figure
    """
    setup_plot_style()

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))

    subplot_titles = ['(a) Global', '(b) Client A (label-skewed)', '(c) Client B (domain-shifted)']
    subplot_keys = ['global', 'client_a', 'client_b']

    for ax, title, key in zip(axes, subplot_titles, subplot_keys):
        if key not in reliability_data:
            ax.set_visible(False)
            continue

        data = reliability_data[key]

        # Perfect calibration line
        ax.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Perfect')

        # Plot each method
        for method in ['Pre-FCC', 'Post-FCC']:
            if method not in data:
                continue

            method_data = data[method]
            bins = method_data.get('bin_centers', np.linspace(0.05, 0.95, 15))
            acc = method_data.get('bin_accuracies', bins)
            acc_std = method_data.get('bin_accuracies_std', None)

            color = '#d62728' if method == 'Pre-FCC' else '#1f77b4'
            ax.plot(bins, acc, 'o-', color=color, label=method, markersize=5, linewidth=1.5)

            if acc_std is not None:
                ax.fill_between(bins, acc - acc_std, acc + acc_std, alpha=0.2, color=color)

        ax.set_xlabel('Confidence')
        ax.set_ylabel('Accuracy')
        ax.set_title(title)
        ax.legend(loc='upper left', fontsize=8)
        ax.set_xlim([0, 1])
        ax.set_ylim([0, 1])
        ax.set_aspect('equal')

    plt.tight_layout()

    if save_path:
        save_figure(fig, save_path)

    return fig


def plot_figure3_client_coverage(
    coverage_data: Dict[str, Dict[int, float]],
    target_coverage: float = 0.90,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Generate Figure 3: Client-conditional coverage.

    Args:
        coverage_data: Dict mapping method -> (client_id -> coverage)
        target_coverage: Target coverage level
        save_path: Optional path to save figure

    Returns:
        Matplotlib figure
    """
    setup_plot_style()

    fig, ax = plt.subplots(figsize=(10, 5))

    methods = list(coverage_data.keys())
    n_clients = len(next(iter(coverage_data.values())))

    # Sort clients by first method's coverage
    first_method = methods[0]
    client_order = sorted(
        coverage_data[first_method].keys(),
        key=lambda c: coverage_data[first_method][c]
    )

    x = np.arange(n_clients)
    width = 0.8 / len(methods)

    for i, method in enumerate(methods):
        coverages = [coverage_data[method][c] for c in client_order]
        offset = (i - len(methods) / 2 + 0.5) * width

        color = get_method_color(method)
        ax.bar(x + offset, coverages, width, label=method, color=color, alpha=0.8)

    # Target line
    ax.axhline(y=target_coverage, color='k', linestyle='--', linewidth=1.5,
               label=f'Target ({target_coverage:.0%})')

    # Target band
    ax.axhspan(target_coverage - 0.05, target_coverage + 0.05,
               alpha=0.1, color='green')

    ax.set_xlabel('Clients (sorted by coverage)')
    ax.set_ylabel('Coverage')
    ax.set_title('Client-Conditional Coverage at 90% Target')
    ax.legend(loc='upper left', ncol=2, fontsize=8)
    ax.set_ylim([0.5, 1.05])

    # Reduce x-tick density
    if n_clients > 20:
        ax.set_xticks(x[::5])
        ax.set_xticklabels([str(i) for i in range(0, n_clients, 5)])

    plt.tight_layout()

    if save_path:
        save_figure(fig, save_path)

    return fig


def plot_figure4_set_size(
    set_size_data: Dict[str, Dict[str, float]],
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Generate Figure 4: Prediction set size comparison.

    Args:
        set_size_data: Dict mapping method -> {'mean': float, 'std': float}
        save_path: Optional path to save figure

    Returns:
        Matplotlib figure
    """
    setup_plot_style()

    fig, ax = plt.subplots(figsize=(8, 5))

    methods = list(set_size_data.keys())
    means = [set_size_data[m]['mean'] for m in methods]
    stds = [set_size_data[m].get('std', 0) for m in methods]
    colors = [get_method_color(m) for m in methods]

    x = np.arange(len(methods))
    bars = ax.bar(x, means, yerr=stds, capsize=5, color=colors, alpha=0.8)

    # Highlight best (smallest)
    best_idx = np.argmin(means)
    bars[best_idx].set_edgecolor('black')
    bars[best_idx].set_linewidth(2)

    # Add reduction annotation
    baseline_idx = methods.index('Uncalibrated') if 'Uncalibrated' in methods else 0
    baseline = means[baseline_idx]

    for i, (m, mean) in enumerate(zip(methods, means)):
        if i != baseline_idx and baseline > 0:
            reduction = (baseline - mean) / baseline * 100
            if reduction > 0:
                ax.annotate(f'-{reduction:.0f}%', xy=(i, mean + stds[i] + 0.05),
                            ha='center', fontsize=8, color='green')

    ax.set_xticks(x)
    ax.set_xticklabels(methods, rotation=45, ha='right')
    ax.set_ylabel('Average Prediction Set Size')
    ax.set_title('Prediction Set Size at Equal (90%) Coverage')

    plt.tight_layout()

    if save_path:
        save_figure(fig, save_path)

    return fig


def plot_figure6_robustness(
    robustness_results: Dict[str, Dict[str, Any]],
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Generate Figure 6: 4-panel robustness analysis.

    Args:
        robustness_results: Results from robustness experiments
        save_path: Optional path to save figure

    Returns:
        Matplotlib figure
    """
    setup_plot_style()

    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    axes = axes.flatten()

    # (a) Heterogeneity (alpha)
    ax = axes[0]
    if 'heterogeneity' in robustness_results:
        data = robustness_results['heterogeneity']
        alphas = sorted(data.keys())
        errors = [data[a]['fusion_error']['mean'] for a in alphas]
        error_stds = [data[a]['fusion_error']['std'] for a in alphas]

        ax.errorbar(alphas, errors, yerr=error_stds, marker='o', capsize=4,
                    linewidth=1.5, markersize=6, color='#1f77b4', label='FQF')
        ax.set_xlabel('Dirichlet α')
        ax.set_ylabel('Quantile Fusion Error')
        ax.set_title('(a) Robustness to Heterogeneity')
        ax.legend()

    # (b) Participation rate
    ax = axes[1]
    if 'participation' in robustness_results:
        data = robustness_results['participation']
        rates = sorted(data.keys())
        errors = [data[r]['coverage_error']['mean'] for r in rates]
        error_stds = [data[r]['coverage_error']['std'] for r in rates]

        ax.errorbar(rates, errors, yerr=error_stds, marker='s', capsize=4,
                    linewidth=1.5, markersize=6, color='#ff7f0e', label='FCC')
        ax.set_xlabel('Participation Rate')
        ax.set_ylabel('Coverage Error')
        ax.set_title('(b) Robustness to Partial Participation')
        ax.legend()

    # (c) Size imbalance (placeholder - uses sketch budget data)
    ax = axes[2]
    ax.text(0.5, 0.5, 'Size Imbalance\n(Not yet implemented)',
            ha='center', va='center', transform=ax.transAxes)
    ax.set_title('(c) Robustness to Size Imbalance')

    # (d) Sketch budget
    ax = axes[3]
    if 'sketch_budget' in robustness_results:
        data = robustness_results['sketch_budget']
        budgets = sorted(data.keys())
        ece_vals = [data[b]['ece']['mean'] for b in budgets]
        ece_stds = [data[b]['ece']['std'] for b in budgets]

        ax.errorbar(budgets, ece_vals, yerr=ece_stds, marker='D', capsize=4,
                    linewidth=1.5, markersize=6, color='#2ca02c', label='ECE')

        # Mark recommended point
        rec_idx = budgets.index(11) if 11 in budgets else len(budgets) // 2
        ax.axvline(x=budgets[rec_idx], color='gray', linestyle='--', alpha=0.5)
        ax.annotate('Recommended', xy=(budgets[rec_idx], ece_vals[rec_idx]),
                    xytext=(budgets[rec_idx] + 2, ece_vals[rec_idx] + 1),
                    fontsize=8, arrowprops=dict(arrowstyle='->', color='gray'))

        ax.set_xlabel('Number of Quantiles')
        ax.set_ylabel('ECE')
        ax.set_title('(d) Effect of Sketch Budget')
        ax.legend()

    plt.tight_layout()

    if save_path:
        save_figure(fig, save_path)

    return fig


def plot_privacy_utility_curves(
    privacy_results: Dict[float, Dict[str, Any]],
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Generate privacy-utility tradeoff curves.

    Args:
        privacy_results: Results from privacy experiments
        save_path: Optional path to save figure

    Returns:
        Matplotlib figure
    """
    setup_plot_style()

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))

    epsilons = sorted([e for e in privacy_results.keys() if e != float('inf')])
    eps_labels = [str(e) for e in epsilons]

    # Add infinity
    if float('inf') in privacy_results:
        epsilons.append(float('inf'))
        eps_labels.append('∞')

    x = np.arange(len(epsilons))

    metrics = [
        ('coverage_error', 'Coverage Error', axes[0]),
        ('ece', 'ECE', axes[1]),
        ('set_size', 'Set Size', axes[2]),
    ]

    for metric, ylabel, ax in metrics:
        values = [privacy_results[e][metric]['mean'] for e in epsilons]
        stds = [privacy_results[e][metric]['std'] for e in epsilons]

        ax.errorbar(x, values, yerr=stds, marker='o', capsize=4,
                    linewidth=2, markersize=8, color='#1f77b4')

        ax.set_xticks(x)
        ax.set_xticklabels(eps_labels)
        ax.set_xlabel('Privacy Parameter (ε)')
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.3)

    axes[0].set_title('Privacy-Utility Tradeoff')

    plt.tight_layout()

    if save_path:
        save_figure(fig, save_path)

    return fig


def generate_all_figures(
    results_dir: str,
    output_dir: str,
    verbose: bool = True,
):
    """
    Generate all paper figures from results.

    Args:
        results_dir: Directory containing result files
        output_dir: Directory to save figures
        verbose: Whether to print progress
    """
    import pickle

    results_dir = Path(results_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load results
    if verbose:
        print("Loading results...")

    # Try to load various result files
    results = {}

    files_to_load = [
        'aggregated_results.pkl',
        'robustness_results.pkl',
        'privacy_results.pkl',
        'fairness_analysis.pkl',
    ]

    for fname in files_to_load:
        fpath = results_dir / fname
        if fpath.exists():
            with open(fpath, 'rb') as f:
                results[fname.replace('.pkl', '')] = pickle.load(f)
            if verbose:
                print(f"  Loaded {fname}")

    # Generate figures
    if verbose:
        print("\nGenerating figures...")

    # Figure 6: Robustness
    if 'robustness_results' in results:
        if verbose:
            print("  Figure 6: Robustness analysis")
        plot_figure6_robustness(
            results['robustness_results'],
            save_path=str(output_dir / 'figure6_robustness'),
        )

    # Privacy curves
    if 'privacy_results' in results and 'results' in results['privacy_results']:
        if verbose:
            print("  Privacy-utility curves")
        plot_privacy_utility_curves(
            results['privacy_results']['results'],
            save_path=str(output_dir / 'privacy_utility'),
        )

    if verbose:
        print(f"\nFigures saved to {output_dir}")
