"""Table generation utilities for LaTeX output."""

from typing import Dict, List, Optional, Any, Tuple
import numpy as np


def format_mean_std(
    mean: float,
    std: float,
    precision: int = 2,
    multiplier: float = 1.0,
) -> str:
    """Format as mean±std string."""
    mean_val = mean * multiplier
    std_val = std * multiplier
    return f"{mean_val:.{precision}f}±{std_val:.{precision}f}"


def add_significance_markers(
    value_str: str,
    p_value: float,
) -> str:
    """Add significance markers based on p-value."""
    if p_value < 0.001:
        return value_str + "***"
    elif p_value < 0.01:
        return value_str + "**"
    elif p_value < 0.05:
        return value_str + "*"
    return value_str


def underline_best(
    values: List[str],
    raw_values: List[float],
    lower_is_better: bool = True,
) -> List[str]:
    """Underline the best value in a list."""
    if not values:
        return values

    if lower_is_better:
        best_idx = np.argmin(raw_values)
    else:
        best_idx = np.argmax(raw_values)

    result = values.copy()
    result[best_idx] = f"\\underline{{{values[best_idx]}}}"
    return result


def bold_value(value: str) -> str:
    """Bold a value for LaTeX."""
    return f"\\textbf{{{value}}}"


def generate_latex_table(
    data: List[List[str]],
    headers: List[str],
    row_labels: Optional[List[str]] = None,
    caption: str = "",
    label: str = "",
    column_format: Optional[str] = None,
) -> str:
    """
    Generate a complete LaTeX table.

    Args:
        data: 2D list of cell values
        headers: Column headers
        row_labels: Optional row labels
        caption: Table caption
        label: Table label for referencing
        column_format: LaTeX column format (e.g., 'lcccc')

    Returns:
        LaTeX table code
    """
    n_cols = len(headers)
    if row_labels:
        n_cols += 1

    if column_format is None:
        column_format = 'l' + 'c' * (n_cols - 1)

    lines = []
    lines.append("\\begin{table}[htbp]")
    lines.append("\\centering")
    if caption:
        lines.append(f"\\caption{{{caption}}}")
    if label:
        lines.append(f"\\label{{{label}}}")
    lines.append(f"\\begin{{tabular}}{{{column_format}}}")
    lines.append("\\toprule")

    # Header row
    if row_labels:
        header_row = " & " + " & ".join(headers) + " \\\\"
    else:
        header_row = " & ".join(headers) + " \\\\"
    lines.append(header_row)
    lines.append("\\midrule")

    # Data rows
    for i, row in enumerate(data):
        if row_labels:
            row_str = row_labels[i] + " & " + " & ".join(row) + " \\\\"
        else:
            row_str = " & ".join(row) + " \\\\"
        lines.append(row_str)

    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    lines.append("\\end{table}")

    return "\n".join(lines)


def generate_table1_global_calibration(
    results: Dict[str, Dict[str, Any]],
    comparison: Optional[Dict] = None,
) -> str:
    """
    Generate Table 1: Global Calibration Metrics.

    Args:
        results: Results dictionary with aggregated metrics
        comparison: Optional statistical comparison data

    Returns:
        LaTeX table code
    """
    methods = ['Uncalibrated', 'Global_TS', 'Per_Client_TS', 'PCP', 'FCC']
    metrics = ['ece', 'nll', 'coverage_std']
    headers = ['Method', 'ECE$\\downarrow$', 'NLL$\\downarrow$', '$\\sigma_{\\text{cov}}\\downarrow$']

    data = []
    raw_values = {m: [] for m in metrics}

    for method in methods:
        if method not in results:
            continue

        row = []
        agg = results[method].get('aggregated', results[method])

        for metric in metrics:
            if metric in agg:
                mean = agg[metric].get('mean', 0)
                std = agg[metric].get('std', 0)

                if metric == 'ece':
                    val_str = format_mean_std(mean, std, precision=1)
                elif metric == 'nll':
                    val_str = format_mean_std(mean, std, precision=3)
                else:
                    val_str = format_mean_std(mean, std, precision=2, multiplier=100)

                # Add significance if available
                if comparison and method in comparison:
                    vs_baseline = comparison[method].get('vs_baseline', {})
                    if metric in vs_baseline:
                        p_val = vs_baseline[metric].get('p_value', 1.0)
                        val_str = add_significance_markers(val_str, p_val)

                row.append(val_str)
                raw_values[metric].append(mean)
            else:
                row.append('-')
                raw_values[metric].append(float('inf'))

        data.append(row)

    # Underline best values
    for i, metric in enumerate(metrics):
        col_values = [row[i] for row in data]
        col_raw = raw_values[metric]
        new_col = underline_best(col_values, col_raw, lower_is_better=True)
        for j, row in enumerate(data):
            row[i] = new_col[j]

    return generate_latex_table(
        data=data,
        headers=headers[1:],
        row_labels=methods,
        caption="Global calibration metrics across methods. Best results underlined. "
                "Significance vs Uncalibrated: $^*p<0.05$, $^{**}p<0.01$, $^{***}p<0.001$.",
        label="tab:global_calibration",
    )


def generate_table2_client_coverage(
    results: Dict[str, Dict[str, Any]],
) -> str:
    """
    Generate Table 2: Client-Conditional Coverage Metrics.

    Args:
        results: Results dictionary

    Returns:
        LaTeX table code
    """
    methods = ['Uncalibrated', 'Global_TS', 'Per_Client_TS', 'PCP', 'FCC']
    headers = ['Method', 'Abs Error', 'Dispersion', 'Worst-Case', 'Equity']

    data = []

    for method in methods:
        if method not in results:
            continue

        agg = results[method].get('aggregated', results[method])
        row = []

        # Absolute error (coverage_error_mean * 100)
        if 'coverage_error_mean' in agg:
            mean = agg['coverage_error_mean'].get('mean', 0) * 100
            std = agg['coverage_error_mean'].get('std', 0) * 100
            row.append(f"{mean:.1f}±{std:.1f}")
        else:
            row.append('-')

        # Dispersion
        if 'coverage_std' in agg:
            mean = agg['coverage_std'].get('mean', 0) * 100
            std = agg['coverage_std'].get('std', 0) * 100
            row.append(f"{mean:.2f}±{std:.2f}")
        else:
            row.append('-')

        # Worst-case gap
        if 'worst_case_gap' in agg:
            mean = agg['worst_case_gap'].get('mean', 0) * 100
            std = agg['worst_case_gap'].get('std', 0) * 100
            row.append(f"{mean:.1f}±{std:.1f}")
        else:
            row.append('-')

        # Equity ratio (if available)
        if 'equity_ratio' in agg:
            mean = agg['equity_ratio'].get('mean', 0)
            std = agg['equity_ratio'].get('std', 0)
            row.append(f"{mean:.2f}±{std:.2f}")
        else:
            row.append('-')

        data.append(row)

    return generate_latex_table(
        data=data,
        headers=headers[1:],
        row_labels=methods,
        caption="Client-conditional coverage metrics at 90\\% target. Lower is better except Equity (higher is better).",
        label="tab:client_coverage",
    )


def generate_table3_set_efficiency(
    results: Dict[str, Dict[str, Any]],
) -> str:
    """
    Generate Table 3: Prediction Set Efficiency.

    Args:
        results: Results dictionary

    Returns:
        LaTeX table code
    """
    methods = ['Uncalibrated', 'Global_TS', 'Per_Client_TS', 'PCP', 'FCC']
    headers = ['Method', 'Set Size', 'Empty\\%', 'RC-AUC']

    data = []

    for method in methods:
        if method not in results:
            continue

        agg = results[method].get('aggregated', results[method])
        row = []

        # Set size
        if 'set_size_mean' in agg:
            mean = agg['set_size_mean'].get('mean', 0)
            std = agg['set_size_mean'].get('std', 0)
            row.append(f"{mean:.2f}±{std:.2f}")
        else:
            row.append('-')

        # Empty rate
        if 'empty_rate' in agg:
            mean = agg['empty_rate'].get('mean', 0) * 100
            std = agg['empty_rate'].get('std', 0) * 100
            row.append(f"{mean:.1f}±{std:.1f}")
        else:
            row.append('-')

        # RC-AUC
        if 'rc_auc' in agg:
            mean = agg['rc_auc'].get('mean', 0)
            std = agg['rc_auc'].get('std', 0)
            row.append(f"{mean:.3f}±{std:.3f}")
        else:
            row.append('-')

        data.append(row)

    return generate_latex_table(
        data=data,
        headers=headers[1:],
        row_labels=methods,
        caption="Prediction set efficiency at matched 90\\% coverage.",
        label="tab:set_efficiency",
    )


def generate_ablation_table(
    ablation_results: Dict[str, Dict[str, Any]],
) -> str:
    """
    Generate ablation study table.

    Args:
        ablation_results: Results from ablation experiments

    Returns:
        LaTeX table code
    """
    headers = ['Parameter', 'Value', 'ECE', 'Cov. Error', 'Set Size']
    data = []

    param_order = ['blend_lambda', 'trim_kappa', 'num_quantiles', 'cushion_beta', 'epsilon']
    param_labels = {
        'blend_lambda': '$\\lambda$',
        'trim_kappa': '$\\kappa$',
        'num_quantiles': '$|T|$',
        'cushion_beta': '$\\beta$',
        'epsilon': '$\\epsilon$',
    }

    for param in param_order:
        if param not in ablation_results:
            continue

        for value, metrics in ablation_results[param].items():
            row = [
                param_labels.get(param, param),
                str(value),
                f"{metrics.get('ece', {}).get('mean', 0):.1f}",
                f"{metrics.get('coverage_error', {}).get('mean', 0)*100:.2f}",
                f"{metrics.get('set_size', {}).get('mean', 0):.2f}",
            ]
            data.append(row)

    return generate_latex_table(
        data=data,
        headers=headers,
        caption="Ablation study on FCC hyperparameters (CIFAR-100, $\\alpha=0.3$).",
        label="tab:ablation",
        column_format='llccc',
    )


def save_tables_to_file(
    tables: Dict[str, str],
    output_path: str,
):
    """
    Save all tables to a single file.

    Args:
        tables: Dict mapping table name -> LaTeX code
        output_path: Output file path
    """
    with open(output_path, 'w') as f:
        f.write("% Auto-generated LaTeX tables\n")
        f.write("% Requires: booktabs package\n\n")

        for name, latex in tables.items():
            f.write(f"% === {name} ===\n")
            f.write(latex)
            f.write("\n\n")
