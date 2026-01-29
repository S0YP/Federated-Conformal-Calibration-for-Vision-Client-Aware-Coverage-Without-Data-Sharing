"""Fairness analysis for federated calibration."""

import argparse
from pathlib import Path
from typing import Dict, List, Optional, Any
import yaml
import numpy as np
import torch

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from data import get_dataset, FederatedDataset, create_federated_splits
from data.datasets import get_dataset_config
from models import get_model
from models.utils import get_device, load_checkpoint
from calibration.fairness_metrics import (
    compute_fairness_metrics,
    compute_fairness_score,
    compare_fairness_across_methods,
    stratify_by_client_size,
    stratify_by_label_skew,
)
from experiments.evaluate import evaluate_all_methods
from utils.seeding import set_all_seeds
from utils.stats import compute_statistics, paired_t_test


def analyze_fairness(
    results: Dict[str, Dict[str, Any]],
    client_metadata: Dict[int, Dict[str, Any]],
    target_coverage: float = 0.90,
) -> Dict[str, Any]:
    """
    Perform comprehensive fairness analysis.

    Args:
        results: Results from evaluate_all_methods
        client_metadata: Metadata for each client
        target_coverage: Target coverage level

    Returns:
        Fairness analysis results
    """
    analysis = {
        'overall': {},
        'stratified_by_size': {},
        'stratified_by_skew': {},
        'comparison': {},
    }

    # Extract per-client coverage for each method
    method_coverages = {}
    for method, res in results.items():
        if 'per_client' in res:
            method_coverages[method] = {
                cid: data['coverage']
                for cid, data in res['per_client'].items()
            }

    # Overall fairness comparison
    analysis['comparison'] = compare_fairness_across_methods(
        method_coverages,
        target_coverage,
    )

    # Stratified analysis by client size
    client_sizes = {cid: meta['cal_size'] for cid, meta in client_metadata.items()}

    for method, res in results.items():
        if 'per_client' not in res:
            continue

        per_client_metrics = {
            cid: {'coverage': data['coverage'], 'set_size': data.get('set_size', 0)}
            for cid, data in res['per_client'].items()
        }

        analysis['stratified_by_size'][method] = stratify_by_client_size(
            per_client_metrics,
            client_sizes,
            num_quantiles=4,
        )

    # Stratified analysis by label skew
    client_skews = {cid: meta.get('label_skew', 0) for cid, meta in client_metadata.items()}

    for method, res in results.items():
        if 'per_client' not in res:
            continue

        per_client_metrics = {
            cid: {'coverage': data['coverage']}
            for cid, data in res['per_client'].items()
        }

        analysis['stratified_by_skew'][method] = stratify_by_label_skew(
            per_client_metrics,
            client_skews,
        )

    return analysis


def print_fairness_report(analysis: Dict[str, Any]):
    """Print formatted fairness analysis report."""
    print("\n" + "=" * 80)
    print("FAIRNESS ANALYSIS REPORT")
    print("=" * 80)

    # Overall comparison
    print("\n--- Overall Fairness Metrics ---")
    header = f"{'Method':<18} {'Worst Gap':<12} {'Equity':<10} {'Dispersion':<12} {'Score':<10}"
    print(header)
    print("-" * 70)

    for method, metrics in analysis['comparison'].items():
        line = (
            f"{method:<18} "
            f"{metrics['worst_case_gap']*100:>8.2f}%   "
            f"{metrics['equity_ratio']:>8.3f}   "
            f"{metrics['dispersion']*100:>8.2f}%   "
            f"{metrics['fairness_score']:>8.1f}"
        )
        print(line)

    # Stratified by size
    print("\n--- Coverage by Client Size Quartile ---")
    for method, stratified in analysis['stratified_by_size'].items():
        print(f"\n{method}:")
        for size_group, metrics in stratified.items():
            if 'coverage' in metrics:
                cov = metrics['coverage']
                print(f"  {size_group}: {cov['mean']*100:.1f}% ± {cov['std']*100:.1f}% (n={cov['n_clients']})")

    print("=" * 80)


def main():
    """Main entry point for fairness analysis."""
    parser = argparse.ArgumentParser(description='Fairness Analysis')
    parser.add_argument('--config', type=str, default='configs/default.yaml')
    parser.add_argument('--model-path', type=str, required=True)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--output', type=str, default='./results/fairness')

    args = parser.parse_args()

    # Load config
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)

    # Setup
    device = get_device(config.get('hardware', {}).get('device', 'auto'))
    set_all_seeds(args.seed)

    # Create federated data
    dataset = get_dataset(config['dataset'], train=True, download=True)
    client_splits = create_federated_splits(
        dataset=dataset,
        num_clients=config['num_clients'],
        alpha=config['dirichlet_alpha'],
        seed=args.seed,
    )
    fed_dataset = FederatedDataset(dataset, client_splits, batch_size=config['federated']['batch_size'])

    # Get client metadata
    client_metadata = {}
    for cid in range(fed_dataset.num_clients):
        client_metadata[cid] = fed_dataset.get_client_metadata(cid)

    # Load model
    dataset_config = get_dataset_config(config['dataset'])
    model = get_model(config['model']['backbone'], num_classes=dataset_config['num_classes'])
    load_checkpoint(args.model_path, model, map_location=device)
    model = model.to(device)

    # Evaluate all methods
    print("Evaluating calibration methods...")
    results = evaluate_all_methods(
        model=model,
        federated_data=fed_dataset,
        device=device,
        config=config.get('calibration', {}),
    )

    # Run fairness analysis
    print("\nRunning fairness analysis...")
    analysis = analyze_fairness(
        results,
        client_metadata,
        target_coverage=config.get('calibration', {}).get('target_coverage', 0.90),
    )

    # Print report
    print_fairness_report(analysis)

    # Save results
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    import pickle
    with open(output_dir / 'fairness_analysis.pkl', 'wb') as f:
        pickle.dump(analysis, f)

    print(f"\nResults saved to {output_dir}")


if __name__ == '__main__':
    main()
