"""Robustness analysis experiments."""

import argparse
from pathlib import Path
from typing import Dict, List, Optional, Any
import yaml
import numpy as np
import torch
from tqdm import tqdm

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from data import get_dataset, FederatedDataset, create_federated_splits
from data.datasets import get_dataset_config
from data.partitioning import compute_heterogeneity_metrics
from models import get_model
from models.utils import get_device, load_checkpoint
from calibration.fcc import FCCCalibrator, ServerFCC
from calibration.metrics import compute_per_client_coverage, compute_ece
from utils.seeding import set_all_seeds
from utils.stats import compute_statistics


def sweep_dirichlet_alpha(
    model: torch.nn.Module,
    base_dataset,
    device: torch.device,
    alpha_values: List[float],
    config: Dict,
    seeds: List[int],
    verbose: bool = True,
) -> Dict[float, Dict[str, Any]]:
    """
    Sweep over heterogeneity levels (Dirichlet alpha).

    Args:
        model: Trained model
        base_dataset: Base dataset
        device: Computation device
        alpha_values: Alpha values to test
        config: Configuration
        seeds: Random seeds
        verbose: Whether to print progress

    Returns:
        Results for each alpha value
    """
    results = {}
    target_coverage = config.get('target_coverage', 0.90)

    for alpha in tqdm(alpha_values, desc="Alpha sweep", disable=not verbose):
        alpha_results = []

        for seed in seeds:
            set_all_seeds(seed)

            # Create federated splits with this alpha
            client_splits = create_federated_splits(
                dataset=base_dataset,
                num_clients=config.get('num_clients', 50),
                alpha=alpha,
                seed=seed,
            )

            fed_data = FederatedDataset(
                base_dataset,
                client_splits,
                batch_size=config.get('batch_size', 128),
            )

            # Collect predictions
            client_probs, client_labels = _collect_predictions(
                model, fed_data, device, split='cal'
            )
            test_probs, test_labels = _collect_predictions(
                model, fed_data, device, split='test'
            )

            # Run FCC
            calibrator = FCCCalibrator(config)
            card = calibrator.calibrate(client_probs, client_labels)

            # Evaluate
            coverage_results = compute_per_client_coverage(
                test_probs, test_labels,
                card['client_thresholds'],
                target_coverage,
            )

            # Compute quantile fusion error (compare to pooled)
            pooled_probs = np.concatenate(list(client_probs.values()), axis=0)
            pooled_labels = np.concatenate(list(client_labels.values()), axis=0)
            n = len(pooled_labels)
            true_probs = pooled_probs[np.arange(n), pooled_labels]
            pooled_scores = 1 - true_probs
            true_quantile = np.quantile(pooled_scores, target_coverage)

            fused_quantile = calibrator.server_fcc._interpolate_quantile(
                card['fused_quantiles'], target_coverage
            )
            fusion_error = abs(fused_quantile - true_quantile)

            alpha_results.append({
                'coverage_error': coverage_results['coverage_error_mean'],
                'fusion_error': fusion_error,
                'worst_case_gap': coverage_results['worst_case_gap'],
            })

        results[alpha] = {
            'coverage_error': compute_statistics([r['coverage_error'] for r in alpha_results]),
            'fusion_error': compute_statistics([r['fusion_error'] for r in alpha_results]),
            'worst_case_gap': compute_statistics([r['worst_case_gap'] for r in alpha_results]),
        }

    return results


def sweep_participation_rate(
    model: torch.nn.Module,
    fed_data: FederatedDataset,
    device: torch.device,
    participation_rates: List[float],
    config: Dict,
    seeds: List[int],
    verbose: bool = True,
) -> Dict[float, Dict[str, Any]]:
    """
    Sweep over client participation rates.

    Args:
        model: Trained model
        fed_data: Federated dataset
        device: Computation device
        participation_rates: Rates to test
        config: Configuration
        seeds: Random seeds
        verbose: Whether to print progress

    Returns:
        Results for each participation rate
    """
    results = {}
    target_coverage = config.get('target_coverage', 0.90)

    # Collect all predictions once
    all_client_probs, all_client_labels = _collect_predictions(
        model, fed_data, device, split='cal'
    )
    test_probs, test_labels = _collect_predictions(
        model, fed_data, device, split='test'
    )

    for rate in tqdm(participation_rates, desc="Participation sweep", disable=not verbose):
        rate_results = []

        for seed in seeds:
            set_all_seeds(seed)

            # Sample participating clients
            num_clients = len(all_client_probs)
            num_participating = max(1, int(num_clients * rate))
            participating = np.random.choice(
                num_clients, num_participating, replace=False
            )

            # Filter to participating clients
            client_probs = {cid: all_client_probs[cid] for cid in participating}
            client_labels = {cid: all_client_labels[cid] for cid in participating}

            # Run FCC with partial participation
            calibrator = FCCCalibrator(config)
            card = calibrator.calibrate(client_probs, client_labels)

            # Evaluate on ALL clients (including non-participating)
            # Non-participating clients use global threshold
            global_threshold = np.mean(list(card['client_thresholds'].values()))
            all_thresholds = {}
            for cid in range(num_clients):
                if cid in card['client_thresholds']:
                    all_thresholds[cid] = card['client_thresholds'][cid]
                else:
                    all_thresholds[cid] = global_threshold

            coverage_results = compute_per_client_coverage(
                test_probs, test_labels,
                all_thresholds,
                target_coverage,
            )

            rate_results.append({
                'coverage_error': coverage_results['coverage_error_mean'],
                'worst_case_gap': coverage_results['worst_case_gap'],
            })

        results[rate] = {
            'coverage_error': compute_statistics([r['coverage_error'] for r in rate_results]),
            'worst_case_gap': compute_statistics([r['worst_case_gap'] for r in rate_results]),
        }

    return results


def sweep_sketch_budget(
    model: torch.nn.Module,
    fed_data: FederatedDataset,
    device: torch.device,
    num_quantiles_list: List[int],
    config: Dict,
    seeds: List[int],
    verbose: bool = True,
) -> Dict[int, Dict[str, Any]]:
    """
    Sweep over quantile sketch budget.

    Args:
        model: Trained model
        fed_data: Federated dataset
        device: Computation device
        num_quantiles_list: Number of quantiles to test
        config: Configuration
        seeds: Random seeds
        verbose: Whether to print progress

    Returns:
        Results for each sketch budget
    """
    results = {}
    target_coverage = config.get('target_coverage', 0.90)

    # Collect predictions
    client_probs, client_labels = _collect_predictions(
        model, fed_data, device, split='cal'
    )
    test_probs, test_labels = _collect_predictions(
        model, fed_data, device, split='test'
    )

    for num_q in tqdm(num_quantiles_list, desc="Sketch budget sweep", disable=not verbose):
        nq_results = []

        for seed in seeds:
            set_all_seeds(seed)

            # Create quantile grid with this many quantiles
            quantile_grid = np.linspace(0.5, 0.99, num_q).tolist()

            # Update config
            fcc_config = config.copy()
            fcc_config['quantile_grid'] = quantile_grid

            # Run FCC
            calibrator = FCCCalibrator(fcc_config)
            card = calibrator.calibrate(client_probs, client_labels)

            # Evaluate
            coverage_results = compute_per_client_coverage(
                test_probs, test_labels,
                card['client_thresholds'],
                target_coverage,
            )

            # Compute ECE
            pooled_test_probs = np.concatenate(list(test_probs.values()), axis=0)
            pooled_test_labels = np.concatenate(list(test_labels.values()), axis=0)
            ece = compute_ece(pooled_test_probs, pooled_test_labels)

            # Communication cost (4 bytes per float)
            comm_bytes = num_q * 4 + 4  # quantiles + n_samples

            nq_results.append({
                'coverage_error': coverage_results['coverage_error_mean'],
                'ece': ece,
                'set_size': coverage_results['set_size_mean'],
                'communication_bytes': comm_bytes,
            })

        results[num_q] = {
            'coverage_error': compute_statistics([r['coverage_error'] for r in nq_results]),
            'ece': compute_statistics([r['ece'] for r in nq_results]),
            'set_size': compute_statistics([r['set_size'] for r in nq_results]),
            'communication_bytes': comm_bytes,
        }

    return results


def _collect_predictions(
    model: torch.nn.Module,
    fed_data: FederatedDataset,
    device: torch.device,
    split: str = 'cal',
) -> tuple:
    """Helper to collect predictions from all clients."""
    model.eval()
    client_probs = {}
    client_labels = {}

    for cid in range(fed_data.num_clients):
        loader = fed_data.get_client_loader(cid, split=split, shuffle=False)

        all_logits = []
        all_labels = []

        with torch.no_grad():
            for batch in loader:
                if len(batch) == 2:
                    inputs, targets = batch
                else:
                    inputs, targets, _ = batch

                inputs = inputs.to(device)
                logits = model(inputs)
                all_logits.append(logits.cpu().numpy())
                all_labels.append(targets.numpy())

        logits_np = np.concatenate(all_logits, axis=0)
        client_labels[cid] = np.concatenate(all_labels, axis=0)

        exp_logits = np.exp(logits_np - np.max(logits_np, axis=1, keepdims=True))
        client_probs[cid] = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)

    return client_probs, client_labels


def main():
    """Main entry point for robustness experiments."""
    parser = argparse.ArgumentParser(description='Robustness Experiments')
    parser.add_argument('--config', type=str, default='configs/default.yaml')
    parser.add_argument('--model-path', type=str, required=True)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--num-seeds', type=int, default=5)
    parser.add_argument('--output', type=str, default='./results/robustness')
    parser.add_argument('--experiment', type=str, default='all',
                        choices=['all', 'alpha', 'participation', 'sketch'])

    args = parser.parse_args()

    # Load config
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)

    # Setup
    device = get_device(config.get('hardware', {}).get('device', 'auto'))
    set_all_seeds(args.seed)
    seeds = list(range(args.seed, args.seed + args.num_seeds))

    # Load data and model
    dataset = get_dataset(config['dataset'], train=True, download=True)
    dataset_config = get_dataset_config(config['dataset'])
    model = get_model(config['model']['backbone'], num_classes=dataset_config['num_classes'])
    load_checkpoint(args.model_path, model, map_location=device)
    model = model.to(device)

    results = {}
    cal_config = config.get('calibration', {})

    # Run experiments
    if args.experiment in ['all', 'alpha']:
        print("\n--- Heterogeneity Sweep (Dirichlet α) ---")
        results['heterogeneity'] = sweep_dirichlet_alpha(
            model, dataset, device,
            alpha_values=[0.05, 0.1, 0.3, 0.5, 1.0],
            config=cal_config,
            seeds=seeds,
        )

    if args.experiment in ['all', 'participation']:
        print("\n--- Participation Rate Sweep ---")
        client_splits = create_federated_splits(
            dataset, num_clients=config['num_clients'],
            alpha=config['dirichlet_alpha'], seed=args.seed,
        )
        fed_data = FederatedDataset(dataset, client_splits, batch_size=config['federated']['batch_size'])

        results['participation'] = sweep_participation_rate(
            model, fed_data, device,
            participation_rates=[0.1, 0.2, 0.3, 0.5, 0.8, 1.0],
            config=cal_config,
            seeds=seeds,
        )

    if args.experiment in ['all', 'sketch']:
        print("\n--- Sketch Budget Sweep ---")
        if 'participation' not in results:
            client_splits = create_federated_splits(
                dataset, num_clients=config['num_clients'],
                alpha=config['dirichlet_alpha'], seed=args.seed,
            )
            fed_data = FederatedDataset(dataset, client_splits, batch_size=config['federated']['batch_size'])

        results['sketch_budget'] = sweep_sketch_budget(
            model, fed_data, device,
            num_quantiles_list=[3, 5, 7, 11, 15, 21],
            config=cal_config,
            seeds=seeds,
        )

    # Save results
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    import pickle
    with open(output_dir / 'robustness_results.pkl', 'wb') as f:
        pickle.dump(results, f)

    print(f"\nResults saved to {output_dir}")


if __name__ == '__main__':
    main()
