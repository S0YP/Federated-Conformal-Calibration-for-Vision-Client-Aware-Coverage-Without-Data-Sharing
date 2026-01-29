"""Privacy experiments - varying epsilon for LDP."""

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
from models import get_model
from models.utils import get_device, load_checkpoint
from calibration.fcc import FCCCalibrator
from calibration.metrics import (
    compute_ece, compute_coverage, compute_set_size,
    compute_per_client_coverage
)
from utils.seeding import set_all_seeds
from utils.stats import compute_statistics


def run_privacy_sweep(
    model: torch.nn.Module,
    federated_data: FederatedDataset,
    device: torch.device,
    epsilon_values: List[float],
    base_config: Dict,
    seeds: List[int],
    verbose: bool = True,
) -> Dict[float, Dict[str, Any]]:
    """
    Run FCC calibration with varying privacy parameters.

    Args:
        model: Trained model
        federated_data: FederatedDataset instance
        device: Computation device
        epsilon_values: List of epsilon values to test
        base_config: Base calibration configuration
        seeds: Random seeds for multiple runs
        verbose: Whether to print progress

    Returns:
        Dictionary mapping epsilon -> results
    """
    model.eval()

    # Collect predictions once (doesn't depend on epsilon)
    client_probs = {}
    client_labels = {}
    client_logits = {}

    if verbose:
        print("Collecting client predictions...")

    for client_id in range(federated_data.num_clients):
        cal_loader = federated_data.get_client_loader(client_id, split='cal', shuffle=False)
        test_loader = federated_data.get_client_loader(client_id, split='test', shuffle=False)

        # Calibration data
        all_logits = []
        all_labels = []

        with torch.no_grad():
            for batch in cal_loader:
                if len(batch) == 2:
                    inputs, targets = batch
                else:
                    inputs, targets, _ = batch

                inputs = inputs.to(device)
                logits = model(inputs)
                all_logits.append(logits.cpu().numpy())
                all_labels.append(targets.numpy())

        client_logits[client_id] = np.concatenate(all_logits, axis=0)
        client_labels[client_id] = np.concatenate(all_labels, axis=0)

        # Compute probabilities
        logits_np = client_logits[client_id]
        exp_logits = np.exp(logits_np - np.max(logits_np, axis=1, keepdims=True))
        client_probs[client_id] = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)

    # Collect test predictions
    test_probs = {}
    test_labels = {}

    for client_id in range(federated_data.num_clients):
        test_loader = federated_data.get_client_loader(client_id, split='test', shuffle=False)

        all_logits = []
        all_labels = []

        with torch.no_grad():
            for batch in test_loader:
                if len(batch) == 2:
                    inputs, targets = batch
                else:
                    inputs, targets, _ = batch

                inputs = inputs.to(device)
                logits = model(inputs)
                all_logits.append(logits.cpu().numpy())
                all_labels.append(targets.numpy())

        logits_np = np.concatenate(all_logits, axis=0)
        test_labels[client_id] = np.concatenate(all_labels, axis=0)

        exp_logits = np.exp(logits_np - np.max(logits_np, axis=1, keepdims=True))
        test_probs[client_id] = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)

    # Run for each epsilon
    results = {}
    target_coverage = base_config.get('target_coverage', 0.90)

    for epsilon in tqdm(epsilon_values, desc="Epsilon values", disable=not verbose):
        epsilon_results = []

        for seed in seeds:
            set_all_seeds(seed)

            # Configure FCC with this epsilon
            config = base_config.copy()
            config['epsilon'] = epsilon
            config['enable_ldp'] = (epsilon != float('inf'))

            # Run FCC calibration
            calibrator = FCCCalibrator(config)
            card = calibrator.calibrate(client_probs, client_labels)

            # Evaluate on test data
            coverage_results = compute_per_client_coverage(
                test_probs,
                test_labels,
                card['client_thresholds'],
                target_coverage,
            )

            # Compute global ECE with temperature scaling
            temp = card['temperature']
            pooled_test_logits = np.concatenate(list(client_logits.values()), axis=0)
            pooled_test_labels = np.concatenate(list(client_labels.values()), axis=0)

            scaled_logits = pooled_test_logits / temp
            exp_logits = np.exp(scaled_logits - np.max(scaled_logits, axis=1, keepdims=True))
            scaled_probs = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)

            ece = compute_ece(scaled_probs, pooled_test_labels)

            epsilon_results.append({
                'coverage_mean': coverage_results['coverage_mean'],
                'coverage_std': coverage_results['coverage_std'],
                'coverage_error': coverage_results['coverage_error_mean'],
                'worst_case_gap': coverage_results['worst_case_gap'],
                'set_size': coverage_results['set_size_mean'],
                'ece': ece,
                'temperature': temp,
            })

        # Aggregate across seeds
        results[epsilon] = {
            'coverage_error': compute_statistics([r['coverage_error'] for r in epsilon_results]),
            'coverage_mean': compute_statistics([r['coverage_mean'] for r in epsilon_results]),
            'coverage_std': compute_statistics([r['coverage_std'] for r in epsilon_results]),
            'worst_case_gap': compute_statistics([r['worst_case_gap'] for r in epsilon_results]),
            'set_size': compute_statistics([r['set_size'] for r in epsilon_results]),
            'ece': compute_statistics([r['ece'] for r in epsilon_results]),
            'raw_results': epsilon_results,
        }

        if verbose:
            print(f"  ε={epsilon}: Coverage Error={results[epsilon]['coverage_error']['mean']*100:.2f}%, "
                  f"ECE={results[epsilon]['ece']['mean']:.2f}")

    return results


def analyze_privacy_utility_tradeoff(
    results: Dict[float, Dict[str, Any]],
    acceptable_coverage_error: float = 0.01,
) -> Dict[str, Any]:
    """
    Analyze privacy-utility tradeoff to find acceptable epsilon.

    Args:
        results: Results from run_privacy_sweep
        acceptable_coverage_error: Maximum acceptable coverage error

    Returns:
        Analysis results
    """
    epsilons = sorted([e for e in results.keys() if e != float('inf')])

    # Find minimum epsilon with acceptable utility
    min_acceptable_epsilon = None
    for eps in epsilons:
        cov_error = results[eps]['coverage_error']['mean']
        if cov_error <= acceptable_coverage_error:
            min_acceptable_epsilon = eps
            break

    # Compare to non-private baseline
    if float('inf') in results:
        baseline = results[float('inf')]
        baseline_error = baseline['coverage_error']['mean']
    else:
        baseline_error = None

    analysis = {
        'epsilons': epsilons,
        'min_acceptable_epsilon': min_acceptable_epsilon,
        'baseline_coverage_error': baseline_error,
        'acceptable_threshold': acceptable_coverage_error,
        'summary': [],
    }

    for eps in epsilons + [float('inf')]:
        if eps in results:
            analysis['summary'].append({
                'epsilon': eps,
                'coverage_error': results[eps]['coverage_error']['mean'],
                'ece': results[eps]['ece']['mean'],
                'set_size': results[eps]['set_size']['mean'],
            })

    return analysis


def main():
    """Main entry point for privacy experiments."""
    parser = argparse.ArgumentParser(description='Privacy Experiments')
    parser.add_argument('--config', type=str, default='configs/default.yaml')
    parser.add_argument('--model-path', type=str, required=True)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--num-seeds', type=int, default=5)
    parser.add_argument('--output', type=str, default='./results/privacy')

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

    # Load model
    dataset_config = get_dataset_config(config['dataset'])
    model = get_model(config['model']['backbone'], num_classes=dataset_config['num_classes'])
    load_checkpoint(args.model_path, model, map_location=device)
    model = model.to(device)

    # Run privacy sweep
    epsilon_values = [0.5, 1.0, 2.0, 4.0, 8.0, float('inf')]
    seeds = list(range(args.seed, args.seed + args.num_seeds))

    results = run_privacy_sweep(
        model=model,
        federated_data=fed_dataset,
        device=device,
        epsilon_values=epsilon_values,
        base_config=config.get('calibration', {}),
        seeds=seeds,
    )

    # Analyze
    analysis = analyze_privacy_utility_tradeoff(results)

    # Save results
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    import pickle
    with open(output_dir / 'privacy_results.pkl', 'wb') as f:
        pickle.dump({'results': results, 'analysis': analysis}, f)

    print("\nPrivacy-Utility Analysis:")
    print(f"  Minimum acceptable ε: {analysis['min_acceptable_epsilon']}")
    print(f"  Baseline (non-private) error: {analysis['baseline_coverage_error']*100:.2f}%")


if __name__ == '__main__':
    main()
