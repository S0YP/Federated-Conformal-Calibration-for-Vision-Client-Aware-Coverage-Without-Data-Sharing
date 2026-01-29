"""Evaluation pipeline for calibration experiments."""

import argparse
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple
import yaml
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from data import get_dataset, FederatedDataset, create_federated_splits
from data.datasets import get_dataset_config
from models import get_model
from models.utils import get_device, load_checkpoint
from calibration.metrics import (
    compute_ece,
    compute_nll,
    compute_coverage,
    compute_set_size,
    compute_calibration_metrics,
    compute_per_client_coverage,
    compute_reliability_diagram,
)
from calibration.baselines import (
    Uncalibrated,
    GlobalTemperatureScaling,
    PerClientTemperatureScaling,
    PerClientConformal,
    OraclePooledConformal,
    get_baseline_method,
)
from calibration.fcc import FCCCalibrator, run_fcc_calibration
from utils.logging import get_logger


def collect_predictions(
    model: torch.nn.Module,
    federated_data: FederatedDataset,
    device: torch.device,
    split: str = 'cal',
) -> Tuple[Dict[int, np.ndarray], Dict[int, np.ndarray], Dict[int, np.ndarray]]:
    """
    Collect predictions from all clients.

    Args:
        model: Trained model
        federated_data: FederatedDataset instance
        device: Computation device
        split: Data split to use ('cal', 'test')

    Returns:
        Tuple of (client_logits, client_probs, client_labels)
    """
    model.eval()

    client_logits = {}
    client_probs = {}
    client_labels = {}

    for client_id in range(federated_data.num_clients):
        loader = federated_data.get_client_loader(client_id, split=split, shuffle=False)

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

        client_logits[client_id] = np.concatenate(all_logits, axis=0)
        client_labels[client_id] = np.concatenate(all_labels, axis=0)

        # Compute probabilities
        exp_logits = np.exp(client_logits[client_id] - np.max(client_logits[client_id], axis=1, keepdims=True))
        client_probs[client_id] = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)

    return client_logits, client_probs, client_labels


def evaluate_method(
    method_name: str,
    client_logits: Dict[int, np.ndarray],
    client_probs: Dict[int, np.ndarray],
    client_labels: Dict[int, np.ndarray],
    cal_logits: Optional[Dict[int, np.ndarray]] = None,
    cal_probs: Optional[Dict[int, np.ndarray]] = None,
    cal_labels: Optional[Dict[int, np.ndarray]] = None,
    config: Optional[Dict] = None,
) -> Dict[str, Any]:
    """
    Evaluate a single calibration method.

    Args:
        method_name: Name of the method
        client_logits: Test logits per client
        client_probs: Test probabilities per client
        client_labels: Test labels per client
        cal_logits: Calibration logits per client (for fitting)
        cal_probs: Calibration probabilities per client
        cal_labels: Calibration labels per client
        config: Configuration dictionary

    Returns:
        Dictionary with evaluation results
    """
    config = config or {}
    target_coverage = config.get('target_coverage', 0.90)

    results = {
        'method': method_name,
        'global': {},
        'per_client': {},
    }

    # Pool calibration data
    if cal_probs is not None:
        pooled_cal_probs = np.concatenate(list(cal_probs.values()), axis=0)
        pooled_cal_labels = np.concatenate(list(cal_labels.values()), axis=0)
        pooled_cal_logits = np.concatenate(list(cal_logits.values()), axis=0)
    else:
        pooled_cal_probs = None
        pooled_cal_labels = None
        pooled_cal_logits = None

    # Pool test data
    pooled_test_probs = np.concatenate(list(client_probs.values()), axis=0)
    pooled_test_labels = np.concatenate(list(client_labels.values()), axis=0)
    pooled_test_logits = np.concatenate(list(client_logits.values()), axis=0)

    # Get calibrated probabilities and thresholds based on method
    calibrated_probs = {}
    thresholds = {}

    if method_name.lower() in ['uncalibrated', 'uncal']:
        method = Uncalibrated()
        for cid in client_logits:
            calibrated_probs[cid] = client_probs[cid]
            thresholds[cid] = 1 - target_coverage

    elif method_name.lower() in ['global_ts', 'temperature_scaling']:
        method = GlobalTemperatureScaling()
        if pooled_cal_logits is not None:
            method.fit(pooled_cal_logits, pooled_cal_labels)

        for cid in client_logits:
            calibrated_probs[cid] = method.calibrate(client_logits[cid])
            thresholds[cid] = 1 - target_coverage

    elif method_name.lower() in ['per_client_ts', 'local_ts']:
        method = PerClientTemperatureScaling()
        if cal_logits is not None:
            method.fit(cal_logits, cal_labels)

        for cid in client_logits:
            calibrated_probs[cid] = method.calibrate(client_logits[cid], cid)
            thresholds[cid] = 1 - target_coverage

    elif method_name.lower() in ['pcp', 'per_client_conformal']:
        method = PerClientConformal(target_coverage=target_coverage)
        if cal_probs is not None:
            method.fit(cal_probs, cal_labels)

        for cid in client_logits:
            calibrated_probs[cid] = client_probs[cid]  # PCP doesn't change probs
            thresholds[cid] = method.get_threshold(cid)

    elif method_name.lower() in ['fcc', 'federated_conformal']:
        calibrator = FCCCalibrator(config)
        if cal_probs is not None:
            calibrator.calibrate(cal_probs, cal_labels, pooled_cal_logits, pooled_cal_labels)

        temp = calibrator.get_temperature()
        for cid in client_logits:
            # Apply temperature scaling
            scaled_logits = client_logits[cid] / temp
            exp_logits = np.exp(scaled_logits - np.max(scaled_logits, axis=1, keepdims=True))
            calibrated_probs[cid] = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)
            thresholds[cid] = calibrator.get_threshold(cid)

    elif method_name.lower() in ['oracle', 'oracle_pooled']:
        method = OraclePooledConformal(target_coverage=target_coverage)
        if pooled_cal_probs is not None:
            method.fit(pooled_cal_probs, pooled_cal_labels)

        threshold = method.get_threshold()
        for cid in client_logits:
            calibrated_probs[cid] = client_probs[cid]
            thresholds[cid] = threshold

    else:
        raise ValueError(f"Unknown method: {method_name}")

    # Compute global metrics
    pooled_calibrated_probs = np.concatenate(list(calibrated_probs.values()), axis=0)

    results['global']['ece'] = compute_ece(pooled_calibrated_probs, pooled_test_labels)
    results['global']['nll'] = compute_nll(pooled_calibrated_probs, pooled_test_labels)
    results['global']['accuracy'] = (
        np.argmax(pooled_calibrated_probs, axis=1) == pooled_test_labels
    ).mean()

    # Compute per-client coverage metrics
    coverage_results = compute_per_client_coverage(
        calibrated_probs,
        client_labels,
        thresholds,
        target_coverage,
    )

    results['per_client'] = coverage_results['per_client']
    results['global']['coverage_mean'] = coverage_results['coverage_mean']
    results['global']['coverage_std'] = coverage_results['coverage_std']
    results['global']['coverage_dispersion'] = coverage_results['coverage_dispersion']
    results['global']['worst_case_gap'] = coverage_results['worst_case_gap']
    results['global']['set_size_mean'] = coverage_results['set_size_mean']

    # Compute reliability diagram data
    results['reliability_diagram'] = compute_reliability_diagram(
        pooled_calibrated_probs,
        pooled_test_labels,
    )

    return results


def evaluate_all_methods(
    model: torch.nn.Module,
    federated_data: FederatedDataset,
    device: torch.device,
    config: Optional[Dict] = None,
    methods: Optional[List[str]] = None,
    verbose: bool = True,
) -> Dict[str, Dict[str, Any]]:
    """
    Evaluate all calibration methods.

    Args:
        model: Trained model
        federated_data: FederatedDataset instance
        device: Computation device
        config: Configuration dictionary
        methods: List of methods to evaluate (default: all)
        verbose: Whether to print progress

    Returns:
        Dictionary mapping method name -> results
    """
    config = config or {}

    if methods is None:
        methods = ['Uncalibrated', 'Global_TS', 'Per_Client_TS', 'PCP', 'FCC']

    # Collect predictions
    if verbose:
        print("Collecting calibration predictions...")
    cal_logits, cal_probs, cal_labels = collect_predictions(
        model, federated_data, device, split='cal'
    )

    if verbose:
        print("Collecting test predictions...")
    test_logits, test_probs, test_labels = collect_predictions(
        model, federated_data, device, split='test'
    )

    # Evaluate each method
    all_results = {}

    for method_name in tqdm(methods, desc="Evaluating methods", disable=not verbose):
        results = evaluate_method(
            method_name=method_name,
            client_logits=test_logits,
            client_probs=test_probs,
            client_labels=test_labels,
            cal_logits=cal_logits,
            cal_probs=cal_probs,
            cal_labels=cal_labels,
            config=config,
        )
        all_results[method_name] = results

    return all_results


def print_results_table(results: Dict[str, Dict[str, Any]]):
    """Print results in table format."""
    print("\n" + "=" * 80)
    print("CALIBRATION RESULTS")
    print("=" * 80)

    header = f"{'Method':<20} {'ECE↓':<10} {'NLL↓':<10} {'Cov Mean':<10} {'Cov Std↓':<10} {'Worst↓':<10}"
    print(header)
    print("-" * 80)

    for method_name, res in results.items():
        g = res['global']
        line = (
            f"{method_name:<20} "
            f"{g['ece']:<10.2f} "
            f"{g['nll']:<10.4f} "
            f"{g['coverage_mean']*100:<10.1f} "
            f"{g['coverage_std']*100:<10.2f} "
            f"{g['worst_case_gap']*100:<10.2f}"
        )
        print(line)

    print("=" * 80)


def main():
    """Main evaluation entry point."""
    parser = argparse.ArgumentParser(description='Evaluate Calibration Methods')
    parser.add_argument(
        '--config',
        type=str,
        default='configs/default.yaml',
        help='Path to configuration file',
    )
    parser.add_argument(
        '--model-path',
        type=str,
        required=True,
        help='Path to trained model checkpoint',
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=42,
        help='Random seed',
    )
    parser.add_argument(
        '--methods',
        type=str,
        nargs='+',
        default=None,
        help='Methods to evaluate',
    )
    parser.add_argument(
        '--output',
        type=str,
        default=None,
        help='Output path for results',
    )

    args = parser.parse_args()

    # Load config
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)

    # Setup
    device = get_device(config.get('hardware', {}).get('device', 'auto'))

    # Set seed
    from utils.seeding import set_all_seeds
    set_all_seeds(args.seed)

    # Create federated data
    print("Creating federated data splits...")
    dataset = get_dataset(
        name=config['dataset'],
        data_dir=config.get('data_dir', './data'),
        train=True,
        download=True,
    )

    client_splits = create_federated_splits(
        dataset=dataset,
        num_clients=config['num_clients'],
        alpha=config['dirichlet_alpha'],
        calibration_split=config.get('calibration_split', 0.1),
        test_split=config.get('test_split', 0.2),
        seed=args.seed,
    )

    fed_dataset = FederatedDataset(
        dataset=dataset,
        client_indices=client_splits,
        batch_size=config['federated']['batch_size'],
    )

    # Load model
    print(f"Loading model from {args.model_path}...")
    dataset_config = get_dataset_config(config['dataset'])
    model = get_model(
        name=config['model']['backbone'],
        num_classes=dataset_config['num_classes'],
    )

    checkpoint = load_checkpoint(args.model_path, model, map_location=device)
    model = model.to(device)
    model.eval()

    print(f"Model accuracy from checkpoint: {checkpoint.get('metrics', {}).get('accuracy', 'N/A')}")

    # Evaluate all methods
    results = evaluate_all_methods(
        model=model,
        federated_data=fed_dataset,
        device=device,
        config=config.get('calibration', {}),
        methods=args.methods,
        verbose=True,
    )

    # Print results
    print_results_table(results)

    # Save results
    if args.output:
        import json
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # Convert numpy arrays to lists for JSON serialization
        def convert_to_serializable(obj):
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, dict):
                return {k: convert_to_serializable(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [convert_to_serializable(item) for item in obj]
            return obj

        serializable_results = convert_to_serializable(results)

        with open(output_path, 'w') as f:
            json.dump(serializable_results, f, indent=2)

        print(f"\nResults saved to {output_path}")


if __name__ == '__main__':
    main()
