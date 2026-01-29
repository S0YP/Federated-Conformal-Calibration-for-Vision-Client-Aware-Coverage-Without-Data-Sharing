"""Calibration experiment runner."""

import argparse
from pathlib import Path
from typing import Dict, Optional, Any
import yaml
import torch

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from data import get_dataset, FederatedDataset, create_federated_splits
from data.datasets import get_dataset_config
from models import get_model
from models.utils import get_device, load_checkpoint
from calibration.fcc import run_fcc_calibration, FCCCalibrator
from calibration.baselines import (
    Uncalibrated, GlobalTemperatureScaling,
    PerClientTemperatureScaling, PerClientConformal
)
from calibration.metrics import compute_per_client_coverage, compute_ece
from utils.seeding import set_all_seeds
from utils.logging import get_logger


def run_calibration(
    model: torch.nn.Module,
    federated_data: FederatedDataset,
    device: torch.device,
    config: Dict,
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    Run calibration using FCC and baseline methods.

    Args:
        model: Trained model
        federated_data: FederatedDataset instance
        device: Computation device
        config: Calibration configuration
        verbose: Whether to print progress

    Returns:
        Dictionary with calibration results
    """
    model.eval()

    target_coverage = config.get('target_coverage', 0.90)

    # Collect predictions from all clients
    if verbose:
        print("Collecting client predictions...")

    client_logits = {}
    client_probs = {}
    client_labels = {}

    for client_id in range(federated_data.num_clients):
        cal_loader = federated_data.get_client_loader(client_id, split='cal', shuffle=False)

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

                all_logits.append(logits.cpu())
                all_labels.append(targets)

        client_logits[client_id] = torch.cat(all_logits, dim=0).numpy()
        client_labels[client_id] = torch.cat(all_labels, dim=0).numpy()

        # Compute probabilities (softmax)
        import numpy as np
        logits_np = client_logits[client_id]
        exp_logits = np.exp(logits_np - np.max(logits_np, axis=1, keepdims=True))
        client_probs[client_id] = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)

    results = {}

    # 1. FCC Calibration
    if verbose:
        print("\nRunning FCC calibration...")

    calibrator = FCCCalibrator(config)
    fcc_card = calibrator.calibrate(client_probs, client_labels)

    results['FCC'] = {
        'calibration_card': fcc_card,
        'thresholds': fcc_card['client_thresholds'],
        'temperature': fcc_card['temperature'],
    }

    if verbose:
        print(f"  Temperature: {fcc_card['temperature']:.3f}")
        print(f"  Thresholds range: [{min(fcc_card['client_thresholds'].values()):.3f}, "
              f"{max(fcc_card['client_thresholds'].values()):.3f}]")

    # 2. Global Temperature Scaling
    if verbose:
        print("\nRunning Global TS calibration...")

    import numpy as np
    pooled_logits = np.concatenate(list(client_logits.values()), axis=0)
    pooled_labels = np.concatenate(list(client_labels.values()), axis=0)

    global_ts = GlobalTemperatureScaling()
    global_ts.fit(pooled_logits, pooled_labels)

    results['Global_TS'] = {
        'temperature': global_ts.temperature,
        'thresholds': {cid: 1 - target_coverage for cid in client_logits.keys()},
    }

    if verbose:
        print(f"  Temperature: {global_ts.temperature:.3f}")

    # 3. Per-Client Temperature Scaling
    if verbose:
        print("\nRunning Per-Client TS calibration...")

    per_client_ts = PerClientTemperatureScaling()
    per_client_ts.fit(client_logits, client_labels)

    results['Per_Client_TS'] = {
        'temperatures': per_client_ts.temperatures,
        'thresholds': {cid: 1 - target_coverage for cid in client_logits.keys()},
    }

    if verbose:
        temps = list(per_client_ts.temperatures.values())
        print(f"  Temperature range: [{min(temps):.3f}, {max(temps):.3f}]")

    # 4. Per-Client Conformal (PCP)
    if verbose:
        print("\nRunning PCP calibration...")

    pcp = PerClientConformal(target_coverage=target_coverage)
    pcp.fit(client_probs, client_labels)

    results['PCP'] = {
        'thresholds': pcp.thresholds,
    }

    if verbose:
        thresholds = list(pcp.thresholds.values())
        print(f"  Threshold range: [{min(thresholds):.3f}, {max(thresholds):.3f}]")

    # 5. Uncalibrated baseline
    results['Uncalibrated'] = {
        'thresholds': {cid: 1 - target_coverage for cid in client_logits.keys()},
    }

    return results


def main():
    """Main calibration entry point."""
    parser = argparse.ArgumentParser(description='Run Calibration')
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
        '--output',
        type=str,
        default=None,
        help='Output path for calibration results',
    )

    args = parser.parse_args()

    # Load config
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)

    # Setup
    set_all_seeds(args.seed)
    device = get_device(config.get('hardware', {}).get('device', 'auto'))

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

    load_checkpoint(args.model_path, model, map_location=device)
    model = model.to(device)

    # Run calibration
    results = run_calibration(
        model=model,
        federated_data=fed_dataset,
        device=device,
        config=config.get('calibration', {}),
        verbose=True,
    )

    # Save results
    if args.output:
        import json
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # Convert to serializable format
        def convert(obj):
            if isinstance(obj, dict):
                return {str(k): convert(v) for k, v in obj.items()}
            elif isinstance(obj, (list, tuple)):
                return [convert(v) for v in obj]
            elif hasattr(obj, 'tolist'):
                return obj.tolist()
            return obj

        with open(output_path, 'w') as f:
            json.dump(convert(results), f, indent=2)

        print(f"\nCalibration results saved to {output_path}")

    print("\nCalibration complete!")


if __name__ == '__main__':
    main()
