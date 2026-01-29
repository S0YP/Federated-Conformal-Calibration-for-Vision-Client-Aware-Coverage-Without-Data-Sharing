"""Multi-seed experiment runner."""

import argparse
import json
import pickle
from pathlib import Path
from typing import Dict, List, Optional, Any
from datetime import datetime
import yaml
from tqdm import tqdm

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from utils.seeding import set_all_seeds, get_seed_list
from utils.logging import ExperimentLogger, get_logger
from utils.stats import aggregate_results, compare_methods


def run_single_experiment(
    config: Dict,
    seed: int,
    output_dir: Path,
    skip_training: bool = False,
) -> Dict[str, Any]:
    """
    Run a complete experiment for one seed.

    Args:
        config: Configuration dictionary
        seed: Random seed
        output_dir: Output directory
        skip_training: Whether to skip training (use existing model)

    Returns:
        Results dictionary
    """
    import torch
    from data import get_dataset, FederatedDataset, create_federated_splits
    from data.datasets import get_dataset_config
    from models import get_model
    from models.utils import get_device, save_checkpoint, load_checkpoint
    from experiments.train import train_federated
    from experiments.evaluate import evaluate_all_methods, collect_predictions

    # Set seed
    set_all_seeds(seed)

    # Setup
    device = get_device(config.get('hardware', {}).get('device', 'auto'))
    seed_dir = output_dir / f"seed_{seed}"
    seed_dir.mkdir(parents=True, exist_ok=True)

    # Create/load federated data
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
        gini=config.get('client_size_gini', 0.0),
        seed=seed,
    )

    fed_dataset = FederatedDataset(
        dataset=dataset,
        client_indices=client_splits,
        batch_size=config['federated']['batch_size'],
    )

    # Get model
    dataset_config = get_dataset_config(config['dataset'])
    model = get_model(
        name=config['model']['backbone'],
        num_classes=dataset_config['num_classes'],
    )

    # Train or load model
    model_path = seed_dir / "best_model.pt"

    if skip_training and model_path.exists():
        print(f"  Loading existing model from {model_path}")
        checkpoint = load_checkpoint(str(model_path), model, map_location=device)
    else:
        print(f"  Training model (seed={seed})...")
        train_results = train_federated(
            config=config,
            seed=seed,
            verbose=False,
        )
        # Reload best model
        checkpoint = load_checkpoint(str(model_path), model, map_location=device)

    model = model.to(device)
    model.eval()

    # Evaluate all calibration methods
    print(f"  Evaluating calibration methods...")
    calibration_config = config.get('calibration', {})
    calibration_config['target_coverage'] = calibration_config.get('target_coverage', 0.90)

    methods = ['Uncalibrated', 'Global_TS', 'Per_Client_TS', 'PCP', 'FCC']

    results = evaluate_all_methods(
        model=model,
        federated_data=fed_dataset,
        device=device,
        config=calibration_config,
        methods=methods,
        verbose=False,
    )

    # Add metadata
    results['_metadata'] = {
        'seed': seed,
        'dataset': config['dataset'],
        'model': config['model']['backbone'],
        'num_clients': config['num_clients'],
        'alpha': config['dirichlet_alpha'],
        'timestamp': datetime.now().isoformat(),
    }

    # Save results
    results_path = seed_dir / "calibration_results.json"
    with open(results_path, 'w') as f:
        # Convert numpy arrays to lists for JSON
        def convert(obj):
            if isinstance(obj, dict):
                return {k: convert(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [convert(v) for v in obj]
            elif hasattr(obj, 'tolist'):
                return obj.tolist()
            return obj

        json.dump(convert(results), f, indent=2)

    # Also save as pickle for full fidelity
    pickle_path = seed_dir / "calibration_results.pkl"
    with open(pickle_path, 'wb') as f:
        pickle.dump(results, f)

    return results


def run_multi_seed_experiments(
    config: Dict,
    seeds: List[int],
    output_dir: Path,
    parallel: bool = False,
    skip_training: bool = False,
    resume: bool = False,
) -> Dict[str, Any]:
    """
    Run experiments with multiple seeds.

    Args:
        config: Configuration dictionary
        seeds: List of random seeds
        output_dir: Output directory
        parallel: Whether to run in parallel (not implemented yet)
        skip_training: Whether to skip training
        resume: Whether to resume from existing results

    Returns:
        Aggregated results
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Collect results
    all_results = {}
    completed_seeds = []

    # Check for existing results if resuming
    if resume:
        for seed in seeds:
            results_path = output_dir / f"seed_{seed}" / "calibration_results.pkl"
            if results_path.exists():
                print(f"Loading existing results for seed {seed}")
                with open(results_path, 'rb') as f:
                    all_results[seed] = pickle.load(f)
                completed_seeds.append(seed)

    # Run remaining seeds
    remaining_seeds = [s for s in seeds if s not in completed_seeds]

    print(f"\nRunning experiments for {len(remaining_seeds)} seeds...")
    print(f"Already completed: {len(completed_seeds)} seeds")

    for seed in tqdm(remaining_seeds, desc="Seeds"):
        print(f"\n--- Seed {seed} ---")
        results = run_single_experiment(
            config=config,
            seed=seed,
            output_dir=output_dir,
            skip_training=skip_training,
        )
        all_results[seed] = results

        # Save checkpoint
        checkpoint_path = output_dir / "checkpoint.pkl"
        with open(checkpoint_path, 'wb') as f:
            pickle.dump({
                'completed_seeds': list(all_results.keys()),
                'config': config,
            }, f)

    # Aggregate results
    print("\nAggregating results...")

    # Organize by method
    results_by_method = {}
    for method in ['Uncalibrated', 'Global_TS', 'Per_Client_TS', 'PCP', 'FCC']:
        results_by_method[method] = [
            all_results[seed][method] for seed in seeds
            if seed in all_results and method in all_results[seed]
        ]

    # Statistical comparison
    comparison = compare_methods(
        results_by_method,
        baseline='Uncalibrated',
        metrics=['ece', 'nll', 'coverage_mean', 'coverage_std', 'worst_case_gap'],
    )

    # Save aggregated results
    aggregated = {
        'config': config,
        'seeds': seeds,
        'comparison': comparison,
        'per_seed_results': all_results,
    }

    agg_path = output_dir / "aggregated_results.pkl"
    with open(agg_path, 'wb') as f:
        pickle.dump(aggregated, f)

    # Print summary
    print_summary(comparison)

    return aggregated


def print_summary(comparison: Dict[str, Dict]):
    """Print summary of results."""
    print("\n" + "=" * 90)
    print("AGGREGATED RESULTS (Mean ± Std across seeds)")
    print("=" * 90)

    header = f"{'Method':<18} {'ECE↓':<12} {'NLL↓':<12} {'Cov Mean':<12} {'Cov Std↓':<12} {'Worst↓':<12}"
    print(header)
    print("-" * 90)

    for method, data in comparison.items():
        agg = data['aggregated']
        ece = agg.get('ece', {})
        nll = agg.get('nll', {})
        cov = agg.get('coverage_mean', {})
        cov_std = agg.get('coverage_std', {})
        worst = agg.get('worst_case_gap', {})

        line = (
            f"{method:<18} "
            f"{ece.get('mean', 0):.2f}±{ece.get('std', 0):.2f}  "
            f"{nll.get('mean', 0):.3f}±{nll.get('std', 0):.3f}  "
            f"{cov.get('mean', 0)*100:.1f}±{cov.get('std', 0)*100:.1f}  "
            f"{cov_std.get('mean', 0)*100:.2f}±{cov_std.get('std', 0)*100:.2f}  "
            f"{worst.get('mean', 0)*100:.2f}±{worst.get('std', 0)*100:.2f}"
        )
        print(line)

    print("=" * 90)


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description='Run Multi-Seed Experiments')
    parser.add_argument(
        '--config',
        type=str,
        default='configs/default.yaml',
        help='Path to configuration file',
    )
    parser.add_argument(
        '--seeds',
        type=int,
        default=5,
        help='Number of seeds to run',
    )
    parser.add_argument(
        '--seed-list',
        type=int,
        nargs='+',
        default=None,
        help='Specific seeds to use',
    )
    parser.add_argument(
        '--output',
        type=str,
        default='./results',
        help='Output directory',
    )
    parser.add_argument(
        '--parallel',
        action='store_true',
        help='Run in parallel (experimental)',
    )
    parser.add_argument(
        '--skip-training',
        action='store_true',
        help='Skip training, use existing models',
    )
    parser.add_argument(
        '--resume',
        action='store_true',
        help='Resume from existing results',
    )

    args = parser.parse_args()

    # Load config
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)

    # Get seeds
    if args.seed_list:
        seeds = args.seed_list
    else:
        seeds = get_seed_list(args.seeds)

    print(f"Configuration: {args.config}")
    print(f"Seeds: {seeds}")
    print(f"Output: {args.output}")

    # Run experiments
    results = run_multi_seed_experiments(
        config=config,
        seeds=seeds,
        output_dir=Path(args.output),
        parallel=args.parallel,
        skip_training=args.skip_training,
        resume=args.resume,
    )

    print(f"\nResults saved to {args.output}")


if __name__ == '__main__':
    main()
