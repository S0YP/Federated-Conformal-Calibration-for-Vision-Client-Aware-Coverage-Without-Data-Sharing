"""Federated training script."""

import argparse
from pathlib import Path
from typing import Dict, Optional, Any
import yaml
import torch
from tqdm import tqdm

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from data import get_dataset, FederatedDataset, create_federated_splits
from models import get_model
from models.utils import get_device, save_checkpoint, load_checkpoint
from federated.client import FederatedClient, FederatedClientManager
from federated.server import FederatedServer
from utils.logging import ExperimentLogger, get_logger
from utils.seeding import set_all_seeds, ensure_reproducibility


def load_config(config_path: str) -> Dict:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def create_federated_data(config: Dict, seed: int) -> FederatedDataset:
    """
    Create federated dataset with partitioning.

    Args:
        config: Configuration dictionary
        seed: Random seed

    Returns:
        FederatedDataset instance
    """
    # Load base dataset
    dataset = get_dataset(
        name=config['dataset'],
        data_dir=config.get('data_dir', './data'),
        train=True,
        download=True,
    )

    # Create federated splits
    client_splits = create_federated_splits(
        dataset=dataset,
        num_clients=config['num_clients'],
        alpha=config['dirichlet_alpha'],
        calibration_split=config.get('calibration_split', 0.1),
        test_split=config.get('test_split', 0.2),
        gini=config.get('client_size_gini', 0.0),
        seed=seed,
    )

    # Create FederatedDataset
    fed_dataset = FederatedDataset(
        dataset=dataset,
        client_indices=client_splits,
        batch_size=config['federated']['batch_size'],
        num_workers=config.get('hardware', {}).get('num_workers', 4),
    )

    return fed_dataset


def train_federated(
    config: Dict,
    seed: int,
    resume_path: Optional[str] = None,
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    Run federated training.

    Args:
        config: Configuration dictionary
        seed: Random seed
        resume_path: Path to checkpoint for resuming
        verbose: Whether to print progress

    Returns:
        Dictionary with training results
    """
    # Set seed
    set_all_seeds(seed)
    ensure_reproducibility()

    # Setup device
    device = get_device(config.get('hardware', {}).get('device', 'auto'))

    # Setup logging
    save_dir = Path(config['experiment']['save_dir']) / f"seed_{seed}"
    logger = ExperimentLogger(
        log_dir=str(save_dir),
        experiment_name=f"{config['dataset']}_{config['model']['backbone']}",
        config=config,
        use_tensorboard=config.get('logging', {}).get('use_tensorboard', True),
        use_wandb=config.get('logging', {}).get('use_wandb', False),
    )

    logger.info(f"Starting federated training with seed {seed}")
    logger.info(f"Device: {device}")

    # Create federated data
    logger.info("Creating federated data splits...")
    fed_dataset = create_federated_data(config, seed)
    logger.info(f"Created {fed_dataset.num_clients} clients")

    # Get number of classes
    from data.datasets import get_dataset_config
    dataset_config = get_dataset_config(config['dataset'])
    num_classes = dataset_config['num_classes']

    # Create model
    logger.info(f"Creating model: {config['model']['backbone']}")
    model = get_model(
        name=config['model']['backbone'],
        num_classes=num_classes,
        pretrained=config['model'].get('pretrained', False),
    )

    # Create server
    server = FederatedServer(
        model=model,
        num_clients=config['num_clients'],
        participation_rate=config['federated']['participation_rate'],
        device=device,
        config=config['federated'],
    )

    # Create client manager
    client_manager = FederatedClientManager(
        federated_dataset=fed_dataset,
        model=model,
        device=device,
        config={
            'local_epochs': config['federated']['local_epochs'],
            'lr': config['optimizer']['lr'],
            'momentum': config['optimizer'].get('momentum', 0.9),
            'weight_decay': config['optimizer'].get('weight_decay', 5e-4),
            'optimizer': config['optimizer'].get('name', 'sgd'),
        },
    )

    # Resume from checkpoint if provided
    start_round = 0
    if resume_path:
        logger.info(f"Resuming from checkpoint: {resume_path}")
        checkpoint = server.load_checkpoint(resume_path)
        start_round = checkpoint['round']

    # Get pooled test loader for global evaluation
    test_loader = fed_dataset.get_pooled_loader(split='test')

    # Training loop
    num_rounds = config['federated']['rounds']
    eval_interval = config['federated'].get('eval_interval', 10)
    checkpoint_interval = config['experiment'].get('checkpoint_interval', 50)

    logger.info(f"Starting training for {num_rounds} rounds")

    pbar = tqdm(range(start_round, num_rounds), desc="Training", disable=not verbose)

    for round_num in pbar:
        # Select participating clients
        participating_clients = server.select_clients()

        # Broadcast global model to participants
        global_weights = server.get_global_weights()

        # Local training
        client_weights = {}
        client_metrics = {}
        client_sizes = {}

        for client_id in participating_clients:
            client = client_manager.get_client(client_id)

            # Update client model
            client.set_weights(global_weights)

            # Local training
            metrics = client.train_local(verbose=False)

            # Collect weights and metrics
            client_weights[client_id] = client.get_weights()
            client_metrics[client_id] = metrics
            client_sizes[client_id] = client.get_data_size('train')

        # Aggregate updates
        server.update_global_model(
            client_weights=client_weights,
            client_sizes=client_sizes,
            aggregation='fedavg',
        )

        # Evaluate periodically
        if (round_num + 1) % eval_interval == 0 or round_num == num_rounds - 1:
            global_metrics = server.evaluate_global(test_loader)
            server.step(participating_clients, client_metrics, global_metrics)
            logger.log_round(round_num + 1, global_metrics, client_metrics)

            pbar.set_postfix({
                'acc': f"{global_metrics['accuracy']:.4f}",
                'loss': f"{global_metrics['loss']:.4f}",
            })

        # Save checkpoint
        if (round_num + 1) % checkpoint_interval == 0:
            checkpoint_path = save_dir / f"checkpoint_round_{round_num + 1}.pt"
            server.save_checkpoint(str(checkpoint_path))
            logger.info(f"Saved checkpoint: {checkpoint_path}")

    # Final evaluation
    logger.info("Running final evaluation...")
    final_metrics = server.evaluate_global(test_loader)

    # Restore best model
    server.restore_best_model()
    best_metrics = server.evaluate_global(test_loader)

    # Save final model
    final_model_path = save_dir / "final_model.pt"
    save_checkpoint(
        model=server.global_model,
        optimizer=None,
        scheduler=None,
        epoch=num_rounds,
        metrics=final_metrics,
        path=str(final_model_path),
    )
    logger.info(f"Saved final model: {final_model_path}")

    # Save best model
    best_model_path = save_dir / "best_model.pt"
    if server.best_model_state:
        torch.save({
            'model_state_dict': server.best_model_state,
            'accuracy': server.best_accuracy,
        }, best_model_path)
        logger.info(f"Saved best model: {best_model_path}")

    # Compile results
    results = {
        'seed': seed,
        'final_accuracy': final_metrics['accuracy'],
        'final_loss': final_metrics['loss'],
        'best_accuracy': best_metrics['accuracy'],
        'history': server.history,
        'model_path': str(final_model_path),
        'best_model_path': str(best_model_path),
    }

    logger.finish(results)

    return results


def main():
    """Main entry point for training."""
    parser = argparse.ArgumentParser(description='Federated Training')
    parser.add_argument(
        '--config',
        type=str,
        default='configs/default.yaml',
        help='Path to configuration file',
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=42,
        help='Random seed',
    )
    parser.add_argument(
        '--resume',
        type=str,
        default=None,
        help='Path to checkpoint to resume from',
    )
    parser.add_argument(
        '--quiet',
        action='store_true',
        help='Disable progress bar',
    )

    args = parser.parse_args()

    # Load config
    config = load_config(args.config)

    # Run training
    results = train_federated(
        config=config,
        seed=args.seed,
        resume_path=args.resume,
        verbose=not args.quiet,
    )

    print(f"\nTraining complete!")
    print(f"Final accuracy: {results['final_accuracy']:.4f}")
    print(f"Best accuracy: {results['best_accuracy']:.4f}")


if __name__ == '__main__':
    main()
