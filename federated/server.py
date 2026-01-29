"""Federated learning server implementation."""

from typing import Dict, List, Optional, Tuple, Any
import copy
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .aggregation import fedavg_aggregate, weighted_aggregate


class FederatedServer:
    """
    Federated learning server.

    Coordinates training across clients, aggregates updates, and evaluates global model.
    """

    def __init__(
        self,
        model: nn.Module,
        num_clients: int,
        participation_rate: float = 0.5,
        device: torch.device = torch.device('cpu'),
        config: Optional[Dict] = None,
    ):
        """
        Initialize federated server.

        Args:
            model: Global model
            num_clients: Total number of clients
            participation_rate: Fraction of clients to sample each round
            device: Device for global model
            config: Server configuration
        """
        self.global_model = model
        self.num_clients = num_clients
        self.participation_rate = participation_rate
        self.device = device
        self.config = config or {}

        # Move model to device
        self.global_model.to(self.device)

        # Training state
        self.current_round = 0
        self.best_accuracy = 0.0
        self.best_model_state = None

        # History tracking
        self.history = {
            'rounds': [],
            'global_accuracy': [],
            'global_loss': [],
            'participating_clients': [],
        }

        # Client participation tracking (for debiasing)
        self.participation_counts = np.zeros(num_clients)

    def select_clients(
        self,
        num_clients: Optional[int] = None,
        seed: Optional[int] = None,
    ) -> List[int]:
        """
        Randomly select clients for current round.

        Args:
            num_clients: Number of clients to select (default: based on participation_rate)
            seed: Random seed for selection

        Returns:
            List of selected client IDs
        """
        if num_clients is None:
            num_clients = max(1, int(self.num_clients * self.participation_rate))

        if seed is not None:
            np.random.seed(seed)

        selected = np.random.choice(
            self.num_clients,
            size=min(num_clients, self.num_clients),
            replace=False,
        ).tolist()

        # Update participation counts
        for cid in selected:
            self.participation_counts[cid] += 1

        return selected

    def get_global_weights(self) -> Dict[str, torch.Tensor]:
        """Get current global model weights."""
        return copy.deepcopy(self.global_model.state_dict())

    def set_global_weights(self, state_dict: Dict[str, torch.Tensor]):
        """Set global model weights."""
        self.global_model.load_state_dict(state_dict)

    def aggregate_weights(
        self,
        client_weights: Dict[int, Dict[str, torch.Tensor]],
        client_sizes: Optional[Dict[int, int]] = None,
        aggregation: str = 'fedavg',
    ) -> Dict[str, torch.Tensor]:
        """
        Aggregate client model updates.

        Args:
            client_weights: Dictionary mapping client_id -> state_dict
            client_sizes: Dictionary mapping client_id -> data size (for weighting)
            aggregation: Aggregation method ('fedavg', 'simple_avg')

        Returns:
            Aggregated state dictionary
        """
        if not client_weights:
            return self.get_global_weights()

        client_ids = list(client_weights.keys())
        weights_list = [client_weights[cid] for cid in client_ids]

        if aggregation == 'fedavg' and client_sizes is not None:
            # Weight by data size
            sizes = [client_sizes.get(cid, 1) for cid in client_ids]
            aggregated = weighted_aggregate(weights_list, sizes)
        else:
            # Simple average
            aggregated = fedavg_aggregate(weights_list)

        return aggregated

    def update_global_model(
        self,
        client_weights: Dict[int, Dict[str, torch.Tensor]],
        client_sizes: Optional[Dict[int, int]] = None,
        aggregation: str = 'fedavg',
    ):
        """
        Aggregate client updates and update global model.

        Args:
            client_weights: Client model weights
            client_sizes: Client data sizes
            aggregation: Aggregation method
        """
        aggregated = self.aggregate_weights(
            client_weights,
            client_sizes,
            aggregation,
        )
        self.set_global_weights(aggregated)

    @torch.no_grad()
    def evaluate_global(
        self,
        test_loader: DataLoader,
    ) -> Dict[str, float]:
        """
        Evaluate global model on test data.

        Args:
            test_loader: DataLoader for test data

        Returns:
            Dictionary with evaluation metrics
        """
        self.global_model.eval()
        criterion = nn.CrossEntropyLoss()

        total_loss = 0.0
        total_correct = 0
        total_samples = 0

        for batch in test_loader:
            if len(batch) == 2:
                inputs, targets = batch
            elif len(batch) == 3:
                inputs, targets, _ = batch
            else:
                raise ValueError(f"Unexpected batch format")

            inputs = inputs.to(self.device)
            targets = targets.to(self.device)

            outputs = self.global_model(inputs)
            loss = criterion(outputs, targets)

            total_loss += loss.item() * inputs.size(0)
            _, predicted = outputs.max(1)
            total_correct += predicted.eq(targets).sum().item()
            total_samples += inputs.size(0)

        accuracy = total_correct / max(total_samples, 1)
        avg_loss = total_loss / max(total_samples, 1)

        # Track best model
        if accuracy > self.best_accuracy:
            self.best_accuracy = accuracy
            self.best_model_state = copy.deepcopy(self.global_model.state_dict())

        return {
            'accuracy': accuracy,
            'loss': avg_loss,
            'samples': total_samples,
        }

    def step(
        self,
        participating_clients: List[int],
        client_metrics: Dict[int, Dict[str, float]],
        global_metrics: Dict[str, float],
    ):
        """
        Record step and update history.

        Args:
            participating_clients: Clients that participated in this round
            client_metrics: Metrics from each client
            global_metrics: Global evaluation metrics
        """
        self.current_round += 1

        self.history['rounds'].append(self.current_round)
        self.history['global_accuracy'].append(global_metrics.get('accuracy', 0))
        self.history['global_loss'].append(global_metrics.get('loss', 0))
        self.history['participating_clients'].append(participating_clients)

    def get_participation_weights(self) -> np.ndarray:
        """
        Get participation-debiased weights for clients.

        Clients that participate less frequently get higher weight.
        """
        # Avoid division by zero
        counts = self.participation_counts + 1e-6
        # Inverse of participation frequency
        weights = 1.0 / counts
        # Normalize
        weights = weights / weights.sum()
        return weights

    def save_checkpoint(
        self,
        path: str,
        additional_data: Optional[Dict] = None,
    ):
        """
        Save server checkpoint.

        Args:
            path: Path to save checkpoint
            additional_data: Additional data to include
        """
        checkpoint = {
            'round': self.current_round,
            'global_model_state': self.global_model.state_dict(),
            'best_model_state': self.best_model_state,
            'best_accuracy': self.best_accuracy,
            'history': self.history,
            'participation_counts': self.participation_counts,
            'config': self.config,
        }

        if additional_data:
            checkpoint.update(additional_data)

        torch.save(checkpoint, path)

    def load_checkpoint(self, path: str) -> Dict:
        """
        Load server checkpoint.

        Args:
            path: Path to checkpoint

        Returns:
            Loaded checkpoint data
        """
        checkpoint = torch.load(path, map_location=self.device)

        self.current_round = checkpoint.get('round', 0)
        self.global_model.load_state_dict(checkpoint['global_model_state'])
        self.best_model_state = checkpoint.get('best_model_state')
        self.best_accuracy = checkpoint.get('best_accuracy', 0)
        self.history = checkpoint.get('history', self.history)
        self.participation_counts = checkpoint.get(
            'participation_counts',
            np.zeros(self.num_clients),
        )

        return checkpoint

    def restore_best_model(self):
        """Restore best model weights."""
        if self.best_model_state is not None:
            self.global_model.load_state_dict(self.best_model_state)

    def get_training_summary(self) -> Dict[str, Any]:
        """Get summary of training progress."""
        return {
            'current_round': self.current_round,
            'best_accuracy': self.best_accuracy,
            'final_accuracy': self.history['global_accuracy'][-1] if self.history['global_accuracy'] else 0,
            'avg_participation': self.participation_counts.mean(),
            'num_clients': self.num_clients,
        }
