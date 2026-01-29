"""Federated learning client implementation."""

from typing import Dict, Optional, Tuple, Any
import copy
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader


class FederatedClient:
    """
    Federated learning client.

    Handles local training, model updates, and calibration data management.
    """

    def __init__(
        self,
        client_id: int,
        model: nn.Module,
        train_loader: DataLoader,
        cal_loader: Optional[DataLoader] = None,
        test_loader: Optional[DataLoader] = None,
        device: torch.device = torch.device('cpu'),
        config: Optional[Dict] = None,
    ):
        """
        Initialize federated client.

        Args:
            client_id: Unique client identifier
            model: Local model (will be copied from global)
            train_loader: DataLoader for training data
            cal_loader: DataLoader for calibration data
            test_loader: DataLoader for test data
            device: Device to train on
            config: Training configuration
        """
        self.client_id = client_id
        self.model = copy.deepcopy(model)
        self.train_loader = train_loader
        self.cal_loader = cal_loader
        self.test_loader = test_loader
        self.device = device
        self.config = config or {}

        # Default training parameters
        self.local_epochs = self.config.get('local_epochs', 1)
        self.lr = self.config.get('lr', 0.01)
        self.momentum = self.config.get('momentum', 0.9)
        self.weight_decay = self.config.get('weight_decay', 5e-4)

        # Move model to device
        self.model.to(self.device)

        # Initialize optimizer
        self._init_optimizer()

        # Training stats
        self.train_loss_history = []
        self.train_acc_history = []

    def _init_optimizer(self):
        """Initialize optimizer."""
        optimizer_name = self.config.get('optimizer', 'sgd').lower()

        if optimizer_name == 'sgd':
            self.optimizer = optim.SGD(
                self.model.parameters(),
                lr=self.lr,
                momentum=self.momentum,
                weight_decay=self.weight_decay,
                nesterov=self.config.get('nesterov', True),
            )
        elif optimizer_name == 'adam':
            self.optimizer = optim.Adam(
                self.model.parameters(),
                lr=self.lr,
                weight_decay=self.weight_decay,
            )
        elif optimizer_name == 'adamw':
            self.optimizer = optim.AdamW(
                self.model.parameters(),
                lr=self.lr,
                weight_decay=self.weight_decay,
            )
        else:
            raise ValueError(f"Unknown optimizer: {optimizer_name}")

    def set_weights(self, state_dict: Dict[str, torch.Tensor]):
        """
        Update local model with weights from server.

        Args:
            state_dict: Model state dictionary
        """
        self.model.load_state_dict(state_dict)

    def get_weights(self) -> Dict[str, torch.Tensor]:
        """
        Get current model weights.

        Returns:
            Model state dictionary
        """
        return copy.deepcopy(self.model.state_dict())

    def train_local(
        self,
        epochs: Optional[int] = None,
        verbose: bool = False,
    ) -> Dict[str, float]:
        """
        Run local training for specified epochs.

        Args:
            epochs: Number of local epochs (default: self.local_epochs)
            verbose: Whether to print progress

        Returns:
            Dictionary with training metrics
        """
        epochs = epochs or self.local_epochs
        self.model.train()

        criterion = nn.CrossEntropyLoss()

        total_loss = 0.0
        total_correct = 0
        total_samples = 0

        for epoch in range(epochs):
            epoch_loss = 0.0
            epoch_correct = 0
            epoch_samples = 0

            for batch_idx, batch in enumerate(self.train_loader):
                # Handle different batch formats
                if len(batch) == 2:
                    inputs, targets = batch
                elif len(batch) == 3:
                    inputs, targets, _ = batch  # Ignore domain label
                else:
                    raise ValueError(f"Unexpected batch format: {len(batch)} elements")

                inputs = inputs.to(self.device)
                targets = targets.to(self.device)

                self.optimizer.zero_grad()

                outputs = self.model(inputs)
                loss = criterion(outputs, targets)

                loss.backward()
                self.optimizer.step()

                # Track metrics
                epoch_loss += loss.item() * inputs.size(0)
                _, predicted = outputs.max(1)
                epoch_correct += predicted.eq(targets).sum().item()
                epoch_samples += inputs.size(0)

            total_loss += epoch_loss
            total_correct += epoch_correct
            total_samples += epoch_samples

            if verbose:
                epoch_acc = epoch_correct / epoch_samples
                avg_loss = epoch_loss / epoch_samples
                print(f"  Client {self.client_id} Epoch {epoch + 1}/{epochs}: "
                      f"Loss={avg_loss:.4f}, Acc={epoch_acc:.4f}")

        # Record history
        avg_loss = total_loss / total_samples
        avg_acc = total_correct / total_samples
        self.train_loss_history.append(avg_loss)
        self.train_acc_history.append(avg_acc)

        return {
            'loss': avg_loss,
            'accuracy': avg_acc,
            'samples': total_samples,
        }

    @torch.no_grad()
    def evaluate(
        self,
        loader: Optional[DataLoader] = None,
        split: str = 'test',
    ) -> Dict[str, float]:
        """
        Evaluate model on specified data.

        Args:
            loader: DataLoader to evaluate on (default: self.test_loader)
            split: Which split to use if loader not provided ('test', 'cal', 'train')

        Returns:
            Dictionary with evaluation metrics
        """
        if loader is None:
            if split == 'test':
                loader = self.test_loader
            elif split == 'cal':
                loader = self.cal_loader
            elif split == 'train':
                loader = self.train_loader
            else:
                raise ValueError(f"Unknown split: {split}")

        if loader is None:
            return {'loss': 0.0, 'accuracy': 0.0, 'samples': 0}

        self.model.eval()
        criterion = nn.CrossEntropyLoss()

        total_loss = 0.0
        total_correct = 0
        total_samples = 0

        for batch in loader:
            if len(batch) == 2:
                inputs, targets = batch
            elif len(batch) == 3:
                inputs, targets, _ = batch
            else:
                raise ValueError(f"Unexpected batch format")

            inputs = inputs.to(self.device)
            targets = targets.to(self.device)

            outputs = self.model(inputs)
            loss = criterion(outputs, targets)

            total_loss += loss.item() * inputs.size(0)
            _, predicted = outputs.max(1)
            total_correct += predicted.eq(targets).sum().item()
            total_samples += inputs.size(0)

        return {
            'loss': total_loss / max(total_samples, 1),
            'accuracy': total_correct / max(total_samples, 1),
            'samples': total_samples,
        }

    @torch.no_grad()
    def get_predictions(
        self,
        loader: Optional[DataLoader] = None,
        split: str = 'cal',
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Get model predictions on specified data.

        Args:
            loader: DataLoader to get predictions on
            split: Which split to use if loader not provided

        Returns:
            Tuple of (logits, probabilities, labels)
        """
        if loader is None:
            if split == 'cal':
                loader = self.cal_loader
            elif split == 'test':
                loader = self.test_loader
            elif split == 'train':
                loader = self.train_loader
            else:
                raise ValueError(f"Unknown split: {split}")

        if loader is None:
            raise ValueError(f"No loader available for split: {split}")

        self.model.eval()

        all_logits = []
        all_labels = []

        for batch in loader:
            if len(batch) == 2:
                inputs, targets = batch
            elif len(batch) == 3:
                inputs, targets, _ = batch
            else:
                raise ValueError(f"Unexpected batch format")

            inputs = inputs.to(self.device)
            logits = self.model(inputs)

            all_logits.append(logits.cpu())
            all_labels.append(targets)

        logits = torch.cat(all_logits, dim=0)
        labels = torch.cat(all_labels, dim=0)
        probs = torch.softmax(logits, dim=-1)

        return logits, probs, labels

    def get_data_size(self, split: str = 'train') -> int:
        """Get number of samples in specified split."""
        if split == 'train':
            loader = self.train_loader
        elif split == 'cal':
            loader = self.cal_loader
        elif split == 'test':
            loader = self.test_loader
        else:
            raise ValueError(f"Unknown split: {split}")

        if loader is None:
            return 0

        return len(loader.dataset)

    def get_metadata(self) -> Dict[str, Any]:
        """Get client metadata."""
        return {
            'client_id': self.client_id,
            'train_size': self.get_data_size('train'),
            'cal_size': self.get_data_size('cal'),
            'test_size': self.get_data_size('test'),
            'device': str(self.device),
        }


class FederatedClientManager:
    """
    Manager for multiple federated clients.

    Handles client creation, selection, and coordination.
    """

    def __init__(
        self,
        federated_dataset,
        model: nn.Module,
        device: torch.device,
        config: Optional[Dict] = None,
    ):
        """
        Initialize client manager.

        Args:
            federated_dataset: FederatedDataset instance
            model: Global model to copy to clients
            device: Device for clients
            config: Training configuration
        """
        self.federated_dataset = federated_dataset
        self.global_model = model
        self.device = device
        self.config = config or {}

        self.clients = {}
        self._create_clients()

    def _create_clients(self):
        """Create all federated clients."""
        for client_id in range(self.federated_dataset.num_clients):
            train_loader = self.federated_dataset.get_client_loader(
                client_id, split='train'
            )
            cal_loader = self.federated_dataset.get_client_loader(
                client_id, split='cal', shuffle=False
            )
            test_loader = self.federated_dataset.get_client_loader(
                client_id, split='test', shuffle=False
            )

            self.clients[client_id] = FederatedClient(
                client_id=client_id,
                model=self.global_model,
                train_loader=train_loader,
                cal_loader=cal_loader,
                test_loader=test_loader,
                device=self.device,
                config=self.config,
            )

    def get_client(self, client_id: int) -> FederatedClient:
        """Get client by ID."""
        return self.clients[client_id]

    def get_all_clients(self) -> Dict[int, FederatedClient]:
        """Get all clients."""
        return self.clients

    def broadcast_weights(self, state_dict: Dict[str, torch.Tensor]):
        """Broadcast weights to all clients."""
        for client in self.clients.values():
            client.set_weights(state_dict)

    def collect_weights(
        self,
        client_ids: Optional[list] = None,
    ) -> Dict[int, Dict[str, torch.Tensor]]:
        """
        Collect weights from specified clients.

        Args:
            client_ids: List of client IDs (default: all)

        Returns:
            Dictionary mapping client_id -> state_dict
        """
        if client_ids is None:
            client_ids = list(self.clients.keys())

        return {
            cid: self.clients[cid].get_weights()
            for cid in client_ids
        }

    def get_client_sizes(self) -> Dict[int, int]:
        """Get training data sizes for all clients."""
        return {
            cid: client.get_data_size('train')
            for cid, client in self.clients.items()
        }
