"""Model utility functions."""

from typing import Dict, Any, Optional
from pathlib import Path
import torch
import torch.nn as nn


def count_parameters(model: nn.Module, trainable_only: bool = True) -> int:
    """Count number of parameters in model."""
    if trainable_only:
        return sum(p.numel() for p in model.parameters() if p.requires_grad)
    return sum(p.numel() for p in model.parameters())


def freeze_backbone(model: nn.Module, freeze: bool = True):
    """
    Freeze or unfreeze backbone parameters (keep classifier trainable).

    Args:
        model: Model to freeze
        freeze: Whether to freeze (True) or unfreeze (False)
    """
    # Find the classifier layer
    classifier_names = ['fc', 'classifier', 'head', 'heads']

    for name, param in model.named_parameters():
        is_classifier = any(clf in name for clf in classifier_names)
        if not is_classifier:
            param.requires_grad = not freeze


def save_checkpoint(
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer],
    scheduler: Optional[Any],
    epoch: int,
    metrics: Dict[str, float],
    path: str,
    **kwargs,
):
    """
    Save model checkpoint.

    Args:
        model: Model to save
        optimizer: Optimizer state
        scheduler: LR scheduler state
        epoch: Current epoch/round
        metrics: Dictionary of metrics
        path: Path to save checkpoint
        **kwargs: Additional data to save
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'metrics': metrics,
    }

    if optimizer is not None:
        checkpoint['optimizer_state_dict'] = optimizer.state_dict()

    if scheduler is not None:
        checkpoint['scheduler_state_dict'] = scheduler.state_dict()

    checkpoint.update(kwargs)

    torch.save(checkpoint, path)


def load_checkpoint(
    path: str,
    model: Optional[nn.Module] = None,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[Any] = None,
    map_location: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Load model checkpoint.

    Args:
        path: Path to checkpoint
        model: Model to load weights into
        optimizer: Optimizer to load state into
        scheduler: Scheduler to load state into
        map_location: Device mapping

    Returns:
        Dictionary with checkpoint data
    """
    checkpoint = torch.load(path, map_location=map_location)

    if model is not None and 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])

    if optimizer is not None and 'optimizer_state_dict' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

    if scheduler is not None and 'scheduler_state_dict' in checkpoint:
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])

    return checkpoint


def get_device(device: str = 'auto') -> torch.device:
    """
    Get PyTorch device.

    Args:
        device: 'auto', 'cuda', 'cpu', or specific device

    Returns:
        torch.device object
    """
    if device == 'auto':
        if torch.cuda.is_available():
            return torch.device('cuda')
        elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            return torch.device('mps')
        else:
            return torch.device('cpu')
    return torch.device(device)


def model_to_device(model: nn.Module, device: torch.device) -> nn.Module:
    """Move model to device with proper handling."""
    model = model.to(device)
    return model


def get_model_size_mb(model: nn.Module) -> float:
    """Get model size in megabytes."""
    param_size = 0
    for param in model.parameters():
        param_size += param.nelement() * param.element_size()
    buffer_size = 0
    for buffer in model.buffers():
        buffer_size += buffer.nelement() * buffer.element_size()
    return (param_size + buffer_size) / (1024 ** 2)


def copy_model_weights(source: nn.Module, target: nn.Module):
    """Copy weights from source model to target model."""
    target.load_state_dict(source.state_dict())


def average_model_weights(models: list) -> Dict[str, torch.Tensor]:
    """
    Average weights from multiple models.

    Args:
        models: List of models to average

    Returns:
        Dictionary of averaged state dict
    """
    if not models:
        raise ValueError("No models provided for averaging")

    avg_state = {}
    state_dicts = [m.state_dict() for m in models]

    for key in state_dicts[0].keys():
        # Stack and average
        stacked = torch.stack([sd[key].float() for sd in state_dicts])
        avg_state[key] = stacked.mean(dim=0)

    return avg_state


def weighted_average_model_weights(
    models: list,
    weights: list,
) -> Dict[str, torch.Tensor]:
    """
    Weighted average of model weights.

    Args:
        models: List of models
        weights: List of weights (should sum to 1)

    Returns:
        Dictionary of weighted averaged state dict
    """
    if not models:
        raise ValueError("No models provided")

    if len(models) != len(weights):
        raise ValueError("Number of models and weights must match")

    # Normalize weights
    total = sum(weights)
    weights = [w / total for w in weights]

    avg_state = {}
    state_dicts = [m.state_dict() for m in models]

    for key in state_dicts[0].keys():
        weighted_sum = sum(
            w * sd[key].float() for w, sd in zip(weights, state_dicts)
        )
        avg_state[key] = weighted_sum

    return avg_state
