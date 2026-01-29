"""Federated aggregation methods."""

from typing import Dict, List, Optional
import torch
import numpy as np


def fedavg_aggregate(
    client_weights: List[Dict[str, torch.Tensor]],
    client_sizes: Optional[List[int]] = None,
) -> Dict[str, torch.Tensor]:
    """
    FedAvg aggregation: weighted average by data size.

    Args:
        client_weights: List of client state dictionaries
        client_sizes: List of client data sizes (for weighting)

    Returns:
        Aggregated state dictionary
    """
    if not client_weights:
        raise ValueError("No client weights provided")

    if client_sizes is None:
        # Simple average if no sizes provided
        client_sizes = [1] * len(client_weights)

    return weighted_aggregate(client_weights, client_sizes)


def weighted_aggregate(
    client_weights: List[Dict[str, torch.Tensor]],
    weights: List[float],
) -> Dict[str, torch.Tensor]:
    """
    Weighted average of model weights.

    Args:
        client_weights: List of client state dictionaries
        weights: List of weights (will be normalized)

    Returns:
        Aggregated state dictionary
    """
    if not client_weights:
        raise ValueError("No client weights provided")

    if len(client_weights) != len(weights):
        raise ValueError("Number of weights must match number of clients")

    # Normalize weights
    total_weight = sum(weights)
    if total_weight == 0:
        total_weight = 1
    normalized_weights = [w / total_weight for w in weights]

    # Initialize aggregated state
    aggregated = {}
    keys = client_weights[0].keys()

    for key in keys:
        # Weighted sum
        weighted_sum = None
        for client_state, weight in zip(client_weights, normalized_weights):
            param = client_state[key].float()
            if weighted_sum is None:
                weighted_sum = weight * param
            else:
                weighted_sum += weight * param

        aggregated[key] = weighted_sum

    return aggregated


def simple_average(
    client_weights: List[Dict[str, torch.Tensor]],
) -> Dict[str, torch.Tensor]:
    """
    Simple average of model weights (unweighted).

    Args:
        client_weights: List of client state dictionaries

    Returns:
        Aggregated state dictionary
    """
    weights = [1.0] * len(client_weights)
    return weighted_aggregate(client_weights, weights)


def median_aggregate(
    client_weights: List[Dict[str, torch.Tensor]],
) -> Dict[str, torch.Tensor]:
    """
    Coordinate-wise median aggregation (Byzantine-robust).

    Args:
        client_weights: List of client state dictionaries

    Returns:
        Aggregated state dictionary
    """
    if not client_weights:
        raise ValueError("No client weights provided")

    aggregated = {}
    keys = client_weights[0].keys()

    for key in keys:
        # Stack all client parameters
        stacked = torch.stack([cw[key].float() for cw in client_weights])
        # Compute median along client dimension
        aggregated[key] = torch.median(stacked, dim=0)[0]

    return aggregated


def trimmed_mean_aggregate(
    client_weights: List[Dict[str, torch.Tensor]],
    trim_ratio: float = 0.1,
) -> Dict[str, torch.Tensor]:
    """
    Trimmed mean aggregation (removes outliers).

    Args:
        client_weights: List of client state dictionaries
        trim_ratio: Fraction to trim from each end (0.1 = 10% each side)

    Returns:
        Aggregated state dictionary
    """
    if not client_weights:
        raise ValueError("No client weights provided")

    n_clients = len(client_weights)
    n_trim = int(n_clients * trim_ratio)

    if n_trim * 2 >= n_clients:
        # Not enough clients to trim, fall back to median
        return median_aggregate(client_weights)

    aggregated = {}
    keys = client_weights[0].keys()

    for key in keys:
        # Stack all client parameters
        stacked = torch.stack([cw[key].float() for cw in client_weights])
        # Sort along client dimension
        sorted_params, _ = torch.sort(stacked, dim=0)
        # Trim and average
        trimmed = sorted_params[n_trim:n_clients - n_trim]
        aggregated[key] = trimmed.mean(dim=0)

    return aggregated


def krum_aggregate(
    client_weights: List[Dict[str, torch.Tensor]],
    num_byzantine: int = 0,
    multi_krum: bool = False,
) -> Dict[str, torch.Tensor]:
    """
    Krum aggregation (Byzantine-robust).

    Selects the client update that is closest to other updates.

    Args:
        client_weights: List of client state dictionaries
        num_byzantine: Expected number of Byzantine clients
        multi_krum: Whether to use multi-Krum (average selected)

    Returns:
        Aggregated state dictionary
    """
    if not client_weights:
        raise ValueError("No client weights provided")

    n_clients = len(client_weights)
    n_select = n_clients - num_byzantine - 2

    if n_select <= 0:
        n_select = 1

    # Flatten weights for distance computation
    flattened = []
    for cw in client_weights:
        flat = torch.cat([p.flatten() for p in cw.values()])
        flattened.append(flat)

    flattened = torch.stack(flattened)

    # Compute pairwise distances
    distances = torch.cdist(flattened, flattened, p=2)

    # For each client, compute sum of distances to n_select closest clients
    scores = []
    for i in range(n_clients):
        sorted_dists, _ = torch.sort(distances[i])
        # Sum of distances to closest clients (excluding self)
        score = sorted_dists[1:n_select + 1].sum()
        scores.append(score)

    scores = torch.tensor(scores)

    if multi_krum:
        # Select multiple clients with lowest scores
        n_multi = max(1, n_clients - num_byzantine)
        _, selected_indices = torch.topk(scores, n_multi, largest=False)
        selected_weights = [client_weights[i] for i in selected_indices.tolist()]
        return simple_average(selected_weights)
    else:
        # Select single client with lowest score
        best_idx = torch.argmin(scores).item()
        return client_weights[best_idx]


def momentum_aggregate(
    client_weights: List[Dict[str, torch.Tensor]],
    previous_aggregate: Optional[Dict[str, torch.Tensor]] = None,
    momentum: float = 0.9,
    client_sizes: Optional[List[int]] = None,
) -> Dict[str, torch.Tensor]:
    """
    FedAvg with momentum (server-side momentum).

    Args:
        client_weights: List of client state dictionaries
        previous_aggregate: Previous round's aggregated weights
        momentum: Momentum coefficient
        client_sizes: Client data sizes for weighting

    Returns:
        Aggregated state dictionary with momentum
    """
    current_avg = fedavg_aggregate(client_weights, client_sizes)

    if previous_aggregate is None:
        return current_avg

    # Apply momentum
    aggregated = {}
    for key in current_avg.keys():
        aggregated[key] = (
            momentum * previous_aggregate[key] +
            (1 - momentum) * current_avg[key]
        )

    return aggregated


def scaffold_aggregate(
    client_weights: List[Dict[str, torch.Tensor]],
    client_controls: List[Dict[str, torch.Tensor]],
    server_control: Dict[str, torch.Tensor],
    client_sizes: Optional[List[int]] = None,
) -> tuple:
    """
    SCAFFOLD aggregation with variance reduction.

    Args:
        client_weights: List of client state dictionaries
        client_controls: List of client control variates
        server_control: Server control variate
        client_sizes: Client data sizes

    Returns:
        Tuple of (aggregated_weights, new_server_control)
    """
    # Standard FedAvg for model weights
    aggregated = fedavg_aggregate(client_weights, client_sizes)

    # Update server control variate
    n_clients = len(client_weights)
    new_server_control = {}

    for key in server_control.keys():
        # Average of client control updates
        control_sum = sum(cc[key] for cc in client_controls)
        new_server_control[key] = server_control[key] + control_sum / n_clients

    return aggregated, new_server_control
