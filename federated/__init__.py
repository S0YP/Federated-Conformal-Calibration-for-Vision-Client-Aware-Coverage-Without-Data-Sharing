"""Federated learning components."""

from .client import FederatedClient
from .server import FederatedServer
from .aggregation import (
    fedavg_aggregate,
    weighted_aggregate,
)

__all__ = [
    'FederatedClient',
    'FederatedServer',
    'fedavg_aggregate',
    'weighted_aggregate',
]
