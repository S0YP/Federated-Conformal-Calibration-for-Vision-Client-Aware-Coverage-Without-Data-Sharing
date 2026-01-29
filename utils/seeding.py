"""Random seed management for reproducibility."""

import random
from typing import List, Optional
import numpy as np
import torch


def set_all_seeds(seed: int):
    """
    Set all random seeds for reproducibility.

    Args:
        seed: Random seed value
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    # For deterministic algorithms
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_seed_list(num_seeds: int, base_seed: int = 42) -> List[int]:
    """
    Generate a list of reproducible seeds.

    Args:
        num_seeds: Number of seeds to generate
        base_seed: Starting seed for generation

    Returns:
        List of seed values
    """
    # Use base_seed to generate the list deterministically
    rng = np.random.RandomState(base_seed)
    return rng.randint(0, 2**31, size=num_seeds).tolist()


def get_default_seeds() -> List[int]:
    """Get the default seed list for experiments."""
    return [42, 123, 456, 789, 101]


class SeedManager:
    """
    Manager for seed-based reproducibility across experiments.

    Tracks seeds and ensures consistent random state across components.
    """

    def __init__(self, base_seed: int = 42):
        """
        Initialize seed manager.

        Args:
            base_seed: Base seed for all randomness
        """
        self.base_seed = base_seed
        self.current_seed = base_seed
        self.seed_history = []

    def set_seed(self, seed: Optional[int] = None):
        """
        Set seed for current experiment/component.

        Args:
            seed: Seed to use (default: base_seed)
        """
        if seed is None:
            seed = self.base_seed

        self.current_seed = seed
        self.seed_history.append(seed)
        set_all_seeds(seed)

    def get_component_seed(self, component_name: str) -> int:
        """
        Get deterministic seed for a specific component.

        Useful for ensuring different components get different
        but reproducible random states.

        Args:
            component_name: Name of the component

        Returns:
            Seed for the component
        """
        # Hash the component name and combine with base seed
        name_hash = hash(component_name) % (2**31)
        return (self.base_seed + name_hash) % (2**31)

    def get_client_seed(self, client_id: int) -> int:
        """
        Get deterministic seed for a specific client.

        Args:
            client_id: Client ID

        Returns:
            Seed for the client
        """
        return (self.base_seed + client_id * 1000) % (2**31)

    def get_round_seed(self, round_num: int) -> int:
        """
        Get deterministic seed for a specific round.

        Args:
            round_num: Round number

        Returns:
            Seed for the round
        """
        return (self.base_seed + round_num) % (2**31)

    def fork(self, offset: int = 1000) -> 'SeedManager':
        """
        Create a new seed manager with offset seed.

        Useful for parallel experiments.

        Args:
            offset: Offset to add to base seed

        Returns:
            New SeedManager instance
        """
        return SeedManager(self.base_seed + offset)


def ensure_reproducibility():
    """
    Ensure reproducibility settings are enabled.

    Call this at the start of experiments.
    """
    # Disable hash randomization for Python
    import os
    os.environ['PYTHONHASHSEED'] = '0'

    # PyTorch settings
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    # Enable TF32 for better performance (still deterministic)
    if hasattr(torch.backends, 'cuda'):
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False


def worker_init_fn(worker_id: int):
    """
    Worker initialization function for DataLoader.

    Use this to ensure reproducibility with multiple workers:
    DataLoader(..., worker_init_fn=worker_init_fn)

    Args:
        worker_id: Worker ID from DataLoader
    """
    # Get current seed
    seed = torch.initial_seed() % (2**31)
    # Set unique seed for each worker
    np.random.seed(seed + worker_id)
    random.seed(seed + worker_id)
