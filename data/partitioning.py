"""Federated data partitioning utilities using Dirichlet distribution."""

from typing import Dict, List, Optional, Tuple, Union
import numpy as np
from torch.utils.data import Dataset


def dirichlet_partition(
    targets: np.ndarray,
    num_clients: int,
    alpha: float,
    min_samples_per_client: int = 10,
    seed: Optional[int] = None,
) -> Dict[int, np.ndarray]:
    """
    Partition data indices using Dirichlet distribution for label heterogeneity.

    Args:
        targets: Array of labels for all samples
        num_clients: Number of clients to partition data among
        alpha: Dirichlet concentration parameter (lower = more heterogeneous)
               - alpha=0.1: high skew (some clients get few classes)
               - alpha=1.0: mild skew
               - alpha=100: nearly uniform
        min_samples_per_client: Minimum samples per client
        seed: Random seed for reproducibility

    Returns:
        Dictionary mapping client_id -> array of sample indices
    """
    if seed is not None:
        np.random.seed(seed)

    num_samples = len(targets)
    num_classes = len(np.unique(targets))

    # Get indices for each class
    class_indices = {c: np.where(targets == c)[0] for c in range(num_classes)}

    # Initialize client data
    client_indices = {i: [] for i in range(num_clients)}

    # Sample proportions from Dirichlet for each class
    for c in range(num_classes):
        indices = class_indices[c].copy()
        np.random.shuffle(indices)

        # Sample Dirichlet proportions
        proportions = np.random.dirichlet([alpha] * num_clients)

        # Convert to counts
        proportions = proportions / proportions.sum()
        counts = (proportions * len(indices)).astype(int)

        # Adjust for rounding errors
        diff = len(indices) - counts.sum()
        if diff > 0:
            # Add extra samples to random clients
            for _ in range(diff):
                counts[np.random.randint(num_clients)] += 1
        elif diff < 0:
            # Remove samples from clients with most
            for _ in range(-diff):
                max_idx = np.argmax(counts)
                if counts[max_idx] > 0:
                    counts[max_idx] -= 1

        # Assign indices to clients
        start = 0
        for client_id in range(num_clients):
            end = start + counts[client_id]
            client_indices[client_id].extend(indices[start:end].tolist())
            start = end

    # Convert to numpy arrays
    client_indices = {
        client_id: np.array(indices)
        for client_id, indices in client_indices.items()
    }

    # Ensure minimum samples per client
    all_indices = np.arange(num_samples)
    for client_id in range(num_clients):
        if len(client_indices[client_id]) < min_samples_per_client:
            # Steal samples from largest clients
            available = list(set(all_indices) - set(client_indices[client_id]))
            np.random.shuffle(available)
            needed = min_samples_per_client - len(client_indices[client_id])
            client_indices[client_id] = np.concatenate([
                client_indices[client_id],
                np.array(available[:needed])
            ])

    return client_indices


def sample_client_sizes(
    num_clients: int,
    total_samples: int,
    gini: float = 0.0,
    min_samples: int = 10,
    seed: Optional[int] = None,
) -> np.ndarray:
    """
    Sample client sizes with specified Gini coefficient for imbalance.

    Args:
        num_clients: Number of clients
        total_samples: Total number of samples to distribute
        gini: Gini coefficient (0 = equal sizes, 1 = maximum imbalance)
        min_samples: Minimum samples per client
        seed: Random seed

    Returns:
        Array of sample counts per client
    """
    if seed is not None:
        np.random.seed(seed)

    if gini == 0:
        # Equal distribution
        base = total_samples // num_clients
        sizes = np.full(num_clients, base)
        # Distribute remainder
        remainder = total_samples - sizes.sum()
        sizes[:remainder] += 1
        return sizes

    # Use log-normal distribution to achieve target Gini
    # Gini coefficient for log-normal: G = 2 * Phi(sigma/sqrt(2)) - 1
    # where Phi is standard normal CDF
    from scipy.stats import norm

    # Solve for sigma given gini
    # G = 2 * Phi(sigma/sqrt(2)) - 1
    # Phi(sigma/sqrt(2)) = (G + 1) / 2
    # sigma/sqrt(2) = Phi^(-1)((G + 1) / 2)
    target_phi = (gini + 1) / 2
    target_phi = np.clip(target_phi, 0.5 + 1e-6, 1 - 1e-6)  # Avoid edge cases
    sigma = norm.ppf(target_phi) * np.sqrt(2)
    sigma = max(sigma, 0.1)  # Ensure positive sigma

    # Sample from log-normal
    raw_sizes = np.random.lognormal(mean=0, sigma=sigma, size=num_clients)

    # Normalize to sum to total_samples
    raw_sizes = raw_sizes / raw_sizes.sum() * total_samples
    sizes = np.maximum(raw_sizes.astype(int), min_samples)

    # Adjust to match total
    diff = total_samples - sizes.sum()
    if diff > 0:
        # Add to smallest clients first
        order = np.argsort(sizes)
        for i in range(diff):
            sizes[order[i % num_clients]] += 1
    elif diff < 0:
        # Remove from largest clients first
        order = np.argsort(sizes)[::-1]
        for i in range(-diff):
            if sizes[order[i % num_clients]] > min_samples:
                sizes[order[i % num_clients]] -= 1

    return sizes


def create_federated_splits(
    dataset: Dataset,
    num_clients: int,
    alpha: float = 0.3,
    calibration_split: float = 0.1,
    test_split: float = 0.2,
    gini: float = 0.0,
    seed: Optional[int] = None,
) -> Dict[int, Dict[str, np.ndarray]]:
    """
    Create federated train/calibration/test splits for all clients.

    Args:
        dataset: PyTorch dataset with .targets attribute
        num_clients: Number of clients
        alpha: Dirichlet concentration parameter
        calibration_split: Fraction of client data for calibration
        test_split: Fraction of client data for testing
        gini: Gini coefficient for client size imbalance
        seed: Random seed

    Returns:
        Dictionary mapping client_id -> {'train': indices, 'cal': indices, 'test': indices}
    """
    if seed is not None:
        np.random.seed(seed)

    # Get targets
    if hasattr(dataset, 'targets'):
        targets = np.array(dataset.targets)
    else:
        targets = np.array([dataset[i][1] for i in range(len(dataset))])

    # First, partition by Dirichlet
    client_indices = dirichlet_partition(
        targets=targets,
        num_clients=num_clients,
        alpha=alpha,
        seed=seed,
    )

    # If gini > 0, resample to achieve target imbalance
    if gini > 0:
        total_samples = sum(len(idx) for idx in client_indices.values())
        target_sizes = sample_client_sizes(
            num_clients=num_clients,
            total_samples=total_samples,
            gini=gini,
            seed=seed,
        )

        # Redistribute samples to match target sizes
        all_indices = np.concatenate(list(client_indices.values()))
        np.random.shuffle(all_indices)

        new_client_indices = {}
        start = 0
        for client_id in range(num_clients):
            end = start + target_sizes[client_id]
            new_client_indices[client_id] = all_indices[start:end]
            start = end

        client_indices = new_client_indices

    # Split each client's data into train/cal/test
    federated_splits = {}
    for client_id, indices in client_indices.items():
        np.random.shuffle(indices)
        n = len(indices)

        n_test = max(1, int(n * test_split))
        n_cal = max(1, int(n * calibration_split))
        n_train = n - n_test - n_cal

        if n_train < 1:
            # If too few samples, adjust
            n_train = max(1, n - 2)
            n_cal = 1
            n_test = n - n_train - n_cal

        federated_splits[client_id] = {
            'train': indices[:n_train],
            'cal': indices[n_train:n_train + n_cal],
            'test': indices[n_train + n_cal:],
        }

    return federated_splits


def compute_label_distribution(
    targets: np.ndarray,
    indices: np.ndarray,
    num_classes: int,
) -> np.ndarray:
    """
    Compute empirical label distribution for given indices.

    Args:
        targets: Full target array
        indices: Indices to compute distribution for
        num_classes: Number of classes

    Returns:
        Normalized probability distribution over classes
    """
    client_targets = targets[indices]
    counts = np.bincount(client_targets, minlength=num_classes)
    distribution = counts / counts.sum()
    return distribution


def compute_heterogeneity_metrics(
    client_splits: Dict[int, Dict[str, np.ndarray]],
    targets: np.ndarray,
    num_classes: int,
) -> Dict[str, float]:
    """
    Compute metrics quantifying heterogeneity of federated data.

    Args:
        client_splits: Federated splits from create_federated_splits
        targets: Full target array
        num_classes: Number of classes

    Returns:
        Dictionary with heterogeneity metrics
    """
    # Compute label distributions for each client
    distributions = []
    sizes = []

    for client_id, splits in client_splits.items():
        train_indices = splits['train']
        dist = compute_label_distribution(targets, train_indices, num_classes)
        distributions.append(dist)
        sizes.append(len(train_indices))

    distributions = np.array(distributions)
    sizes = np.array(sizes)

    # Global distribution (uniform)
    uniform = np.ones(num_classes) / num_classes

    # Average KL divergence from uniform
    kl_divs = []
    for dist in distributions:
        kl = np.sum(dist * np.log(dist + 1e-10) - dist * np.log(uniform))
        kl_divs.append(kl)

    # Size Gini coefficient
    size_gini = compute_gini_coefficient(sizes)

    # Jensen-Shannon divergence between clients
    js_divs = []
    for i in range(len(distributions)):
        for j in range(i + 1, len(distributions)):
            m = (distributions[i] + distributions[j]) / 2
            js = 0.5 * np.sum(distributions[i] * np.log(distributions[i] / m + 1e-10))
            js += 0.5 * np.sum(distributions[j] * np.log(distributions[j] / m + 1e-10))
            js_divs.append(js)

    return {
        'avg_kl_from_uniform': np.mean(kl_divs),
        'max_kl_from_uniform': np.max(kl_divs),
        'avg_js_between_clients': np.mean(js_divs) if js_divs else 0.0,
        'size_gini': size_gini,
        'min_client_size': int(np.min(sizes)),
        'max_client_size': int(np.max(sizes)),
        'avg_client_size': float(np.mean(sizes)),
    }


def compute_gini_coefficient(values: np.ndarray) -> float:
    """Compute Gini coefficient for an array of values."""
    values = np.sort(values)
    n = len(values)
    index = np.arange(1, n + 1)
    return (2 * np.sum(index * values) / (n * np.sum(values))) - (n + 1) / n


def partition_by_domain(
    domain_labels: np.ndarray,
    targets: np.ndarray,
    num_clients: int,
    alpha: float = 0.3,
    clients_per_domain: Optional[Dict[int, int]] = None,
    seed: Optional[int] = None,
) -> Dict[int, np.ndarray]:
    """
    Partition data by domain first, then apply Dirichlet within each domain.

    Useful for DomainNet and similar multi-domain datasets.

    Args:
        domain_labels: Array of domain IDs for each sample
        targets: Array of class labels for each sample
        num_clients: Total number of clients
        alpha: Dirichlet concentration within domains
        clients_per_domain: Optional dict mapping domain_id -> num_clients
        seed: Random seed

    Returns:
        Dictionary mapping client_id -> array of sample indices
    """
    if seed is not None:
        np.random.seed(seed)

    domains = np.unique(domain_labels)
    num_domains = len(domains)

    if clients_per_domain is None:
        # Distribute clients equally across domains
        base = num_clients // num_domains
        clients_per_domain = {d: base for d in domains}
        # Add remainder to first domains
        remainder = num_clients - sum(clients_per_domain.values())
        for i, d in enumerate(domains):
            if i < remainder:
                clients_per_domain[d] += 1

    client_indices = {}
    client_id = 0

    for domain in domains:
        # Get samples from this domain
        domain_mask = domain_labels == domain
        domain_indices = np.where(domain_mask)[0]
        domain_targets = targets[domain_mask]

        # Apply Dirichlet partitioning within domain
        n_clients_domain = clients_per_domain[domain]
        domain_partition = dirichlet_partition(
            targets=domain_targets,
            num_clients=n_clients_domain,
            alpha=alpha,
            seed=seed + domain if seed else None,
        )

        # Map back to global indices
        for local_client_id, local_indices in domain_partition.items():
            global_indices = domain_indices[local_indices]
            client_indices[client_id] = global_indices
            client_id += 1

    return client_indices
