"""Dataset loading utilities for federated learning experiments."""

import os
from typing import Dict, List, Optional, Tuple, Union
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, Subset
import torchvision
import torchvision.transforms as transforms

from .preprocessing import get_transforms, get_normalize_params


SUPPORTED_DATASETS = ['cifar10', 'cifar100', 'tiny-imagenet', 'domainnet']

# Dataset configurations
DATASET_CONFIGS = {
    'cifar10': {
        'num_classes': 10,
        'image_size': 32,
        'channels': 3,
        'train_size': 50000,
        'test_size': 10000,
    },
    'cifar100': {
        'num_classes': 100,
        'image_size': 32,
        'channels': 3,
        'train_size': 50000,
        'test_size': 10000,
    },
    'tiny-imagenet': {
        'num_classes': 200,
        'image_size': 64,
        'channels': 3,
        'train_size': 100000,
        'test_size': 10000,
    },
    'domainnet': {
        'num_classes': 345,
        'image_size': 224,
        'channels': 3,
        'domains': ['clipart', 'painting', 'real', 'sketch'],
    },
}


def get_dataset(
    name: str,
    data_dir: str = './data',
    train: bool = True,
    transform: Optional[transforms.Compose] = None,
    download: bool = True,
) -> Dataset:
    """
    Load a dataset by name.

    Args:
        name: Dataset name (cifar10, cifar100, tiny-imagenet, domainnet)
        data_dir: Directory to store/load data
        train: Whether to load training set
        transform: Optional transform to apply
        download: Whether to download if not present

    Returns:
        PyTorch Dataset object
    """
    name = name.lower()
    if name not in SUPPORTED_DATASETS:
        raise ValueError(f"Dataset {name} not supported. Choose from {SUPPORTED_DATASETS}")

    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)

    if transform is None:
        transform = get_transforms(name, train=train)

    if name == 'cifar10':
        dataset = torchvision.datasets.CIFAR10(
            root=data_dir,
            train=train,
            transform=transform,
            download=download,
        )
    elif name == 'cifar100':
        dataset = torchvision.datasets.CIFAR100(
            root=data_dir,
            train=train,
            transform=transform,
            download=download,
        )
    elif name == 'tiny-imagenet':
        dataset = TinyImageNet(
            root=data_dir,
            train=train,
            transform=transform,
            download=download,
        )
    elif name == 'domainnet':
        dataset = DomainNet(
            root=data_dir,
            train=train,
            transform=transform,
            download=download,
        )

    return dataset


class TinyImageNet(Dataset):
    """Tiny ImageNet dataset (200 classes, 64x64 images)."""

    url = 'http://cs231n.stanford.edu/tiny-imagenet-200.zip'

    def __init__(
        self,
        root: str,
        train: bool = True,
        transform: Optional[transforms.Compose] = None,
        download: bool = True,
    ):
        self.root = Path(root) / 'tiny-imagenet-200'
        self.train = train
        self.transform = transform

        if download:
            self._download()

        self._load_data()

    def _download(self):
        """Download and extract Tiny ImageNet."""
        if self.root.exists():
            return

        import urllib.request
        import zipfile

        zip_path = self.root.parent / 'tiny-imagenet-200.zip'

        if not zip_path.exists():
            print("Downloading Tiny ImageNet...")
            urllib.request.urlretrieve(self.url, zip_path)

        print("Extracting Tiny ImageNet...")
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(self.root.parent)

    def _load_data(self):
        """Load image paths and labels."""
        self.samples = []
        self.targets = []

        # Load class names
        wnids_path = self.root / 'wnids.txt'
        with open(wnids_path, 'r') as f:
            self.classes = [line.strip() for line in f.readlines()]
        self.class_to_idx = {cls: idx for idx, cls in enumerate(self.classes)}

        if self.train:
            train_dir = self.root / 'train'
            for cls in self.classes:
                cls_dir = train_dir / cls / 'images'
                if cls_dir.exists():
                    for img_name in cls_dir.iterdir():
                        if img_name.suffix in ['.JPEG', '.jpg', '.png']:
                            self.samples.append(str(img_name))
                            self.targets.append(self.class_to_idx[cls])
        else:
            val_dir = self.root / 'val'
            val_annotations = val_dir / 'val_annotations.txt'

            img_to_class = {}
            with open(val_annotations, 'r') as f:
                for line in f:
                    parts = line.strip().split('\t')
                    img_to_class[parts[0]] = parts[1]

            val_images = val_dir / 'images'
            for img_name in val_images.iterdir():
                if img_name.suffix in ['.JPEG', '.jpg', '.png']:
                    cls = img_to_class.get(img_name.name)
                    if cls and cls in self.class_to_idx:
                        self.samples.append(str(img_name))
                        self.targets.append(self.class_to_idx[cls])

        self.targets = np.array(self.targets)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        from PIL import Image

        img_path = self.samples[idx]
        target = self.targets[idx]

        img = Image.open(img_path).convert('RGB')

        if self.transform is not None:
            img = self.transform(img)

        return img, target


class DomainNet(Dataset):
    """DomainNet dataset with multiple visual domains."""

    domains = ['clipart', 'painting', 'real', 'sketch']
    base_url = 'http://csr.bu.edu/ftp/visda/2019/multi-source/'

    def __init__(
        self,
        root: str,
        train: bool = True,
        transform: Optional[transforms.Compose] = None,
        download: bool = True,
        domains: Optional[List[str]] = None,
    ):
        self.root = Path(root) / 'domainnet'
        self.train = train
        self.transform = transform
        self.selected_domains = domains or self.domains

        if download:
            self._download()

        self._load_data()

    def _download(self):
        """Download DomainNet (subset or full)."""
        self.root.mkdir(parents=True, exist_ok=True)

        # Note: Full DomainNet is very large (~25GB per domain)
        # For experiments, consider using DomainNet-mini or pre-downloaded data
        print("Note: DomainNet requires manual download due to size.")
        print(f"Please download from: {self.base_url}")
        print(f"And extract to: {self.root}")

    def _load_data(self):
        """Load image paths, labels, and domain info."""
        self.samples = []
        self.targets = []
        self.domain_labels = []

        # Build class list from all domains
        all_classes = set()
        for domain in self.selected_domains:
            domain_dir = self.root / domain
            if domain_dir.exists():
                for cls_dir in domain_dir.iterdir():
                    if cls_dir.is_dir():
                        all_classes.add(cls_dir.name)

        self.classes = sorted(list(all_classes))
        self.class_to_idx = {cls: idx for idx, cls in enumerate(self.classes)}
        self.domain_to_idx = {d: idx for idx, d in enumerate(self.selected_domains)}

        # Load samples from each domain
        for domain in self.selected_domains:
            domain_dir = self.root / domain
            if not domain_dir.exists():
                continue

            for cls_dir in domain_dir.iterdir():
                if not cls_dir.is_dir():
                    continue

                cls_name = cls_dir.name
                if cls_name not in self.class_to_idx:
                    continue

                for img_path in cls_dir.iterdir():
                    if img_path.suffix.lower() in ['.jpg', '.jpeg', '.png']:
                        self.samples.append(str(img_path))
                        self.targets.append(self.class_to_idx[cls_name])
                        self.domain_labels.append(self.domain_to_idx[domain])

        self.targets = np.array(self.targets)
        self.domain_labels = np.array(self.domain_labels)

        # Split train/test (80/20 by default)
        np.random.seed(42)  # For reproducibility
        n_samples = len(self.samples)
        indices = np.random.permutation(n_samples)
        split = int(0.8 * n_samples)

        if self.train:
            selected_indices = indices[:split]
        else:
            selected_indices = indices[split:]

        self.samples = [self.samples[i] for i in selected_indices]
        self.targets = self.targets[selected_indices]
        self.domain_labels = self.domain_labels[selected_indices]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        from PIL import Image

        img_path = self.samples[idx]
        target = self.targets[idx]
        domain = self.domain_labels[idx]

        img = Image.open(img_path).convert('RGB')

        if self.transform is not None:
            img = self.transform(img)

        return img, target, domain


class FederatedDataset:
    """
    Wrapper for federated data splits.

    Manages train, calibration, and test splits for each client.
    """

    def __init__(
        self,
        dataset: Dataset,
        client_indices: Dict[int, Dict[str, np.ndarray]],
        batch_size: int = 128,
        num_workers: int = 4,
    ):
        """
        Args:
            dataset: Base PyTorch dataset
            client_indices: Dict mapping client_id -> {'train': indices, 'cal': indices, 'test': indices}
            batch_size: Batch size for data loaders
            num_workers: Number of workers for data loading
        """
        self.dataset = dataset
        self.client_indices = client_indices
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.num_clients = len(client_indices)

    def get_client_loader(
        self,
        client_id: int,
        split: str = 'train',
        shuffle: Optional[bool] = None,
        batch_size: Optional[int] = None,
    ) -> DataLoader:
        """
        Get DataLoader for a specific client and split.

        Args:
            client_id: Client ID
            split: 'train', 'cal', or 'test'
            shuffle: Whether to shuffle (default: True for train, False otherwise)
            batch_size: Override default batch size

        Returns:
            DataLoader for the specified client/split
        """
        if client_id not in self.client_indices:
            raise ValueError(f"Client {client_id} not found. Available: {list(self.client_indices.keys())}")

        if split not in self.client_indices[client_id]:
            raise ValueError(f"Split {split} not found for client {client_id}")

        indices = self.client_indices[client_id][split]
        subset = Subset(self.dataset, indices)

        if shuffle is None:
            shuffle = (split == 'train')

        if batch_size is None:
            batch_size = self.batch_size

        return DataLoader(
            subset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=self.num_workers,
            pin_memory=True,
            drop_last=(split == 'train' and len(indices) > batch_size),
        )

    def get_client_data_sizes(self) -> Dict[int, Dict[str, int]]:
        """Get data sizes for each client and split."""
        sizes = {}
        for client_id, splits in self.client_indices.items():
            sizes[client_id] = {
                split: len(indices) for split, indices in splits.items()
            }
        return sizes

    def get_pooled_loader(
        self,
        split: str = 'test',
        batch_size: Optional[int] = None,
    ) -> DataLoader:
        """Get DataLoader with pooled data from all clients."""
        all_indices = []
        for client_id in self.client_indices:
            if split in self.client_indices[client_id]:
                all_indices.extend(self.client_indices[client_id][split])

        subset = Subset(self.dataset, all_indices)

        if batch_size is None:
            batch_size = self.batch_size

        return DataLoader(
            subset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
        )

    def get_client_metadata(self, client_id: int) -> Dict:
        """Get metadata for a client (size, label distribution, etc.)."""
        train_indices = self.client_indices[client_id].get('train', [])

        # Get targets for this client
        if hasattr(self.dataset, 'targets'):
            targets = np.array(self.dataset.targets)[train_indices]
        else:
            targets = np.array([self.dataset[i][1] for i in train_indices])

        # Compute label distribution
        num_classes = len(np.unique(np.array(self.dataset.targets)))
        label_counts = np.bincount(targets, minlength=num_classes)
        label_dist = label_counts / label_counts.sum()

        # Compute KL divergence from uniform
        uniform = np.ones(num_classes) / num_classes
        # Add small epsilon to avoid log(0)
        kl_div = np.sum(label_dist * np.log(label_dist + 1e-10) - label_dist * np.log(uniform))

        metadata = {
            'client_id': client_id,
            'train_size': len(train_indices),
            'cal_size': len(self.client_indices[client_id].get('cal', [])),
            'test_size': len(self.client_indices[client_id].get('test', [])),
            'label_distribution': label_dist,
            'label_skew': kl_div,
        }

        # Add domain info if available
        if hasattr(self.dataset, 'domain_labels'):
            domain_labels = np.array(self.dataset.domain_labels)[train_indices]
            metadata['domain'] = int(np.median(domain_labels))

        return metadata


def get_dataset_config(name: str) -> Dict:
    """Get configuration for a dataset."""
    name = name.lower()
    if name not in DATASET_CONFIGS:
        raise ValueError(f"Dataset {name} not supported. Choose from {list(DATASET_CONFIGS.keys())}")
    return DATASET_CONFIGS[name]
