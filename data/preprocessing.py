"""Data preprocessing and augmentation utilities."""

from typing import Dict, Tuple, Optional
import torchvision.transforms as transforms


# Normalization parameters for each dataset
NORMALIZE_PARAMS = {
    'cifar10': {
        'mean': (0.4914, 0.4822, 0.4465),
        'std': (0.2470, 0.2435, 0.2616),
    },
    'cifar100': {
        'mean': (0.5071, 0.4867, 0.4408),
        'std': (0.2675, 0.2565, 0.2761),
    },
    'tiny-imagenet': {
        'mean': (0.485, 0.456, 0.406),
        'std': (0.229, 0.224, 0.225),
    },
    'domainnet': {
        'mean': (0.485, 0.456, 0.406),
        'std': (0.229, 0.224, 0.225),
    },
    'imagenet': {
        'mean': (0.485, 0.456, 0.406),
        'std': (0.229, 0.224, 0.225),
    },
}


def get_normalize_params(dataset_name: str) -> Dict[str, Tuple[float, ...]]:
    """Get normalization parameters for a dataset."""
    dataset_name = dataset_name.lower()
    if dataset_name not in NORMALIZE_PARAMS:
        # Default to ImageNet normalization
        return NORMALIZE_PARAMS['imagenet']
    return NORMALIZE_PARAMS[dataset_name]


def get_transforms(
    dataset_name: str,
    train: bool = True,
    image_size: Optional[int] = None,
) -> transforms.Compose:
    """
    Get transforms for a dataset.

    Args:
        dataset_name: Name of the dataset
        train: Whether to get training transforms (with augmentation)
        image_size: Override default image size

    Returns:
        Composed transforms
    """
    dataset_name = dataset_name.lower()
    norm_params = get_normalize_params(dataset_name)

    # Default image sizes
    default_sizes = {
        'cifar10': 32,
        'cifar100': 32,
        'tiny-imagenet': 64,
        'domainnet': 224,
    }

    if image_size is None:
        image_size = default_sizes.get(dataset_name, 224)

    if dataset_name in ['cifar10', 'cifar100']:
        return get_cifar_transforms(train, norm_params)
    elif dataset_name == 'tiny-imagenet':
        return get_tiny_imagenet_transforms(train, norm_params)
    elif dataset_name == 'domainnet':
        return get_domainnet_transforms(train, norm_params, image_size)
    else:
        return get_default_transforms(train, norm_params, image_size)


def get_cifar_transforms(
    train: bool,
    norm_params: Dict[str, Tuple[float, ...]],
) -> transforms.Compose:
    """Get transforms for CIFAR-10/100."""
    if train:
        return transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(norm_params['mean'], norm_params['std']),
        ])
    else:
        return transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(norm_params['mean'], norm_params['std']),
        ])


def get_tiny_imagenet_transforms(
    train: bool,
    norm_params: Dict[str, Tuple[float, ...]],
) -> transforms.Compose:
    """Get transforms for Tiny ImageNet."""
    if train:
        return transforms.Compose([
            transforms.RandomCrop(64, padding=8),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
            transforms.ToTensor(),
            transforms.Normalize(norm_params['mean'], norm_params['std']),
        ])
    else:
        return transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(norm_params['mean'], norm_params['std']),
        ])


def get_domainnet_transforms(
    train: bool,
    norm_params: Dict[str, Tuple[float, ...]],
    image_size: int = 224,
) -> transforms.Compose:
    """Get transforms for DomainNet."""
    if train:
        return transforms.Compose([
            transforms.Resize(256),
            transforms.RandomCrop(image_size),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
            transforms.ToTensor(),
            transforms.Normalize(norm_params['mean'], norm_params['std']),
        ])
    else:
        return transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(norm_params['mean'], norm_params['std']),
        ])


def get_default_transforms(
    train: bool,
    norm_params: Dict[str, Tuple[float, ...]],
    image_size: int = 224,
) -> transforms.Compose:
    """Get default transforms for general image datasets."""
    if train:
        return transforms.Compose([
            transforms.Resize(int(image_size * 1.14)),  # 256 for 224
            transforms.RandomCrop(image_size),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(norm_params['mean'], norm_params['std']),
        ])
    else:
        return transforms.Compose([
            transforms.Resize(int(image_size * 1.14)),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(norm_params['mean'], norm_params['std']),
        ])


def get_vit_transforms(
    train: bool,
    image_size: int = 224,
) -> transforms.Compose:
    """Get transforms specifically for Vision Transformer models."""
    norm_params = NORMALIZE_PARAMS['imagenet']

    if train:
        return transforms.Compose([
            transforms.Resize(image_size, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.RandomCrop(image_size),
            transforms.RandomHorizontalFlip(),
            transforms.RandAugment(num_ops=2, magnitude=9),
            transforms.ToTensor(),
            transforms.Normalize(norm_params['mean'], norm_params['std']),
        ])
    else:
        return transforms.Compose([
            transforms.Resize(image_size, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(norm_params['mean'], norm_params['std']),
        ])
