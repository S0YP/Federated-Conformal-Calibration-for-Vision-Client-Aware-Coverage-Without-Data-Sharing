#!/usr/bin/env python3
"""
Sanity check script to validate the FCC implementation.

Run this before full experiments to catch any issues early.
"""

import sys
import time
from pathlib import Path

# Add parent to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import torch


def check_imports():
    """Check all required imports work."""
    print("Checking imports...")
    try:
        from data import get_dataset, FederatedDataset, create_federated_splits
        from data.datasets import get_dataset_config
        from models import get_model
        from models.utils import get_device
        from federated.client import FederatedClient
        from federated.server import FederatedServer
        from calibration.metrics import compute_ece, compute_nll, compute_coverage
        from calibration.baselines import (
            Uncalibrated, GlobalTemperatureScaling,
            PerClientTemperatureScaling, PerClientConformal
        )
        from calibration.fcc import ClientFCC, ServerFCC, FCCCalibrator
        from utils.seeding import set_all_seeds
        from utils.stats import compute_statistics, paired_t_test
        print("  ✓ All imports successful")
        return True
    except Exception as e:
        print(f"  ✗ Import failed: {e}")
        return False


def check_data_loading():
    """Check data loading and partitioning."""
    print("\nChecking data loading...")
    try:
        from data import get_dataset, FederatedDataset, create_federated_splits
        from utils.seeding import set_all_seeds

        set_all_seeds(42)

        # Load CIFAR-10 (small, fast)
        dataset = get_dataset('cifar10', data_dir='./data', train=True, download=True)
        print(f"  ✓ Loaded CIFAR-10: {len(dataset)} samples")

        # Create federated splits (small for quick test)
        splits = create_federated_splits(
            dataset=dataset,
            num_clients=5,
            alpha=0.3,
            calibration_split=0.1,
            test_split=0.2,
            seed=42,
        )
        print(f"  ✓ Created {len(splits)} client splits")

        # Check split sizes
        for cid in range(min(3, len(splits))):
            train_size = len(splits[cid]['train'])
            cal_size = len(splits[cid]['cal'])
            test_size = len(splits[cid]['test'])
            print(f"    Client {cid}: train={train_size}, cal={cal_size}, test={test_size}")

        # Create FederatedDataset
        fed_data = FederatedDataset(dataset, splits, batch_size=32)
        print(f"  ✓ Created FederatedDataset")

        # Test data loader
        loader = fed_data.get_client_loader(0, split='train')
        batch = next(iter(loader))
        print(f"  ✓ Data loader works: batch shape = {batch[0].shape}")

        return True
    except Exception as e:
        print(f"  ✗ Data loading failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def check_model():
    """Check model creation and forward pass."""
    print("\nChecking model...")
    try:
        from models import get_model
        from models.utils import get_device, count_parameters

        device = get_device('cpu')  # Use CPU for quick check

        # Create ResNet-18 (smaller, faster)
        model = get_model('resnet18', num_classes=10, pretrained=False)
        model = model.to(device)
        print(f"  ✓ Created ResNet-18: {count_parameters(model):,} params")

        # Forward pass
        x = torch.randn(4, 3, 32, 32, device=device)
        with torch.no_grad():
            logits = model(x)
        print(f"  ✓ Forward pass: input={x.shape}, output={logits.shape}")

        # Check output shape
        assert logits.shape == (4, 10), f"Wrong output shape: {logits.shape}"

        # Check probabilities
        probs = model.get_probabilities(x)
        assert probs.shape == (4, 10), f"Wrong probs shape: {probs.shape}"
        assert torch.allclose(probs.sum(dim=1), torch.ones(4, device=device), atol=1e-5)
        print(f"  ✓ Probability computation works")

        return True
    except Exception as e:
        print(f"  ✗ Model check failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def check_calibration_metrics():
    """Check calibration metric computation."""
    print("\nChecking calibration metrics...")
    try:
        from calibration.metrics import (
            compute_ece, compute_nll, compute_coverage,
            compute_set_size, compute_reliability_diagram
        )

        # Create synthetic data
        np.random.seed(42)
        n_samples = 100
        n_classes = 10

        # Well-calibrated predictions
        probs = np.random.dirichlet(np.ones(n_classes) * 2, n_samples)
        labels = np.random.randint(0, n_classes, n_samples)

        # Compute ECE
        ece = compute_ece(probs, labels)
        print(f"  ✓ ECE = {ece:.2f}% (expected: moderate)")
        assert 0 <= ece <= 100, f"ECE out of range: {ece}"

        # Compute NLL
        nll = compute_nll(probs, labels)
        print(f"  ✓ NLL = {nll:.3f} (expected: ~2.3 for random)")
        assert nll >= 0, f"NLL negative: {nll}"

        # Compute coverage
        coverage = compute_coverage(probs, labels, threshold=0.1)
        print(f"  ✓ Coverage = {coverage:.2%} at threshold 0.1")
        assert 0 <= coverage <= 1, f"Coverage out of range: {coverage}"

        # Compute set size
        size_stats = compute_set_size(probs, threshold=0.1)
        print(f"  ✓ Set size = {size_stats['mean']:.2f} (avg)")
        assert size_stats['mean'] >= 0, f"Set size negative: {size_stats['mean']}"

        # Reliability diagram
        rel_data = compute_reliability_diagram(probs, labels)
        print(f"  ✓ Reliability diagram: {len(rel_data['bin_centers'])} bins")

        return True
    except Exception as e:
        print(f"  ✗ Metrics check failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def check_calibration_methods():
    """Check baseline calibration methods."""
    print("\nChecking calibration methods...")
    try:
        from calibration.baselines import (
            Uncalibrated, GlobalTemperatureScaling,
            PerClientTemperatureScaling, PerClientConformal
        )
        from calibration.metrics import compute_ece

        # Create synthetic data
        np.random.seed(42)
        n_samples = 100
        n_classes = 10

        # Overconfident logits
        logits = np.random.randn(n_samples, n_classes) * 3
        labels = np.random.randint(0, n_classes, n_samples)

        # Uncalibrated
        uncal = Uncalibrated()
        probs_uncal = uncal.calibrate(logits)
        ece_uncal = compute_ece(probs_uncal, labels)
        print(f"  ✓ Uncalibrated: ECE = {ece_uncal:.2f}%")

        # Global TS
        global_ts = GlobalTemperatureScaling()
        global_ts.fit(logits, labels)
        probs_ts = global_ts.calibrate(logits)
        ece_ts = compute_ece(probs_ts, labels)
        print(f"  ✓ Global TS: temp={global_ts.temperature:.3f}, ECE = {ece_ts:.2f}%")

        # PCP
        pcp = PerClientConformal(target_coverage=0.90)
        client_probs = {0: probs_uncal}
        client_labels = {0: labels}
        pcp.fit(client_probs, client_labels)
        threshold = pcp.get_threshold(0)
        print(f"  ✓ PCP: threshold = {threshold:.3f}")

        return True
    except Exception as e:
        print(f"  ✗ Calibration methods check failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def check_fcc():
    """Check FCC implementation."""
    print("\nChecking FCC implementation...")
    try:
        from calibration.fcc import ClientFCC, ServerFCC, FCCCalibrator

        # Create synthetic data for 3 clients
        np.random.seed(42)
        n_classes = 10

        client_probs = {}
        client_labels = {}

        for cid in range(3):
            n = np.random.randint(50, 150)
            probs = np.random.dirichlet(np.ones(n_classes) * 2, n)
            labels = np.random.randint(0, n_classes, n)
            client_probs[cid] = probs
            client_labels[cid] = labels

        # Test ClientFCC
        client_fcc = ClientFCC(client_id=0, config={'enable_ldp': False})
        summary = client_fcc.compute_and_get_summary(client_probs[0], client_labels[0])
        print(f"  ✓ ClientFCC: {len(summary['quantiles'])} quantiles, n={summary['n_samples']}")

        # Test ServerFCC
        summaries = []
        for cid in range(3):
            client = ClientFCC(client_id=cid, config={'enable_ldp': False})
            summaries.append(client.compute_and_get_summary(client_probs[cid], client_labels[cid]))

        server_fcc = ServerFCC(config={'target_coverage': 0.90, 'blend_lambda': 0.6})
        server_fcc.receive_summaries(summaries)
        server_fcc.compute_weights()
        fused = server_fcc.fuse_quantiles()
        thresholds = server_fcc.compute_thresholds()

        print(f"  ✓ ServerFCC: fused {len(fused)} quantiles")
        print(f"    Thresholds: {[f'{t:.3f}' for t in thresholds.values()]}")

        # Test FCCCalibrator
        calibrator = FCCCalibrator(config={'target_coverage': 0.90})
        card = calibrator.calibrate(client_probs, client_labels)
        print(f"  ✓ FCCCalibrator: card has {len(card)} fields")

        return True
    except Exception as e:
        print(f"  ✗ FCC check failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def check_federated_training_quick():
    """Quick check of federated training loop (1 round)."""
    print("\nChecking federated training (quick)...")
    try:
        from data import get_dataset, FederatedDataset, create_federated_splits
        from models import get_model
        from models.utils import get_device
        from federated.client import FederatedClient
        from federated.server import FederatedServer
        from utils.seeding import set_all_seeds

        set_all_seeds(42)
        device = get_device('cpu')

        # Small setup
        dataset = get_dataset('cifar10', data_dir='./data', train=True, download=True)

        # Use subset for speed
        from torch.utils.data import Subset
        indices = list(range(500))  # Only 500 samples
        subset = Subset(dataset, indices)
        subset.targets = [dataset.targets[i] for i in indices]

        splits = create_federated_splits(
            dataset=subset,
            num_clients=3,
            alpha=0.3,
            seed=42,
        )

        fed_data = FederatedDataset(subset, splits, batch_size=32)

        # Small model
        model = get_model('resnet18', num_classes=10, pretrained=False)

        # Server
        server = FederatedServer(
            model=model,
            num_clients=3,
            participation_rate=1.0,
            device=device,
        )

        # Single client training step
        client = FederatedClient(
            client_id=0,
            model=model,
            train_loader=fed_data.get_client_loader(0, 'train'),
            device=device,
            config={'local_epochs': 1, 'lr': 0.01},
        )

        # Initial weights
        client.set_weights(server.get_global_weights())

        # Train
        start = time.time()
        metrics = client.train_local(epochs=1)
        elapsed = time.time() - start

        print(f"  ✓ Local training: loss={metrics['loss']:.4f}, acc={metrics['accuracy']:.4f}")
        print(f"    Time: {elapsed:.2f}s")

        return True
    except Exception as e:
        print(f"  ✗ Federated training check failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def estimate_full_runtime():
    """Estimate runtime for full experiments."""
    print("\nEstimating full experiment runtime...")

    # Rough estimates based on typical hardware
    estimates = {
        'Training 1 round (ResNet-50, CIFAR-100, 50 clients)': '~30s',
        'Training 250 rounds': '~2 hours',
        'Calibration evaluation': '~5 minutes',
        'Full experiment (1 seed)': '~2.5 hours',
        'Full experiment (5 seeds)': '~12 hours',
    }

    for task, time_est in estimates.items():
        print(f"  {task}: {time_est}")

    print("\n  Note: GPU significantly reduces training time (~4x faster)")


def run_sanity_check(quick: bool = True):
    """Run all sanity checks."""
    print("=" * 60)
    print("FCC Implementation Sanity Check")
    print("=" * 60)

    start_time = time.time()
    results = {}

    # Run checks
    results['imports'] = check_imports()
    results['data'] = check_data_loading()
    results['model'] = check_model()
    results['metrics'] = check_calibration_metrics()
    results['baselines'] = check_calibration_methods()
    results['fcc'] = check_fcc()

    if not quick:
        results['training'] = check_federated_training_quick()

    elapsed = time.time() - start_time

    # Summary
    print("\n" + "=" * 60)
    print("SANITY CHECK SUMMARY")
    print("=" * 60)

    all_passed = True
    for check, passed in results.items():
        status = "✓ PASS" if passed else "✗ FAIL"
        print(f"  {check:<20} {status}")
        if not passed:
            all_passed = False

    print(f"\nTotal time: {elapsed:.1f}s")

    if all_passed:
        print("\n✓ All checks passed! Ready for experiments.")
        estimate_full_runtime()
    else:
        print("\n✗ Some checks failed. Please fix issues before running experiments.")

    return all_passed


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='FCC Sanity Check')
    parser.add_argument('--quick', action='store_true', default=True,
                        help='Quick check (skip slow training test)')
    parser.add_argument('--full', action='store_true',
                        help='Full check (includes training test)')

    args = parser.parse_args()

    quick = not args.full

    success = run_sanity_check(quick=quick)
    sys.exit(0 if success else 1)
