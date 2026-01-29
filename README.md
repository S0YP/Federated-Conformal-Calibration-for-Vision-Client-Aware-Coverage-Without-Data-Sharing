# Federated Conformal Calibration for Vision: Client-Aware Coverage Without Data Sharing

Post-hoc calibration for federated learning that produces client-specific confidence thresholds without sharing raw data. Clients send lightweight quantile sketches (~48 bytes) to a server, which fuses them and returns per-client thresholds that achieve approximate conformal coverage.

## What it does

In federated settings, model confidence is often miscalibrated and varies wildly across clients due to label/domain skew. FCC fixes this by:

1. Each client computes quantiles of nonconformity scores (`s = 1 - p_true`) on local calibration data
2. Server aggregates these via weighted trimmed quantile fusion
3. Server returns blended thresholds that trade off global and local calibration

No images or gradients leave the client. Communication is <1KB per client.

Requires Python 3.9+, PyTorch 2.0+.

## Usage

### Basic

```python
from calibration.fcc import FCCCalibrator

config = {
    'blend_lambda': 0.6,     # 0=local only, 1=global only
    'trim_kappa': 0.05,      # trimming fraction
    'cushion_beta': 0.03,    # small-sample correction
    'target_coverage': 0.90,
}

calibrator = FCCCalibrator(config)
card = calibrator.calibrate(
    client_probabilities={0: probs_0, 1: probs_1, ...},  # {client_id: [N, C]}
    client_labels={0: labels_0, 1: labels_1, ...},       # {client_id: [N]}
)

# at inference
results = calibrator.predict_with_calibration(logits, client_id=0)
# -> {probabilities, predictions, prediction_sets, set_sizes, threshold, ...}
```

### With federated data loaders

```python
from calibration.fcc import run_fcc_calibration
from data import get_dataset, FederatedDataset, create_federated_splits

dataset = get_dataset('cifar100', data_dir='./data', train=True)
splits = create_federated_splits(
    dataset, num_clients=50, alpha=0.3, calibration_split=0.1, seed=42
)
fed_data = FederatedDataset(dataset, splits, batch_size=128)

card = run_fcc_calibration(model, fed_data, config, device)
```

### Client/server separately

```python
from calibration.fcc import ClientFCC, ServerFCC

# client side
client = ClientFCC(client_id=0, config=config)
summary = client.compute_and_get_summary(probs, labels)
# summary is ~48 bytes: {client_id, n_samples, quantiles}

# server side
server = ServerFCC(config)
server.receive_summaries([summary_0, summary_1, ...])
server.compute_weights()
server.fuse_quantiles()
server.compute_thresholds()
card = server.create_calibration_card()
```

## Running experiments

```bash
# full run
python experiments/run_experiments.py --config configs/default.yaml

# quick test
python experiments/run_experiments.py --config configs/quick_test.yaml

# custom
python experiments/run_experiments.py \
    --dataset cifar100 \
    --backbone resnet50 \
    --num_clients 50 \
    --dirichlet_alpha 0.3
```

## Configuration

See `configs/default.yaml`. Key parameters:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `blend_lambda` | 0.6 | Global-local tradeoff for thresholds |
| `trim_kappa` | 0.05 | Fraction trimmed in weighted quantile |
| `cushion_beta` | 0.03 | Coverage cushion for small samples (γ = β/√n) |
| `weight_rho` | 0.75 | Client size weighting exponent |
| `target_coverage` | 0.90 | Target conformal coverage |
| `privacy.epsilon` | 2.0 | LDP budget (set `enable_ldp: true`) |

