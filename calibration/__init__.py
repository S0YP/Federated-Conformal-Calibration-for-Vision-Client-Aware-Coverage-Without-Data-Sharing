"""Calibration methods and metrics."""

from .metrics import (
    compute_ece,
    compute_nll,
    compute_coverage,
    compute_set_size,
    compute_reliability_diagram,
)
from .baselines import (
    Uncalibrated,
    GlobalTemperatureScaling,
    PerClientTemperatureScaling,
    PerClientConformal,
)
from .fcc import (
    ClientFCC,
    ServerFCC,
    FCCCalibrator,
)

__all__ = [
    # Metrics
    'compute_ece',
    'compute_nll',
    'compute_coverage',
    'compute_set_size',
    'compute_reliability_diagram',
    # Baselines
    'Uncalibrated',
    'GlobalTemperatureScaling',
    'PerClientTemperatureScaling',
    'PerClientConformal',
    # FCC
    'ClientFCC',
    'ServerFCC',
    'FCCCalibrator',
]
