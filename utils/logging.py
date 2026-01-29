"""Logging utilities for experiments."""

import logging
import sys
from pathlib import Path
from typing import Optional, Dict, Any
from datetime import datetime
import json


# Global logger registry
_loggers = {}


def setup_logger(
    name: str = 'fcc',
    log_dir: Optional[str] = None,
    level: str = 'INFO',
    console: bool = True,
    file: bool = True,
) -> logging.Logger:
    """
    Set up a logger with console and file handlers.

    Args:
        name: Logger name
        log_dir: Directory for log files
        level: Logging level (DEBUG, INFO, WARNING, ERROR)
        console: Whether to log to console
        file: Whether to log to file

    Returns:
        Configured logger
    """
    if name in _loggers:
        return _loggers[name]

    logger = logging.getLogger(name)
    logger.setLevel(getattr(logging, level.upper()))
    logger.handlers = []  # Clear existing handlers

    # Formatter
    formatter = logging.Formatter(
        '%(asctime)s | %(name)s | %(levelname)s | %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )

    # Console handler
    if console:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)

    # File handler
    if file and log_dir:
        log_dir = Path(log_dir)
        log_dir.mkdir(parents=True, exist_ok=True)

        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        log_file = log_dir / f'{name}_{timestamp}.log'

        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    _loggers[name] = logger
    return logger


def get_logger(name: str = 'fcc') -> logging.Logger:
    """Get existing logger or create new one."""
    if name in _loggers:
        return _loggers[name]
    return setup_logger(name)


class MetricsLogger:
    """Logger for experiment metrics with CSV and JSON support."""

    def __init__(
        self,
        log_dir: str,
        experiment_name: str = 'experiment',
    ):
        """
        Initialize metrics logger.

        Args:
            log_dir: Directory for log files
            experiment_name: Name of the experiment
        """
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.experiment_name = experiment_name

        # CSV file for metrics
        self.csv_path = self.log_dir / f'{experiment_name}_metrics.csv'
        self.csv_initialized = False

        # JSON file for full results
        self.json_path = self.log_dir / f'{experiment_name}_results.json'
        self.results = {
            'experiment_name': experiment_name,
            'start_time': datetime.now().isoformat(),
            'metrics': [],
        }

    def log_metrics(
        self,
        metrics: Dict[str, Any],
        step: Optional[int] = None,
    ):
        """
        Log metrics for a step.

        Args:
            metrics: Dictionary of metric names and values
            step: Step/round number
        """
        if step is not None:
            metrics['step'] = step
        metrics['timestamp'] = datetime.now().isoformat()

        # Append to results
        self.results['metrics'].append(metrics)

        # Write to CSV
        self._write_csv(metrics)

        # Save JSON (overwrite)
        self._save_json()

    def _write_csv(self, metrics: Dict[str, Any]):
        """Write metrics to CSV file."""
        import csv

        # Filter to scalar values
        scalar_metrics = {
            k: v for k, v in metrics.items()
            if isinstance(v, (int, float, str, bool))
        }

        if not self.csv_initialized:
            # Write header
            with open(self.csv_path, 'w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=scalar_metrics.keys())
                writer.writeheader()
            self.csv_initialized = True

        # Append row
        with open(self.csv_path, 'a', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=scalar_metrics.keys())
            writer.writerow(scalar_metrics)

    def _save_json(self):
        """Save results to JSON file."""
        with open(self.json_path, 'w') as f:
            json.dump(self.results, f, indent=2, default=str)

    def log_config(self, config: Dict[str, Any]):
        """Log experiment configuration."""
        self.results['config'] = config
        self._save_json()

    def log_final_results(self, results: Dict[str, Any]):
        """Log final experiment results."""
        self.results['final_results'] = results
        self.results['end_time'] = datetime.now().isoformat()
        self._save_json()

    def get_best_metrics(self, metric_name: str, mode: str = 'max') -> Dict:
        """Get step with best value of specified metric."""
        if not self.results['metrics']:
            return {}

        valid_metrics = [
            m for m in self.results['metrics']
            if metric_name in m and isinstance(m[metric_name], (int, float))
        ]

        if not valid_metrics:
            return {}

        if mode == 'max':
            return max(valid_metrics, key=lambda x: x[metric_name])
        else:
            return min(valid_metrics, key=lambda x: x[metric_name])


class TensorBoardLogger:
    """Wrapper for TensorBoard logging."""

    def __init__(self, log_dir: str, experiment_name: str = 'experiment'):
        """
        Initialize TensorBoard logger.

        Args:
            log_dir: Directory for tensorboard logs
            experiment_name: Name of the experiment
        """
        try:
            from torch.utils.tensorboard import SummaryWriter
            self.writer = SummaryWriter(
                log_dir=Path(log_dir) / 'tensorboard' / experiment_name
            )
            self.enabled = True
        except ImportError:
            self.writer = None
            self.enabled = False
            print("TensorBoard not available. Install with: pip install tensorboard")

    def log_scalar(self, tag: str, value: float, step: int):
        """Log a scalar value."""
        if self.enabled:
            self.writer.add_scalar(tag, value, step)

    def log_scalars(self, main_tag: str, tag_scalar_dict: Dict[str, float], step: int):
        """Log multiple scalars."""
        if self.enabled:
            self.writer.add_scalars(main_tag, tag_scalar_dict, step)

    def log_histogram(self, tag: str, values, step: int):
        """Log a histogram."""
        if self.enabled:
            self.writer.add_histogram(tag, values, step)

    def log_image(self, tag: str, image, step: int):
        """Log an image."""
        if self.enabled:
            self.writer.add_image(tag, image, step)

    def log_figure(self, tag: str, figure, step: int):
        """Log a matplotlib figure."""
        if self.enabled:
            self.writer.add_figure(tag, figure, step)

    def log_text(self, tag: str, text: str, step: int):
        """Log text."""
        if self.enabled:
            self.writer.add_text(tag, text, step)

    def close(self):
        """Close the writer."""
        if self.enabled:
            self.writer.close()


class WandBLogger:
    """Wrapper for Weights & Biases logging."""

    def __init__(
        self,
        project: str,
        experiment_name: str,
        config: Optional[Dict] = None,
        enabled: bool = True,
    ):
        """
        Initialize W&B logger.

        Args:
            project: W&B project name
            experiment_name: Name of this run
            config: Experiment configuration
            enabled: Whether to enable W&B logging
        """
        self.enabled = enabled

        if enabled:
            try:
                import wandb
                wandb.init(
                    project=project,
                    name=experiment_name,
                    config=config,
                )
                self.wandb = wandb
            except ImportError:
                self.enabled = False
                print("W&B not available. Install with: pip install wandb")
            except Exception as e:
                self.enabled = False
                print(f"W&B initialization failed: {e}")

    def log(self, metrics: Dict[str, Any], step: Optional[int] = None):
        """Log metrics to W&B."""
        if self.enabled:
            self.wandb.log(metrics, step=step)

    def log_summary(self, metrics: Dict[str, Any]):
        """Log summary metrics."""
        if self.enabled:
            for key, value in metrics.items():
                self.wandb.summary[key] = value

    def finish(self):
        """Finish the W&B run."""
        if self.enabled:
            self.wandb.finish()


class ExperimentLogger:
    """Combined logger supporting multiple backends."""

    def __init__(
        self,
        log_dir: str,
        experiment_name: str,
        config: Optional[Dict] = None,
        use_tensorboard: bool = True,
        use_wandb: bool = False,
        wandb_project: str = 'fcc-experiments',
    ):
        """
        Initialize combined experiment logger.

        Args:
            log_dir: Directory for logs
            experiment_name: Name of the experiment
            config: Experiment configuration
            use_tensorboard: Whether to use TensorBoard
            use_wandb: Whether to use W&B
            wandb_project: W&B project name
        """
        self.log_dir = Path(log_dir)
        self.experiment_name = experiment_name

        # Text logger
        self.logger = setup_logger(
            name=experiment_name,
            log_dir=log_dir,
            level='INFO',
        )

        # Metrics logger
        self.metrics = MetricsLogger(log_dir, experiment_name)

        # TensorBoard
        self.tb = None
        if use_tensorboard:
            self.tb = TensorBoardLogger(log_dir, experiment_name)

        # W&B
        self.wandb = None
        if use_wandb:
            self.wandb = WandBLogger(wandb_project, experiment_name, config)

        # Log config
        if config:
            self.metrics.log_config(config)
            self.info(f"Config: {config}")

    def info(self, msg: str):
        """Log info message."""
        self.logger.info(msg)

    def warning(self, msg: str):
        """Log warning message."""
        self.logger.warning(msg)

    def error(self, msg: str):
        """Log error message."""
        self.logger.error(msg)

    def debug(self, msg: str):
        """Log debug message."""
        self.logger.debug(msg)

    def log_metrics(
        self,
        metrics: Dict[str, Any],
        step: int,
        prefix: str = '',
    ):
        """Log metrics to all backends."""
        if prefix:
            metrics = {f"{prefix}/{k}": v for k, v in metrics.items()}

        # CSV/JSON
        self.metrics.log_metrics(metrics, step)

        # TensorBoard
        if self.tb:
            for key, value in metrics.items():
                if isinstance(value, (int, float)):
                    self.tb.log_scalar(key, value, step)

        # W&B
        if self.wandb:
            self.wandb.log(metrics, step)

    def log_round(
        self,
        round_num: int,
        global_metrics: Dict[str, float],
        client_metrics: Optional[Dict[int, Dict[str, float]]] = None,
    ):
        """Log metrics for a federated round."""
        # Log global metrics
        self.log_metrics(global_metrics, round_num, prefix='global')

        # Log summary
        self.info(
            f"Round {round_num}: "
            f"Acc={global_metrics.get('accuracy', 0):.4f}, "
            f"Loss={global_metrics.get('loss', 0):.4f}"
        )

        # Log client metrics summary
        if client_metrics:
            accs = [m.get('accuracy', 0) for m in client_metrics.values()]
            self.log_metrics({
                'client_acc_mean': sum(accs) / len(accs),
                'client_acc_min': min(accs),
                'client_acc_max': max(accs),
            }, round_num, prefix='clients')

    def finish(self, final_results: Optional[Dict] = None):
        """Finish logging."""
        if final_results:
            self.metrics.log_final_results(final_results)

        if self.tb:
            self.tb.close()

        if self.wandb:
            if final_results:
                self.wandb.log_summary(final_results)
            self.wandb.finish()

        self.info("Experiment finished")
