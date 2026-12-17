"""Frozen LightGBM model with an explicit causal input/target contract."""
import importlib
import json
from pathlib import Path
import sys

import numpy as np

from ..artifacts import HERE, sha256, training_seeds, validate_forecast_sources
from ..config import VERSION


def lightgbm():
    dependency_path = HERE / '.deps'
    if dependency_path.exists() and str(dependency_path) not in sys.path:
        sys.path.insert(0, str(dependency_path))
    try:
        return importlib.import_module('lightgbm')
    except ImportError as error:
        raise RuntimeError('Install mfcscn/requirements.txt to mfcscn/.deps before training/loading LightGBM') from error


class Forecaster:
    def __init__(self, directory):
        self.directory = Path(directory).resolve()
        if not (self.directory / 'completed.json').is_file():
            raise ValueError('Predictor training has not completed')
        self.metadata = json.loads((self.directory / 'metadata.json').read_text())
        if self.metadata['version'] != VERSION:
            raise ValueError('Forecast version mismatch')
        if 'forecast_semantics_sha256' not in self.metadata:
            raise ValueError('Predictor lacks physical/statistical provenance; regenerate forecast data and model')
        validate_forecast_sources(self.metadata['forecast_semantics_sha256'])
        if self.metadata['model_sha256'] != sha256(self.directory / 'lightgbm.txt'):
            raise ValueError('Forecast model changed')
        training_seeds(self.metadata['all_data_seeds'])
        if set(self.metadata['fit_seeds']) & set(self.metadata['holdout_seeds']):
            raise ValueError('Forecast fit/holdout scenario leakage')
        if set(self.metadata['fit_seeds']) | set(self.metadata['holdout_seeds']) != set(self.metadata['all_data_seeds']):
            raise ValueError('Forecast seed partition mismatch')
        self.model = lightgbm().Booster(model_file=str(self.directory / 'lightgbm.txt'))
        self.digest = sha256(self.directory / 'metadata.json')

    def validate(self, config, dataset=None):
        for key in ('history_steps', 'forecast_horizon', 'grid_size', 'max_steps'):
            if self.metadata['config'][key] != getattr(config, key):
                raise ValueError('Forecaster/environment mismatch: ' + key)
        if dataset is not None and self.metadata['dataset']['sha256'] != dataset['sha256']:
            raise ValueError('Forecast and PPO use different trajectory data')

    def predict(self, statistics, horizon):
        if statistics.feature_names != self.metadata['feature_names']:
            raise ValueError('Forecast feature schema mismatch')
        prediction = self.model.predict(statistics.features(horizon), num_threads=1)
        if not np.isfinite(prediction).all():
            raise RuntimeError('Non-finite forecast')
        return np.maximum(prediction, 0.).astype(np.float32)


class ForecastErrors:
    """Score forecasts only once their future target has actually occurred."""
    def __init__(self, horizon):
        self.horizon = horizon
        self.pending = {}
        self.count = 0
        self.abs_error = self.square_error = 0.
        self.persistence_abs = self.persistence_square = 0.
        self.last_step = -1

    def observe(self, step, actual, prediction):
        if step != self.last_step + 1:
            raise ValueError('Forecast scoring requires one observation per physical step')
        self.last_step = step
        if step in self.pending:
            predicted, persistence = self.pending.pop(step)
            error, baseline = predicted - actual, persistence - actual
            self.count += len(actual)
            self.abs_error += float(np.abs(error).sum())
            self.square_error += float(np.square(error).sum())
            self.persistence_abs += float(np.abs(baseline).sum())
            self.persistence_square += float(np.square(baseline).sum())
        self.pending[step + self.horizon] = (prediction.copy(), actual.copy())

    def metrics(self):
        if not self.count:
            raise RuntimeError('Scene shorter than forecast horizon')
        return dict(forecast_targets=self.count, forecast_mae=self.abs_error / self.count,
                    forecast_rmse=(self.square_error / self.count)**.5,
                    persistence_mae=self.persistence_abs / self.count,
                    persistence_rmse=(self.persistence_square / self.count)**.5)
