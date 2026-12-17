"""Reuse frozen statistics on canonical physics, adapting only EV slot tags."""
from types import SimpleNamespace
from .. import bootstrap
from core import EV
from ..environment.physics.core import EV as CollectorEV
from .statistics import StationStatistics
from .model import Forecaster, ForecastErrors
from ..config import Config as ForecastConfig
from ..artifacts import dataset_identity


class RegionalStatistics(StationStatistics):
    def observe(self, world):
        marker = object.__new__(CollectorEV)
        stations = [SimpleNamespace(
            id=f.id, pos=f.pos, capacity=f.capacity, available_slots=f.available_slots,
            slot_target=[marker if isinstance(t, EV) else t for t in f.slot_target])
            for f in world.FCSs]
        view = SimpleNamespace(current_step=world.current_step, FCSs=stations,
                               MCSs=world.MCSs, EVs=world.EVs)
        return super().observe(view)


def load_forecaster(directory=None):
    result = Forecaster(directory or bootstrap.FORECASTER)
    result.validate(ForecastConfig(), dataset_identity())
    return result


class ForecastSession:
    """One causal history/cache per scenario; predict exactly once per step."""
    def __init__(self, world, forecaster):
        self.forecaster = forecaster
        self.statistics = RegionalStatistics(6, 5)
        self.errors = ForecastErrors(2)
        self.step = -1
        self.advance(world)

    def advance(self, world):
        if world.current_step == self.step:
            return self.prediction
        if world.current_step != self.step + 1:
            raise RuntimeError('Forecast history skipped a physical step')
        snapshot = self.statistics.observe(world)
        self.prediction = self.forecaster.predict(self.statistics, 200)
        self.errors.observe(snapshot.step, snapshot.workload, self.prediction)
        self.step = snapshot.step
        return self.prediction
