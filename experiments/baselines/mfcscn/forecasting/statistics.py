"""Causal regional station pressure. Associations never constrain matching."""
from collections import deque
from dataclasses import dataclass

import numpy as np

from ..environment.physics import config as p
from ..environment.physics.core import EV, euclidean_distance

BASE_NAMES = ('workload', 'ev_occupied', 'unmatched_iev', 'recharge_occupied',
              'available_slots', 'active_ev', 'quasi', 'iev', 'entered', 'exited',
              'new_iev', 'matched', 'failed', 'available_mcs')


def normalized_position(pos):
    return [(float(pos[0]) - p.AREA_LON_MIN) / (p.AREA_LON_MAX - p.AREA_LON_MIN),
            (float(pos[1]) - p.AREA_LAT_MIN) / (p.AREA_LAT_MAX - p.AREA_LAT_MIN)]


@dataclass
class Snapshot:
    step: int
    rows: np.ndarray
    workload: np.ndarray
    grid: np.ndarray
    station_positions: np.ndarray


class StationStatistics:
    def __init__(self, history_steps=6, grid_size=5):
        self.history_steps, self.grid_size = int(history_steps), int(grid_size)
        if min(self.history_steps, self.grid_size) < 1:
            raise ValueError('Invalid history/grid size')
        self.history = deque(maxlen=self.history_steps)
        self.associations = {}
        self.previous = {}
        self.last_step = -1

    @staticmethod
    def nearest(pos, stations):
        return min(range(len(stations)), key=lambda i:
                   (euclidean_distance(*pos, *stations[i].pos), stations[i].id))

    def observe(self, world):
        if world.current_step != self.last_step + 1:
            raise RuntimeError('Statistics require exactly one observation per physical step')
        stations = sorted(world.FCSs, key=lambda f: f.id)
        n = len(stations)
        rows = np.zeros((n, len(BASE_NAMES)), dtype=np.float64)
        current = {}
        grid = np.zeros((self.grid_size, self.grid_size), dtype=np.float32)
        for ev in world.EVs:
            region = self.nearest(ev.pos, stations)
            state = dict(region=region, active=bool(ev.is_active), iev=bool(ev.is_iev),
                         matched=bool(ev.is_charged), failed=bool(ev.fail_charge))
            old = self.previous.get(ev.id)
            if ev.is_iev:
                self.associations.setdefault(ev.id, region)
                rows[self.associations[ev.id], 2] += 1
                xy = normalized_position(ev.pos)
                x, y = [int(np.clip(v * self.grid_size, 0, self.grid_size - 1)) for v in xy]
                grid[y, x] += 1
            else:
                self.associations.pop(ev.id, None)
            rows[region, 5] += ev.is_active
            rows[region, 6] += ev.is_quasi
            rows[region, 7] += ev.is_iev
            if old:
                # Count observed EV crossings, irrespective of charging state.
                if old['region'] != region:
                    rows[region, 8] += 1
                    rows[old['region'], 9] += 1
                rows[region, 10] += state['iev'] and not old['iev']
                rows[old['region'], 11] += state['matched'] and not old['matched']
                rows[old['region'], 12] += state['failed'] and not old['failed']
            current[ev.id] = state
        for i, f in enumerate(stations):
            rows[i, 1] = sum(isinstance(t, EV) for t in f.slot_target)
            rows[i, 3] = sum(t is not None and not isinstance(t, EV) for t in f.slot_target)
            rows[i, 4] = f.available_slots
            rows[i, 0] = (rows[i, 1] + rows[i, 2]) / f.capacity
        for m in world.MCSs:
            if m.is_idle and not (m.is_recharging or m.is_broken or m.is_energy_stranded):
                rows[self.nearest(m.pos, stations), 13] += 1
        self.previous, self.last_step = current, int(world.current_step)
        snapshot = Snapshot(self.last_step, rows.astype(np.float32), rows[:, 0].copy(), grid,
                            np.asarray([normalized_position(f.pos) for f in stations], np.float32))
        self.history.append(snapshot)
        if int(rows[:, 2].sum()) != sum(e.is_iev for e in world.EVs):
            raise RuntimeError('Virtual queue counted an EV more than once')
        return snapshot

    @property
    def feature_names(self):
        return ['station_x', 'station_y', 'scene_progress', 'valid_history_fraction'] + [
            f'lag{lag}_{name}' for lag in range(self.history_steps) for name in BASE_NAMES]

    def features(self, horizon):
        if not self.history:
            raise RuntimeError('Observe the reset scene first')
        latest = self.history[-1]
        columns = [latest.station_positions, np.full((len(latest.rows), 1), latest.step / horizon),
                   np.full((len(latest.rows), 1), len(self.history) / self.history_steps)]
        for lag in range(self.history_steps):
            item = self.history[max(0, len(self.history) - 1 - lag)]
            columns.append(item.rows)
        return np.concatenate(columns, axis=1).astype(np.float32)
