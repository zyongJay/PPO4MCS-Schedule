"""Change reset-time energy only, preserving original construction/trajectories."""
import hashlib
import json
from unittest.mock import patch

import numpy as np


def install(mean, deviation):
    import world as source
    from experiments.baselines.common import environment
    original = environment.World
    if (source.EV_POWER_MEAN, source.EV_POWER_STD) != (40, 16):
        raise ValueError('Expected unchanged native construction distribution')

    class EnergyWorld(original):
        def reset_world(self):
            # Constructor selection uses energy to filter tracks. Keeping it
            # at40/16 prevents a different EV population in every grid cell.
            # Each real episode already calls reset, so intervene there only.
            with patch.multiple(source, EV_POWER_MEAN=mean, EV_POWER_STD=deviation):
                super().reset_world()
            values = np.asarray([ev.remain for ev in self.EVs], dtype=np.float64)
            data = dict(
                mcs=[(m.id, m.pos) for m in self.MCSs],
                fcs=[(f.id, f.pos, f.num_slots) for f in self.FCSs],
                ev=[(e.id, e.pos, e.total_distance, e.track, e.track_index)
                    for e in self.EVs])
            geometry_hash = hashlib.sha256(json.dumps(
                data, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
            self.electricity_initial_snapshot = dict(
                exogenous_sha256=geometry_hash, remaining_kwh=values.tolist(),
                initial_energy_mean_kwh=float(values.mean()),
                initial_energy_std_kwh=float(values.std()),
                initial_energy_min_kwh=float(values.min()),
                initial_energy_max_kwh=float(values.max()),
                initial_energy_negative_count=int((values < 0).sum()),
                initial_energy_over_capacity_count=int((values > 60).sum()))
            if (source.EV_POWER_MEAN, source.EV_POWER_STD) != (40, 16):
                raise ValueError('Reset intervention leaked outside its scope')

    environment.World = EnergyWorld
    return dict(version='paired_reset_energy_only_v1', mean_kwh=mean, std_kwh=deviation,
                constructor_distribution=dict(mean=40, std=16),
                episode_distribution='unclipped_normal', pairing='same_standard_normal_draws',
                scope='process_local;reset_only;no_shared_source_patch')


def validate_snapshot(snapshot, reference, mean, deviation):
    if snapshot['exogenous_sha256'] != reference['exogenous_sha256']:
        raise ValueError('EV trajectories or provider placements changed')
    z = (np.asarray(reference['remaining_kwh'], dtype=np.float64) - 40) / 16
    actual = np.asarray(snapshot['remaining_kwh'], dtype=np.float64)
    np.testing.assert_allclose(actual, mean + deviation * z, rtol=0, atol=1e-12,
                               err_msg='Cells do not share standard-normal samples')
