"""Same reference10-plus-extra-MCS scene generator as the completed RL tests."""
from contextlib import contextmanager
import numpy as np


def install(mcss):
    import world as source
    from config import AREA_LON_MIN,AREA_LON_MAX,AREA_LAT_MIN,AREA_LAT_MAX
    from core import MCS
    from experiments.baselines.common import environment
    if mcss<10 or source.NUM_MCS!=mcss: raise ValueError('Wrong MCS count')
    original=source.World

    @contextmanager
    def reference_generation():
        previous=source.NUM_MCS; source.NUM_MCS=10
        try: yield
        finally: source.NUM_MCS=previous

    class PairedWorld(original):
        def _extra_positions(self):
            bounds=((AREA_LON_MIN,AREA_LON_MAX),(AREA_LAT_MIN,AREA_LAT_MAX))
            return [np.random.default_rng(np.random.SeedSequence(
                [int(self.seed_val),20261101,axis])).uniform(low,high,mcss-10)
                for axis,(low,high) in enumerate(bounds)]

        def __init__(self,seed=42,verbose=True):
            with reference_generation(): super().__init__(seed,verbose)
            extra=self._extra_positions()
            for i in range(mcss-10):
                self.MCSs.append(MCS(mcs_id=11+i,pos=[float(extra[0][i]),float(extra[1][i])]))
            self.mcs_positions=[np.concatenate((base,new)) for base,new in zip(self.mcs_positions,extra)]

        def reset_world(self):
            extra_mcss=self.MCSs[10:]; self.MCSs[:]=self.MCSs[:10]
            try:
                with reference_generation(): super().reset_world()
            finally: self.MCSs.extend(extra_mcss)
            extra=self._extra_positions()
            for i,mcs in enumerate(extra_mcss): mcs.reset([float(extra[0][i]),float(extra[1][i])])
            self.mcs_positions=[np.concatenate((base,new)) for base,new in zip(self.mcs_positions,extra)]
            if len(self.MCSs)!=mcss or source.NUM_MCS!=mcss: raise ValueError('Incomplete reset')

    environment.World=PairedWorld
    return dict(version='reference10_plus_nested_extra_mcs_v1',reference_mcs=10,
                extra_seed_salt=20261101,independent_axis_rng=True,
                exogenous_EV_FCS_preserved=True,physical_rules_unchanged=True)
