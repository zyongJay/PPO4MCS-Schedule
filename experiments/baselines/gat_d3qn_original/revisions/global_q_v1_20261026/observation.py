"""Paper-style O={assignment status, four node attributes, adjacency}.

The charging graph has resource interactions, not precedence dependencies.
All nodes expose workload, outgoing transport burden, in/out degree and status.
"""
from . import bootstrap
import numpy as np
from config import (CHARGE_SPEED_PER_MIN, STEP_DURATION_MIN, MAX_CHARGE_PER_SESSION_KWH,
                    POWER_UNIT)
from core import euclidean_distance
from observation_v15 import (SignedGraphSnapshotLayout, MCS_NODE_COUNT,
                            FCS_NODE_COUNT, EV_NODE_COUNT)
from observation_v15_xorsgcn import XorTrainingObservationBuilder, TrainingGraphSnapshotBuilder

COUNTS = (MCS_NODE_COUNT, FCS_NODE_COUNT, EV_NODE_COUNT)
TIME_SCALE_MIN = 200. * STEP_DURATION_MIN
LAYOUT = SignedGraphSnapshotLayout(mcs_features=COUNTS[0]*5,
    fcs_features=COUNTS[1]*5, ev_features=COUNTS[2]*5)
SCHEMA = dict(version='paper_style_charging_observation_v1',
    raw_dimensions=[5, 5, 5],
    fields=['workload_minutes/1000', 'outgoing_transport_kwh/max_session_kwh',
            'in_degree/314', 'out_degree/314', 'assignment_status'],
    graph='unsigned union of existing physical relations, bidirectional, self loops only inside GAT',
    graph_semantics='physical service and competition, NOT a task dependency DAG',
    transfer_proxy='sum of movement energy on incident MCS-EV, FCS-EV and MCS-FCS edges; no same-type transport',
    degree='binary adjacency excluding self; reciprocal graph gives equal in and out degree',
    workload=dict(ev='need_power / charging_power', mcs='remaining assigned service or recharge minutes',
                  fcs='sum occupied slots remaining charge minutes'),
    assignment_status=dict(ev={'inactive':-3, 'failed':-2, 'unassigned':-1, 'FCS':0, 'MCS':1},
        mcs={'unavailable':-2, 'idle':-1, 'EV_service':0, 'FCS_recharge':1},
        fcs='-1 if empty, 0 if partially occupied, 1 if full'),
    q_readout='all node embeddings in fixed ID order + current MCS embedding + candidate embeddings/Stay flag + remaining time',
    candidate_distance_or_energy_features=False, optimized_raw_features=False,
    original_four_neighbor_counts=False, graph_degree_features=True,
    reward='negative incremental scheduled makespan, no outcome or auxiliary terms')


class SnapshotBuilder(TrainingGraphSnapshotBuilder):
    def build(self):
        step = int(self.world.current_step)
        if self._cached_step == step and self._cached_snapshot is not None:
            return self._cached_snapshot, self._cached_mcs_index, self._cached_ev_index
        me, fe, mm, mf, ff, ee, *_ = self._relations()
        groups = (list(self.world.MCSs), list(self.world.FCSs), list(self.world.EVs))
        degrees = (me.sum(1)+mm.sum(1)+mf.sum(1),
                   fe.sum(1)+mf.sum(0)+ff.sum(1),
                   me.sum(0)+fe.sum(0)+ee.sum(1))
        transport = [np.zeros(n, np.float64) for n in COUNTS]
        for left, right, adjacency in ((0, 2, me), (1, 2, fe), (0, 1, mf)):
            for i, j in np.argwhere(adjacency):
                energy = euclidean_distance(*groups[left][i].pos, *groups[right][j].pos) / 1000 * POWER_UNIT
                transport[left][i] += energy; transport[right][j] += energy
        workloads = (
            [max(float(m.charge_time_remain_min), 0.) for m in groups[0]],
            [sum(max(float(t), 0.) for t in f.slot_charge_remain_min) for f in groups[1]],
            [max(float(e.need_power), 0.) / CHARGE_SPEED_PER_MIN for e in groups[2]])
        statuses = (
            [-2 if m.is_broken or m.is_energy_stranded else 1 if m.is_recharging else
             0 if m.is_task else -1 for m in groups[0]],
            [-1 if f.available_slots == f.num_slots else 1 if f.available_slots == 0 else 0
             for f in groups[1]],
            [-2 if e.fail_charge else (0 if e.charge_provider_type == 'FCS' else 1)
             if e.is_charged else -3 if e.is_normal else -1 for e in groups[2]])
        nodes = [np.column_stack((np.asarray(work)/TIME_SCALE_MIN,
                    transfer/MAX_CHARGE_PER_SESSION_KWH,
                    degree/(sum(COUNTS)-1), degree/(sum(COUNTS)-1), status)).astype(np.float32)
                 for work, transfer, degree, status in zip(workloads, transport, degrees, statuses)]
        edges = np.packbits(self._edge_bits(me, fe, mm, mf, ff, ee), bitorder='little')
        self._cached_snapshot = np.concatenate([*(n.ravel() for n in nodes), edges]).astype(np.float32)
        if self._cached_snapshot.shape != (LAYOUT.graph_dim,) or not np.isfinite(self._cached_snapshot).all():
            raise ValueError('Invalid paper-style graph snapshot')
        self._cached_step = step
        self._cached_mcs_index = {int(m.id): i for i, m in enumerate(groups[0])}
        self._cached_ev_index = {int(e.id): i for i, e in enumerate(groups[2])}
        self.build_count += 1
        return self._cached_snapshot, self._cached_mcs_index, self._cached_ev_index


class ObservationBuilder(XorTrainingObservationBuilder):
    def __init__(self, world):
        super().__init__(world)
        self.graph_builder = SnapshotBuilder(world)

    def set_decision_context(self, phases):
        # No additional optimized node features or option-history features.
        pass
