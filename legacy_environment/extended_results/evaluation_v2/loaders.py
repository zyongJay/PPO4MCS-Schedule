"""Process-local size adaptation; strict weights; no retraining or source edits."""
from copy import deepcopy
import importlib
import importlib.util
from pathlib import Path
import sys
from unittest.mock import patch

from protocol import ROOT, OURS, ENTRIES, sha


def canonical_schema(schema):
    result = deepcopy(schema)
    if 'node_counts' in result:
        result['node_counts'] = {k: {'mcs': 10, 'ev': 300, 'fcs': 5}[k]
                                 for k in result['node_counts']}
    return result


def load(c):
    if 'config' in sys.modules:
        raise RuntimeError('Every evaluation case needs a fresh interpreter')
    if c['model'] == 'XORSGAT':
        sys.path.insert(0, str(OURS / 'mcs_extension'))
        # Use a unique name: this suite has its own protocol module.
        # The existing scale worker imports its sibling protocol. Load it with
        # a scoped module binding, then restore this suite's protocol namespace.
        spec = importlib.util.spec_from_file_location('xor_extension_protocol', OURS / 'protocol.py')
        contract = importlib.util.module_from_spec(spec); spec.loader.exec_module(contract)
        own_protocol = sys.modules['protocol']
        try:
            sys.modules['protocol'] = contract
            spec = importlib.util.spec_from_file_location('xor_extension_scale', OURS / 'mcs_extension/evaluate_scale.py')
            scale = importlib.util.module_from_spec(spec); spec.loader.exec_module(scale)
        finally:
            sys.modules['protocol'] = own_protocol
        entry = ENTRIES[c['model']]
        if sha(entry['checkpoint']) != entry['checkpoint_sha256']:
            raise ValueError('Copied OURS checkpoint changed')
        with patch.object(scale, 'CHECKPOINT', Path(entry['checkpoint'])):
            agent, inference, features, saved, generation = scale.load_policy(c['mcs'], c['ev'])
        return agent, inference.InferenceEngine, entry['checkpoint_episode'], generation
    for path in (ROOT, ROOT / 'demo', ROOT / 'experiments/local_outcome_v1'):
        sys.path.insert(0, str(path))
    import config
    config.NUM_EV, config.NUM_MCS, config.NUM_FCS = c['ev'], c['mcs'], 5
    import torch
    torch.set_num_threads(1); torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision('highest')
    torch.manual_seed(42)
    import node_features_v15 as features
    features.OPTIMIZED_SCHEMA['neighbor_count_maxima'] = [300, 300, 10, 15]
    if c['model'] == 'Greedy-gap':
        from experiments.baselines.greedy_gap.policy import GreedyGapPolicy
        from experiments.baselines.greedy_common.environment import GreedyEngine
        agent, engine, episode = GreedyGapPolicy(), GreedyEngine, None
    else:
        entry = ENTRIES[c['model']]
        if sha(entry['checkpoint']) != entry['checkpoint_sha256']:
            raise ValueError('Copied checkpoint changed')
        data = torch.load(entry['checkpoint'], map_location='cpu', weights_only=False)
        if data['metadata']['episode'] != entry['checkpoint_episode']:
            raise ValueError('Wrong checkpoint episode')
        if c['model'] in ('gat-mappo', 'handcrafted(4prior)', 'MFCSCN'):
            package = {'gat-mappo': 'gat-mappo', 'handcrafted(4prior)': 'nodeonly', 'MFCSCN': 'mfcscn'}[c['model']]
            native = importlib.import_module('experiments.baselines.' + package + '.inference')
            network_module = importlib.import_module('experiments.baselines.' + package + ('.policy.model' if package == 'mfcscn' else '.model'))
            if data['version'] != network_module.Agent.VERSION or canonical_schema(native.SCHEMA) != data['raw_features']:
                raise ValueError('Actor schema differs beyond physical node counts')
            network = native.Actor()
            network.load_state_dict(data['actor'], strict=True)
            agent = native.InferenceAgent(network, 'cpu')
            engine = native.InferenceEngine
            if c['model'] == 'MFCSCN':
                from experiments.baselines.mfcscn.forecasting.adapter import load_forecaster
                forecaster = load_forecaster(entry['forecaster_directory'])
                engine = lambda seed, horizon: native.InferenceEngine(seed, horizon, forecaster)
        else:
            package = 'sa_madrl_m_optimized' if c['model'] == 'sa-madrl-m' else 'gat_d3qn_original'
            native = importlib.import_module('experiments.baselines.' + package + '.inference')
            module = importlib.import_module('experiments.baselines.' + package + '.agent')
            if data['version'] != module.Agent.VERSION or canonical_schema(module.SCHEMA) != data['schema']:
                raise ValueError('Q-network schema differs beyond node counts')
            network = module.QNetwork()
            network.load_state_dict(data['online'], strict=True)
            agent = module.InferenceAgent(network, 'cpu') if c['model'] == 'sa-madrl-m' else native.InferenceAgent(network, 'cpu')
            engine = native.InferenceEngine
            if c['model'] == 'gat-d3qn-original' and c['ev'] != 300:
                observation = importlib.import_module('experiments.baselines.gat_d3qn_original.observation')
                original = observation.SnapshotBuilder.build
                factor = (c['mcs'] + 5 + c['ev'] - 1) / 314.
                def frozen_degree(self):
                    graph, mi, ei = original(self)
                    graph = graph.copy()
                    graph[:5 * (c['mcs'] + 5 + c['ev'])].reshape(-1, 5)[:, 2:4] *= factor
                    return graph, mi, ei
                observation.SnapshotBuilder.build = frozen_degree
        network.requires_grad_(False); network.eval()
        if sum(p.numel() for p in network.parameters()) != sum(v.numel() for v in data['actor' if 'actor' in data else 'online'].values()):
            raise ValueError('Learned parameter count changed')
        episode = entry['checkpoint_episode']
        del data
    sys.path.insert(0, str(OURS / 'mcs_extension'))
    from paired_world import install
    generation = install(c['mcs'])
    return agent, engine, episode, generation


def install_environment(c):
    """Canonical track selection; episode-only energy intervention; global threshold."""
    import numpy as np
    import config
    import core
    import world
    from experiments.baselines.common import environment
    from contextlib import ExitStack
    original = environment.World
    if (world.EV_POWER_MEAN, world.EV_POWER_STD, core.EV_LOW_POWER_THRESHOLD) != (40, 16, 10):
        raise ValueError('Unexpected native energy or threshold defaults')
    threshold_modules = [m for m in list(sys.modules.values())
                         if m is not None and hasattr(m, 'EV_LOW_POWER_THRESHOLD')
                         and getattr(m, '__file__', None)
                         and Path(m.__file__).resolve().is_relative_to(ROOT)]
    for m in threshold_modules:
        setattr(m, 'EV_LOW_POWER_THRESHOLD', c['low'])
    for name in ('core', 'matching', 'lo_matching'):
        module = sys.modules.get(name)
        if module is not None:
            module.MAX_WAIT_TIME_STEPS = c['wait'] // 5
    class PairedInterventionWorld(original):
        def __init__(self, seed=42, verbose=True):
            with ExitStack() as stack:
                for module in threshold_modules:
                    stack.enter_context(patch.object(module, 'EV_LOW_POWER_THRESHOLD', 10))
                super().__init__(seed, verbose)
        def reset_world(self):
            with patch.multiple(world, EV_POWER_MEAN=c['mean'], EV_POWER_STD=c['std']):
                super().reset_world()
            values = np.asarray([e.remain for e in self.EVs], dtype=float)
            self.initial_energy_statistics = dict(initial_energy_mean_kwh=float(values.mean()),
                initial_energy_std_kwh=float(values.std()),
                initial_energy_negative_count=int((values < 0).sum()),
                initial_energy_over_capacity_count=int((values > 60).sum()))
            import hashlib, json
            raw = dict(mcs=[(m.id, m.pos) for m in self.MCSs],
                       fcs=[(f.id, f.pos) for f in self.FCSs],
                       ev=[(e.id, e.pos, e.total_distance, e.track) for e in self.EVs])
            self.exogenous_sha256 = hashlib.sha256(json.dumps(raw, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    environment.World = PairedInterventionWorld
    return dict(reset_energy='unclipped normal; canonical construction40/16',
                low_threshold_kwh=c['low'], maximum_matching_wait_min=c['wait'],
                timeout_detection_min=c['wait'] + 5,
                charge_cap_kwh=config.MAX_CHARGE_PER_SESSION_KWH,
                training_normalization_frozen=True, shared_source_modified=False)
