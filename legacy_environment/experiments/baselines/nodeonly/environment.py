"""Original local-outcome training engine with node-only observations."""
from . import bootstrap
from lo_env import Engine, NoLegacyReward
from lo_matching import LocalMatcher
from lo_reward import Ledger
from matching import RechargeMatcher
from metrics_v15_xorsgcn import episode_business_metrics
from world import World
from .observation import NodeObservationBuilder


class NodeTrainingEngine(Engine):
    def __init__(self, seed, horizon, reward_config):
        bootstrap.lo_bootstrap.simulator_cwd()
        self.seed, self.horizon = int(seed), int(horizon)
        self.world = World(seed, verbose=False)
        self.world.reward_builder = NoLegacyReward()
        self.matcher = LocalMatcher(); self.world.immediate_matcher = self.matcher
        self.world.obs_builder = NodeObservationBuilder(self.world)
        self.world.reset_world(); self.world.obs_builder.invalidate()
        self.world.match_and_get_neibor()
        self.initial = episode_business_metrics(self.world)
        self.current = self.initial
        self.ledger = Ledger(reward_config)
        self.phases, self.closed_phases = {}, {}
        self.next_phase = 1
        self.recharge_matcher = RechargeMatcher()
        self.opportunities, self.business_events, self.business_keys = {}, [], set()

    # prepare/execute/reward ownership/High phases are inherited verbatim.
