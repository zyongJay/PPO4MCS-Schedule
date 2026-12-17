"""Six-panel curve semantics, actual simulator accounting, and no side effects."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from config import (CHARGE_PRICE, PG_PRICE, RC_PRICE, STEP_DURATION_MIN,
                    EV_LOW_POWER_THRESHOLD, MAX_WAIT_TIME_STEPS)
from core import EV, FCS, MCS
from world import World
from metrics_v15_xorsgcn import episode_business_metrics
from trainer_v15_xorsgcn import CheckpointSelector
from plot_v15_xorsgcn import (CURVE_PANELS, OPTIONAL_DIAGNOSTIC_FIELDS, UPDATE_METRIC_FIELDS,
                              episode_window_mean, plot_curves, training_update_metrics)


class MetricChecks(unittest.TestCase):
    def test_only_actual_low_metrics_are_logged(self):
        metrics = {key: 1. for key in UPDATE_METRIC_FIELDS + OPTIONAL_DIAGNOSTIC_FIELDS}
        metrics.update(high_actor_loss=0., high_critic_loss=0., high_entropy=0.,
                       actor_loss=999., critic_loss=999., high_sample_count=123,
                       low_rank_loss=0., high_frozen=1)
        normal = training_update_metrics(metrics, low_sample_count=7)
        self.assertEqual(set(normal), set(UPDATE_METRIC_FIELDS))
        self.assertFalse(any(key.startswith('high_') for key in normal))
        diagnostic = training_update_metrics(metrics, low_sample_count=7, preupdate_diagnostics=True)
        self.assertEqual(set(diagnostic), set(UPDATE_METRIC_FIELDS + OPTIONAL_DIAGNOSTIC_FIELDS))
        empty = training_update_metrics(metrics, low_sample_count=0)
        self.assertTrue(np.isnan(empty['low_actor_total_loss']))
        self.assertTrue(np.isnan(empty['low_entropy']))

    def test_resolved_only_success_and_delay_including_failure(self):
        evs = [SimpleNamespace(is_charged=s, fail_charge=f, wait_time_steps=t,
                    total_wait_time_min=9999.,
                    expense=0., charge_provider_type='')
               for s, f, t in ((True, False, 4), (False, True, 5),
                               (False, False, 999), (False, False, 0))]
        row = episode_business_metrics(SimpleNamespace(EVs=evs, MCSs=[]))
        self.assertEqual(row['charge_success_rate'], .5)
        self.assertEqual(row['avg_ev_charging_delay_min'], 22.5)
        self.assertEqual(row['avg_success_ev_charging_delay_min'], 20)
        self.assertEqual(row['avg_failed_ev_charging_delay_min'], 25)
        self.assertEqual(row['no_outcome_count'], 2)
        self.assertEqual(row['total_ev_charging_delay_min'], 45)

    def test_no_resolved_ev_is_missing_not_zero(self):
        row = episode_business_metrics(SimpleNamespace(EVs=[], MCSs=[]))
        self.assertTrue(np.isnan(row['charge_success_rate']))
        self.assertTrue(np.isnan(row['avg_ev_charging_delay_min']))
        selection = CheckpointSelector().observe([dict(row, avg_mcs_profit=0.)] * 40)
        self.assertFalse(selection['is_best_checkpoint_update'])
        self.assertFalse(selection['checkpoint_selection_window_ready'])

    def test_real_core_accounting_survives_completion_and_excludes_recharge(self):
        pos = [121.45, 31.2]
        fcs, mcs, replenishing = FCS(0, pos, num_slots=3), MCS(0, pos), MCS(1, pos)
        fcs_ev, mcs_ev = EV(0, pos, 1., 200.), EV(1, pos, 1., 200.)
        for ev, provider, kind, power in ((fcs_ev, fcs, 'FCS', 10.), (mcs_ev, mcs, 'MCS', 7.)):
            ev.set_target(provider, provider.id, kind, pos, power, 10., 0.)
            if kind == 'FCS':
                provider.set_target(ev, 'IEV', ev.id, power, 10.)
            else:
                provider.set_target(ev, 'IEV', ev.id, pos, power, 10.)
            ev.finish_charging()  # clears charge_power_kwh, NOT expense
        fcs.set_target(replenishing, 'MCS', replenishing.id, 25., 10.)
        before = (fcs.total_profit, mcs.total_profit, fcs_ev.expense, mcs_ev.expense)
        row = episode_business_metrics(SimpleNamespace(EVs=[fcs_ev, mcs_ev], MCSs=[mcs, replenishing]))
        self.assertAlmostEqual(row['fcs_ev_charging_profit'], 10. * (CHARGE_PRICE - PG_PRICE))
        self.assertAlmostEqual(row['mcs_ev_charging_profit'], 7. * (CHARGE_PRICE - RC_PRICE))
        self.assertAlmostEqual(row['total_ev_charging_revenue'], 17. * CHARGE_PRICE)
        self.assertAlmostEqual(fcs.total_profit - row['fcs_ev_charging_profit'], 25. * (RC_PRICE - PG_PRICE))
        self.assertEqual(before, (fcs.total_profit, mcs.total_profit, fcs_ev.expense, mcs_ev.expense))

    def test_metric_uses_timeout_wait_not_booked_service_time(self):
        pos = [121.45, 31.2]
        ev = EV(0, pos, EV_LOW_POWER_THRESHOLD - .1, 1000.)
        self.assertTrue(ev.need_charge)
        self.assertEqual(ev.total_wait_time_min, 0)
        ev.set_charge()
        self.assertEqual(ev.total_wait_time_min, STEP_DURATION_MIN)
        fcs = FCS(0, pos)
        ev.set_target(fcs, fcs.id, 'FCS', pos, 10., 10., 0.)
        self.assertGreater(ev.total_wait_time_min, STEP_DURATION_MIN)
        ev.finish_charging()
        self.assertGreater(ev.total_wait_time_min, STEP_DURATION_MIN)
        failure = EV(1, pos, EV_LOW_POWER_THRESHOLD - .1, 1000.)
        for _ in range(MAX_WAIT_TIME_STEPS + 1):
            failure.set_charge()
        self.assertTrue(failure.fail_charge)
        self.assertEqual(failure.total_wait_time_min, (MAX_WAIT_TIME_STEPS + 1) * STEP_DURATION_MIN)
        row = episode_business_metrics(SimpleNamespace(EVs=[ev, failure], MCSs=[]))
        self.assertEqual(row['avg_success_ev_charging_delay_min'], STEP_DURATION_MIN)
        self.assertEqual(row['avg_failed_ev_charging_delay_min'],
                         (MAX_WAIT_TIME_STEPS + 1) * STEP_DURATION_MIN)
        self.assertEqual(row['avg_ev_charging_delay_min'],
                         (MAX_WAIT_TIME_STEPS + 2) * STEP_DURATION_MIN / 2)

    def test_operating_net_deducts_dispatch_and_recharge_but_not_service_twice(self):
        world = World.__new__(World)  # No simulator construction.
        world.mcs_dispatch_movement_kwh = world.mcs_recharge_travel_kwh = 0.
        world.EVs = []
        world.MCSs = [SimpleNamespace(total_profit=100., total_cost=99999.)]
        world._record_mcs_operating_movement(3., in_task=False, in_recharge=False)
        world._record_mcs_operating_movement(2., in_task=False, in_recharge=True)
        world._record_mcs_operating_movement(20., in_task=True, in_recharge=False)
        world._record_mcs_operating_movement(-1., in_task=False, in_recharge=False)
        row = episode_business_metrics(world)
        self.assertEqual(row['mcs_dispatch_movement_kwh'], 3.)
        self.assertEqual(row['mcs_recharge_travel_kwh'], 2.)
        self.assertEqual(row['mcs_nonservice_movement_cost'], 5. * RC_PRICE)
        self.assertEqual(row['total_ev_charging_profit'], 100.)
        self.assertEqual(row['mcs_ev_charging_net_profit'], 100. - 5. * RC_PRICE)
        self.assertEqual(row['total_ev_charging_net_profit'], 100. - 5. * RC_PRICE)
        self.assertEqual(row, episode_business_metrics(world))  # Reads never deduct twice.
        self.assertEqual(world.MCSs[0].total_profit, 100.)
        self.assertEqual(world.MCSs[0].total_cost, 99999.)

    def test_curve_selects_net_profit_not_historical_order_margin(self):
        profit_panel = CURVE_PANELS[-1]
        self.assertEqual(profit_panel[0], 'total_ev_charging_net_profit')
        rows = [{key: 1. for key, *_ in CURVE_PANELS}]
        rows[0].update(episode=1, update_index=1,
                       total_ev_charging_profit=100., total_ev_charging_net_profit=80.)
        with tempfile.TemporaryDirectory(prefix='net-profit-curve-') as tmp:
            with patch('matplotlib.pyplot.close') as close:
                plot_curves(rows, Path(tmp) / 'curve.png', 20)
            fig = close.call_args.args[0]
            np.testing.assert_allclose(fig.axes[-1].lines[0].get_ydata(), [80.])
            import matplotlib.pyplot as plt
            plt.close(fig)

    def test_smoothing_uses_episode_span_and_preserves_missing(self):
        np.testing.assert_allclose(episode_window_mean([8, 16, 24], [1., 3., 5.], 10), [1., 2., 4.])
        np.testing.assert_allclose(episode_window_mean([1, 2, 3], [np.nan, 2., 4.], 2),
                                   [np.nan, 2., 3.], equal_nan=True)

    def test_exactly_six_panels_losses_once_per_update_and_raw_business_data(self):
        import matplotlib.pyplot as plt
        rows = []
        for episode in range(1, 5):
            row = {key: float(episode) for key, *_ in CURVE_PANELS}
            row.update(episode=episode, update_index=(episode - 1) // 2 + 1)
            rows.append(row)
        with tempfile.TemporaryDirectory(prefix='xor-six-curves-') as tmp:
            path = Path(tmp) / 'curves.png'
            with patch('matplotlib.pyplot.close') as close:
                plot_curves(rows, path, 20)
            fig = close.call_args.args[0]
            self.assertEqual(len(fig.axes), 6)
            self.assertEqual([a.get_title() for a in fig.axes], [p[1] for p in CURVE_PANELS])
            self.assertEqual(fig.axes[3].get_ylim(), (0.6, 1.0))
            for axis in fig.axes[:2]:
                np.testing.assert_array_equal(axis.lines[0].get_xdata(), [2, 4])
            for axis in fig.axes[2:]:
                np.testing.assert_array_equal(axis.lines[0].get_xdata(), [1, 2, 3, 4])
            self.assertGreater(path.stat().st_size, 1000)
            plt.close(fig)


if __name__ == '__main__':
    unittest.main()
