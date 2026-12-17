"""Local physical assignments: unchanged constraints, Hungarian costs and booking."""
import numpy as np
from .physics.config import POWER_UNIT, CHARGE_SPEED_PER_MIN
from .physics.matching import ImmediateMatcher, global_match

class PhysicalMatcher(ImmediateMatcher):
    """LocalMatcher physical assignments without counterfactual/reward diagnostics.

    Reuse the original cost matrix and Hungarian solver. Entity set_target()
    still books exactly the original service energy, charging time and profit.
    """
    def match_all(self, iev_list, all_mcss, all_fcss):
        evs = [e for e in iev_list if e.is_iev]
        if not evs:
            return []
        resources = [('MCS', m) for m in all_mcss if m.is_idle and not m.is_recharging
                     and not m.is_broken and not m.is_energy_stranded and not m.active_serve_has_matched]
        resources += [('FCS', f) for f in all_fcss for _ in range(f.available_slots)]
        if not resources:
            return [dict(ev_id=e.id, success=False) for e in evs]
        cost, valid, detour = self.build_cost_matrix(evs, resources, all_fcss)
        pairs = [(int(i), int(j)) for i, j in global_match(cost) if valid[i, j]]
        results, matched = [], set()
        for i, j in pairs:
            ev = evs[i]; kind, provider = resources[j]
            point = ([(ev.pos[k] + provider.pos[k]) / 2 for k in range(2)]
                     if kind == 'MCS' else list(provider.pos))
            q = float(ev.need_power + POWER_UNIT * detour[i, j])
            minutes = q / CHARGE_SPEED_PER_MIN
            ev.set_target(provider, provider.id, kind, point, q, minutes, float(detour[i, j]))
            slot = (provider.set_target(ev, 'IEV', ev.id, point, q, minutes) if kind == 'MCS'
                    else provider.set_target(ev, 'IEV', ev.id, q, minutes))
            results.append(dict(ev_id=ev.id, success=True, provider_type=kind,
                                provider_id=provider.id, slot_idx=slot,
                                charge_power=q, charge_time=minutes))
            matched.add(i)
        results += [dict(ev_id=e.id, success=False) for i, e in enumerate(evs) if i not in matched]
        return results
