"""Read-only matching telemetry; never alter legacy feasibility, prices or state."""
from functools import wraps
import math


def geometric_detour_km(current, charge, onward, distance_m):
    direct = distance_m(*current, *onward) / 1000.
    via = (distance_m(*current, *charge) + distance_m(*charge, *onward)) / 1000.
    extra = via - direct
    if not math.isfinite(extra) or extra < -1e-8:
        raise ValueError('Invalid actual-position service-route geometry')
    return max(extra, 0.)


def install():
    import core
    original = core.EV.set_target
    if getattr(original, '_evaluation_actual_position_detour', False):
        return

    @wraps(original)
    def capture(self, obj, provider_id, provider_type, charge_pos,
                charge_power_kwh, charge_time_min, detour_dist_km):
        onward = self.track[min(self.track_index + 1, len(self.track)-1)] if self.track else self.pos
        measured = geometric_detour_km(self.pos, charge_pos, onward, core.euclidean_distance)
        legacy = float(detour_dist_km)
        if not math.isfinite(legacy):
            raise ValueError('Nonfinite legacy matching detour')
        # Call the original with every argument unchanged. Its booked charge
        # amount, pricing, state transition and raw detour field are preserved.
        result = original(self, obj, provider_id, provider_type, charge_pos,
                          charge_power_kwh, charge_time_min, detour_dist_km)
        self._evaluation_actual_detour_km = measured
        self._evaluation_legacy_detour_km = legacy
        return result

    capture._evaluation_actual_position_detour = True
    core.EV.set_target = capture
