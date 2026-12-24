"""Stagnation monitor (stagnation.py), no ROS.

    cd src/rl_planner && PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest test/test_stagnation.py -q
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from rl_planner.stagnation import StagnationMonitor  # noqa: E402


def feed(mon, area_of_t, t_end, dt=0.5, t0=0.0):
    """Sample area_of_t every dt s; return the first time a stall is reported (None if never)."""
    t = t0
    while t <= t_end + 1e-9:
        if mon.stalled(t, area_of_t(t)):
            return t
        t += dt
    return None


def test_no_stall_before_a_full_window():
    mon = StagnationMonitor(120.0, 0.01)
    assert feed(mon, lambda t: 100.0, 119.5) is None
    assert mon.stalled(120.0, 100.0)


def test_growing_map_never_stalls():
    mon = StagnationMonitor(120.0, 0.01)
    assert feed(mon, lambda t: 100.0 + 2.0 * t, 2000.0) is None     # +240 m2 per window >> 1 %


def test_plateau_stalls_one_window_after_it_starts():
    """Grows until 300 s, flat after: the stall shows once the whole window is flat (within the 1 % margin)."""
    mon = StagnationMonitor(120.0, 0.01)
    area = lambda t: 100.0 + 5.0 * min(t, 300.0)                      # 1600 m2 at the plateau
    hit = feed(mon, area, 1000.0)
    # growth over [t - 120, t] drops below 16 m2 when t - 120 > 300 - 16 / 5
    assert hit is not None and 416.0 <= hit <= 418.0


def test_slow_growth_below_the_fraction_stalls():
    mon = StagnationMonitor(120.0, 0.01)
    assert feed(mon, lambda t: 1000.0 + 0.05 * t, 500.0) == 120.0   # +6 m2 per window < 10 m2


def test_rearm_needs_a_new_window():
    mon = StagnationMonitor(120.0, 0.01)
    assert feed(mon, lambda t: 100.0, 200.0) == 120.0
    mon.rearm()
    assert feed(mon, lambda t: 100.0, 319.5, t0=200.5) is None
    assert mon.stalled(320.5, 100.0)


def test_gap_in_samples_uses_the_last_sample_before_the_window():
    """No samples during a save-mode trip: the reference is the newest sample at or before t - window."""
    mon = StagnationMonitor(120.0, 0.01)
    assert not mon.stalled(0.0, 100.0)
    assert not mon.stalled(50.0, 200.0)
    assert not mon.stalled(300.0, 205.0) or mon.growth == 5.0
    assert mon.growth == 5.0                                           # reference: the 50 s sample


def test_disabled_and_time_reset():
    assert not StagnationMonitor(0.0).enabled
    assert feed(StagnationMonitor(0.0), lambda t: 1.0, 1000.0) is None
    mon = StagnationMonitor(120.0, 0.01)
    assert feed(mon, lambda t: 100.0, 100.0) is None
    assert not mon.stalled(10.0, 100.0)                                # sim time went back: start over
    assert not mon.stalled(125.0, 100.0)
    assert mon.stalled(130.0, 100.0)
