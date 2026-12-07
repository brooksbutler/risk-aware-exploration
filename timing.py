"""Planning-time measurement. Run alone on an idle machine:

    python timing.py > results/timing.txt

Single process, altruistic planner, randomized scenarios, half of the robots with
value 50 and half with value 10, three trials per team size.
"""
import platform

import numpy as np

from src.simulation import make_scenario, run_trial

print(f"python {platform.python_version()}, numpy {np.__version__}, {platform.processor()}")
for n in (2, 4, 6, 8):
    lam = [50.0] * (n // 2) + [10.0] * (n // 2)
    ts, ng, sw = [], [], []
    for seed in range(3):
        st, hz = make_scenario(seed, n)
        _, logs, _ = run_trial(lam, "value", seed=seed, starts=st, hazards=hz)
        ts += [l["time"] for l in logs]
        ng += [l["n_grad"] for l in logs]
        sw += [l["sweeps"] for l in logs]
    ts, sw = np.array(ts), np.array(sw)
    print(f"n={n}: planning time per round mean {ts.mean():.2f} s, median {np.median(ts):.2f} s, max {ts.max():.2f} s; "
          f"per agent and sweep {1000 * np.mean(ts / (sw * n)):.0f} ms; gradient evaluations per round {np.mean(ng):.0f}; "
          f"sweeps per round {sw.mean():.1f}; messages per round {n * sw.mean():.0f}")
