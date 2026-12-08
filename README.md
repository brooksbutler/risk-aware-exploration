# Risk-Aware Exploration with Algorithmic Altruism

Code for the simulations and the Robotarium experiment of the paper "Cooperative Risk-Aware Exploration in Heterogeneous Multi-Robot Systems Using Algorithmic Altruism" (B. A. Butler, J. Certório, J. P. Hespanha, M. Egerstedt).

This README documents the parameters and settings of the simulation study, including those that the paper omits for space, and how to reproduce every table and figure.

## Model

Each of `n` robots plans `T` waypoints beyond its current position. With coverage density `rho(q) = sum K(q, y)` over all visited and planned points `y`, Gaussian kernel `K(x, y) = exp(-|x - y|^2 / (2 sigma_K^2))`, and residual uncertainty `xi(q) = exp(-rho(q))`, the private utility of robot `i` is

```
u_i = I - alpha * R_i - kappa * sum_t p_i(t)
```

- `I`: information of the team, the reduction of the map uncertainty (the sum of `xi` over the grid) achieved by all planned trajectories. It is the same for every robot.
- `R_i`: redundancy, the sum of `K` between the planned waypoints of robot `i` and those of every other robot.
- `p_i(t) = mu(x_i(t)) * (1 + beta_i * xi_i(t))`: risk intensity. `mu` is the known hazard field, a sum of Gaussians centered at the hazards. `xi_i(t)` is the uncertainty that robot `i` meets on arrival: it counts every executed position and the waypoints that teammates plan to visit strictly earlier.
- `kappa`: risk weight, the same for every robot. The robot values `lambda_i` do not enter the private utilities.

The altruistic utility is `v_i = u_i + sum_{j != i} gamma_ij u_j`. With value-based relatedness `gamma_ij = lambda_j / lambda_i`, every robot ascends the weighted social welfare `Phi = sum_i lambda_i u_i`. The selfish game uses `gamma_ij = 0` for `j != i`, and the equal-weight game uses `gamma_ij = 1`.

## Parameters and settings

### Baseline values

| Quantity | Value |
| --- | --- |
| Domain | `[-1.5, 1.5] x [-1, 1]` |
| Grid for the information term | `40 x 40` points, uniformly spaced, boundary included (cell area about `3.9e-3`) |
| Information scaling | sum over grid points without the cell-area factor, so information is measured in grid cells (an information weight of `1 / cell area` relative to the integral) |
| Robots `n` | 4 |
| Redundancy weight `alpha` | 10 |
| Risk weight `kappa` | 20 |
| Uncertainty sensitivity `beta_i` | 3 for every robot |
| Kernel length scale `sigma_K` | 0.1 for sensing and for redundancy (`sigma_R = sigma_K` unless varied) |
| Hazards `R` | 2 |
| Planned waypoints `T` | 3 |
| Maximum step between waypoints | 0.2, also from the current position to the first waypoint |
| Executed steps per trial | 40 (all planned waypoints are executed, then the robots replan; 14 planning rounds) |
| Value profiles | `[10,10,10,10]`, `[50,50,10,10]`, `[10,10,1,1]`, `[50,10,10,10]`. Only ratios of values matter. |

`kappa = 20` was chosen so that selfish robots explore the hazard-free part of the domain and largely stay out of the hazards. It is varied in the sensitivity study.

### Scenario generation (`make_scenario` in `src/simulation.py`)

For trial seed `s`, a generator seeded with `10000 + s` draws:

- initial positions uniformly in the domain, at least 0.15 from the boundary and at least 0.3 apart (rejection sampling);
- hazard centers uniformly in the domain, at least 0.15 from the boundary;
- hazard standard deviations uniformly in `[0.25, 0.5]`.

Every planner in a comparison sees the same scenario. Figure 1 of the paper uses a fixed scenario instead: initial positions `(-1, 0)`, `(1, 0)`, `(0, 0.5)`, `(0, -0.5)` and hazards at `(0.5, 0.5)` and `(-0.5, -0.3)` with standard deviations 0.3 and 0.5.

### Initialization of the plans (`warm_start` in `src/simulation.py`)

At each planning round, every plan starts as a straight line with steps of the maximum length.

1. The direction points from the robot toward the centroid of the most uncertain 1% of the grid points, weighted by their uncertainty.
2. For every other robot closer than 0.4, the vector from that robot, divided by the squared distance, is added, and the result is normalized.
3. Except in the first round, the direction is blended with the direction of the previous plan (weights 0.8 new, 0.2 previous), and zero-mean Gaussian noise with standard deviation 0.02 is added to every waypoint coordinate. The noise generator is seeded with the trial seed.
4. Step 3 is skipped when the robot did not move in the last step or is within 0.05 of the boundary.
5. The plan is projected onto the feasible set.

The same initialization, including the noise, is used by every planner.

### Updates (`src/planner.py`)

| Setting | Value |
| --- | --- |
| Order | sequential sweeps; each robot uses the most recent plans of the robots that updated before it |
| Sweeps per planning round | at most 8; stop earlier when no waypoint coordinate changes by more than `1e-4` over a sweep |
| Steps per robot and sweep | at most 30 projected gradient steps |
| Trial step | two-point (Barzilai-Borwein) step when its curvature estimate is positive, otherwise the cap |
| Step cap | `0.2 / max(g, 0.1 * g_ref)`, where `g` is the largest waypoint gradient norm and `g_ref` the same quantity at the start of the planning round; the trial step is also at least `1e-6` times the cap |
| Backtracking | halve the step until the Armijo condition along the projection arc holds, constant `1e-4`, at most 40 halvings |
| Stop for one robot | projected-gradient residual below `1e-4`: the largest change in any waypoint coordinate under a projected gradient step of size `0.2 / g_ref` |
| Projection | Euclidean projection onto the box and step-length constraints by Dykstra's algorithm, tolerance `1e-10` |
| Centralized planner | projected gradient ascent on `Phi` over all waypoints, same step rule and tolerance, at most 240 iterations (the same number of gradient evaluations per robot as 8 sweeps of 30 steps). The gradient block of robot `i` is divided by `lambda_i * g_ref_i` so that one step size suits robots of different values. |

One gradient evaluation is the gradient with respect to the waypoints of one robot.

### Information exchange

Each robot needs the executed positions of all robots, the current planned waypoints of its teammates, and the static parameters `lambda_j` and `beta_j`. In each sweep each robot broadcasts its planned waypoints once: `n` messages of `2T` scalars per sweep.

## Evaluation

### Planners

| Name in the code | Planner |
| --- | --- |
| `selfish` | selfish game |
| `value` | altruistic game with value-based relatedness |
| `equal` | equal-weight cooperative game |
| `central` | centralized ascent of `Phi` |

### Closed-loop metrics (`src/metrics.py`, from executed positions)

| Column in `trials.csv` | Definition |
| --- | --- |
| `unexplored` | grid average of `xi` at the end of the trial |
| `hazard_zone_unexplored`, `safe_zone_unexplored` | the same average over the grid points with `mu > 0.3` (on average 28% of the domain) and over the rest |
| `steps_in_hazard_zone_high`, `_low` | share of executed steps with `mu > 0.3`, by value class |
| `exposure_high`, `_low`, `_total` | hazard exposure `sum_t mu(x_i(t)) * (1 + beta * xi)` along the executed path, with `xi` from all positions executed at earlier times; mean per robot of each value class, and the sum over the team |
| `value_weighted_exposure` | `sum_i lambda_i *` exposure of robot `i` |
| `path_overlap` | `sum_{i<j} sum_{t,s} K(x_i(t), x_j(s))` |
| `min_pairwise_distance` | smallest distance between two robots at the same time step |

The higher-valued class is the set of robots whose value exceeds the smallest value in the team. For a homogeneous team both classes are the whole team.

### State-matched comparison

At every planning round a second game is solved from the same state and the same initial plans as the game being executed. Its plan is evaluated but not executed. Columns `sm_*_plan` and `sm_*_second` hold the averages over the planning rounds of a trial for the executed and the second plan (`phi`: weighted social welfare; `usum`, `uhigh`, `ulow`: private utilities; `info`: team information; `expohigh`, `expolow`: planned exposure). The executed and second games are: `value` and `selfish`, `equal` and `selfish`, `selfish` and `value`, `central` and `value`.

### Statistics (`paper_tables.py`)

- Paired over trials: the planners being compared share the scenario and the initialization noise.
- 40 trials per value profile in the main study and 30 per condition in the sensitivity study.
- 95% confidence intervals: t-intervals of the paired differences (Table II) and normal intervals of the means (Fig. 2).
- Two-sided Wilcoxon signed-rank tests with Holm correction over the following families:
  - Table II: 35 tests (7 rows; welfare gain, utility change by value class, planned exposure by value class).
  - Closed-loop comparisons with the selfish planner in the main study: 121 (the eleven metrics above for each of the eleven pairs of planner and value profile).
  - Value-based against equal weights in the main study: 27 (nine metrics, three profiles).
  - Sensitivity table, altruistic against selfish: all starred entries together with the welfare gain of each row.
  - Value-based against equal weights in the sensitivity study: 66 (three metrics, 22 conditions).

### Sensitivity study

One-at-a-time variations around `lambda = [50,50,10,10]` and the baseline values: `kappa` in {10, 40}; `beta_i` in {0, 1, 10}; `alpha` in {0, 5, 20}; `sigma_R` in {0.05, 0.2}; `sigma_K` in {0.07, 0.15}; `T` in {2, 5}; `R` in {1, 3}; `lambda` in {`[20,20,10,10]`, `[250,250,10,10]`}; `n` in {2, 6, 8} with half of the robots at value 50 and half at value 10. One ablation (`info=marginal`) credits each robot with its own marginal contribution to the information instead of the information of the team. The baseline condition is a separate sample from the main study.

The paper summarizes this study in the text. The results for every condition and all three planners are tabulated in [`results/sensitivity_table.md`](results/sensitivity_table.md): the share of rounds won, the unexplored share of the hazard zone, and the exposure by value class for each planner; the paired differences between value-based relatedness and equal weights; and the comparison at matched exploration.

### Timing

`timing.py`: one process, altruistic planner, randomized scenarios, half of the robots at value 50 and half at 10, three trials per team size. The numbers in the paper (`results/timing.txt`) were measured with Python 3.12 and NumPy on a laptop (AMD Ryzen AI 9 HX 370). The implementation is not optimized.

## Reproducing the paper

Requirements: Python 3.12 with NumPy, SciPy, and Matplotlib. Run from the repository root.

```
python tests/test_model.py

python experiments.py main        --seeds 40 --out results/main
python experiments.py sensitivity --seeds 30 --out results/sensitivity

python paper_tables.py results/main results/sensitivity --fig figures/metrics.png --md results/sensitivity_table.md
python figures.py figures
python timing.py
```

- `experiments.py` skips trials that are already in `trials.csv`, so an interrupted run can be resumed. To rerun from scratch, write to a new folder. Add `--workers N` to set the number of processes. The two suites take a few hours on a 12-core laptop.
- `results/main/trials.csv` and `results/sensitivity/trials.csv` are the trial-level results behind the paper.
- `paper_tables.py` prints every number quoted in Section V of the paper and the rows of Table II, and writes Fig. 2 and the sensitivity table. Its printed output for the committed results is `results/paper_tables.txt`.
- `figures.py` writes the two panels of Fig. 1.

## Robotarium experiment (`robotarium/`)

`robotarium/experiment.py` runs one planner in one scenario on the [Robotarium](https://www.robotarium.gatech.edu/) with the utility, planner, and initialization above. Hardware changes three things:

- A waypoint is executed by a proportional position controller (speed limit 0.11 m/s) with the Robotarium barrier certificate (safety radius 0.22 m between the controlled points, which are 0.05 m ahead of the axles). All robots switch to their next waypoint together, when every robot is within 0.02 m of its waypoint, after 300 control steps, or when the barrier certificate holds the team still for 45 control steps.
- The position recorded for an executed step is the measured position at that switch. The coverage history and the next planning round use the measured positions.
- Waypoints are confined to `[-1.4, 1.4] x [-0.85, 0.85]` so that the robots stay clear of the edge of the testbed (`[-1.6, 1.6] x [-1, 1]`). The domain of the utility is unchanged.

The [Robotarium Python simulator](https://github.com/robotarium/robotarium_python_simulator) is not part of this repository. Clone it elsewhere and install it (`pip install .` in the clone, which also installs CVXOPT). The code was checked against the simulator as of October 2026. Then, from the root of this repository:

```
python robotarium/experiment.py --relatedness value            # fixed scenario of Fig. 1
python robotarium/experiment.py --relatedness selfish --scenario random --seed 1 --fast
python robotarium/build_submission.py                           # one self-contained file per run
python robotarium/build_submission.py --scenario random --seeds 1 2 --relatedness selfish value
```

`--fast` runs the simulator without waiting for real time, and `--help` lists the other options. The settings of a run are the `CONFIG` dictionary at the top of `experiment.py`. At the end of a run the simulator reports whether the Robotarium would accept it (no collisions, no robot outside the testbed).

The Robotarium takes a flat set of uploaded files, so `build_submission.py` writes `robotarium/submissions/<name>.py` (not tracked). Each file contains `src/` and the experiment with one configuration, and records the commit it was built from. A run is submitted by uploading that single file as the main file, with four robots; a run of 40 steps takes two to four minutes on the testbed.

A run prints its configuration and a line of metrics to the log: the closed-loop metrics of `src/metrics.py` from the measured positions, the distance to the waypoint at each switch (`tracking_error_*`), the number of waypoints not reached, the share of control steps in which the barrier certificate changes the commanded velocity by more than 0.01 m/s (its solver is accurate to a few mm/s) and the mean change, and the planning time. It also saves `<name>.npy`, a dictionary loaded with `np.load(path, allow_pickle=True).item()`:

| Key in `<name>.npy` | Content |
| --- | --- |
| `config`, `starts`, `hazards` | the run |
| `history` | measured positions at the waypoint switches, shape `(n, steps + 1, 2)`; the input of `src/metrics.py` |
| `target`, `arrival_reason`, `arrival_time`, `arrival_control_step` | commanded waypoint of every executed step, why the team moved on (0 reached, 1 timeout, 2 held by the barrier certificate), and when |
| `t`, `pose`, `goal`, `step_of` | per control step: wall-clock time, poses `(3, n)`, current waypoints, index of the executed step |
| `dxi_nominal`, `dxi_safe`, `dxu` | per control step: velocity of the position controller, velocity after the barrier certificate, unicycle command |
| `plan`, `plan_initial`, `plan_start`, `plan_time`, `plan_sweeps`, `plan_n_grad`, `plan_residual`, `plan_phi`, `plan_control_step` | per planning round |

## Tests (`tests/test_model.py`)

- Every gradient against finite differences, for team and marginal information and for selfish, value-based, and equal relatedness.
- The weighted-potential identity `lambda_i (v_i(P') - v_i(P)) = Phi(P') - Phi(P)` for unilateral changes.
- The selfish game is an exact potential game when `beta = 0`, and selfish gradients are the same for team and marginal information.
- Coverage that a teammate provides later does not change the risk of a robot.
- The projection is feasible, idempotent, and at least as close as a reference solver.
- `Phi` does not decrease over sweeps or centralized iterations, and the solved plans are feasible.

## Files

| File | Role |
| --- | --- |
| `src/model.py` | Utilities and their gradients. |
| `src/planner.py` | Projection, best response, sequential sweeps, centralized planner. |
| `src/simulation.py` | Scenarios, initialization, receding-horizon loop. |
| `src/metrics.py` | Closed-loop metrics. |
| `src/environment.py` | Domain, grid, hazards. |
| `experiments.py` | Paired experiment suites. |
| `paper_tables.py` | Statistics, table rows, Fig. 2. |
| `figures.py` | Fig. 1. |
| `timing.py` | Planning-time measurement. |
| `robotarium/experiment.py` | Robotarium experiment. |
| `robotarium/build_submission.py` | Single-file Robotarium submissions. |
