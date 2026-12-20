# Edge-Cloud Task Offloading for Resource-Constrained Robotic Systems

Python simulation of the research proposal _"Edge-Cloud Task Offloading for
Resource-Constrained Robotic Systems"_. It solves a multi-objective (latency and
robot-side energy) binary task-assignment problem as a Mixed-Integer Linear Program
(CVXPY + HiGHS) and compares it with All-Edge, All-Cloud, a Greedy heuristic and an
exact Exhaustive Search.

> **Scope.** This is a _mathematical-optimization simulation_. It does not deploy or
> benchmark a real VLA model, and it does **not** measure or reproduce Jetson Orin Nano
> Super performance. Published hardware/model numbers are used only as reference points
> for constructing plausible workloads (see [Parameter provenance](#parameter-provenance)).

---

## 1. Installation

Requirements: [Conda](https://docs.conda.io/) (Miniconda/Anaconda), Python 3.12.

```bash
conda env create -f environment.yml
conda activate edge_cloud_opt          # environment name is defined in environment.yml
```

Verify the dependencies and the HiGHS solver:

```bash
python -c "import cvxpy as cp; print(cp.__version__, cp.installed_solvers())"   # must list HIGHS
pytest -q                                                                       # all tests pass
```

## 2. Quick start

Run everything from the project root.

```bash
# Smoke run: Experiment 1, development mode (few instances), with figures
python main.py --experiment exp1 --mode dev

# Full reproduction: all four experiments, 30 instances each, tables and figures
python main.py --experiment all --mode main      # about 2-3 minutes on a laptop

# Re-draw figures from existing CSV files (no re-computation)
python main.py --experiment all --figures-only
```

`main.py` options:

| Option                                   | Meaning                                                                             |
| ---------------------------------------- | ----------------------------------------------------------------------------------- |
| `--experiment {exp1,exp2,exp3,exp4,all}` | experiment(s) to run (`exp3` also runs the supplementary `rho_C` sweep)             |
| `--mode {dev,main}`                      | `dev` = `reproducibility.num_instances_dev` (5), `main` = `num_instances_main` (30) |
| `--n-instances K`                        | override the number of instances                                                    |
| `--n-values N [N ...]`                   | override the task counts N (quick checks)                                           |
| `--config PATH`                          | configuration file (default `configs/default.yaml`)                                 |
| `--out-dir`, `--figures-dir`             | override output directories                                                         |
| `--formats png pdf svg`                  | figure formats (default `png pdf`)                                                  |
| `--skip-figures` / `--figures-only`      | experiments only / figures only                                                     |
| `--full-summary`                         | print the full aggregated tables                                                    |
| `--no-strict`                            | do not abort when a consistency problem is found (problems are still saved)         |
| `--verbose`                              | log every instance                                                                  |

Exit code: `0` on success, `1` on any error. Each module can also be run on its own:
`python -m src.experiments ...`, `python -m src.visualization ...`.

## 3. Project structure

```
edge_cloud_optimization/
  environment.yml          Conda environment
  README.md
  main.py                  pipeline entry point (experiments -> figures -> verification -> manifest)
  configs/default.yaml     ALL system, workload, solver, tolerance and experiment parameters
  src/
    workload.py            heterogeneous task generation (L_E, d, m), reproducible by seed
    system_model.py        single source of truth for latency, energy, references, objective
    optimization.py        latency-only MILP (T_min), D_max, weighted MILP (CVXPY + HiGHS)
    exhaustive_search.py   exact enumeration of all 2^N assignments (small N only)
    baselines.py           All-Edge, All-Cloud, Greedy
    evaluation.py          result records, Greedy gap, feasibility rate, mean/std, consistency checks
    experiments.py         Experiments 1-4, CSV and configuration output
    visualization.py       figures built only from the saved CSV files
  tests/                   pytest suites for every module
  results/data/            CSV files, per-experiment configuration, run manifest
  results/figures/         PNG and PDF figures
  notebooks/               optional exploratory analysis
```

## 4. Model summary

N independent, indivisible tasks, each with `(L_i^E [s], d_i [bit], m_i [MiB])`.
`x_i = 1` runs on the Edge, `x_i = 0` on the Cloud; `y = 1` iff at least one task is offloaded.

```
L_i^C = L_i^E / rho_C
T_E   = sum L_i^E x_i                     T_tx = sum d_i (1 - x_i) / R
T_C   = sum L_i^C (1 - x_i)               T_comm = T_tx + tau * y
T     = max{ T_E , T_comm + T_C }
E     = P0 * T + dPE * T_E + P_tx * T_tx          (robot side only)
T_ref = sum L_i^E                         E_ref = (P0 + dPE) * T_ref
J     = alpha * T / T_ref + beta * E / E_ref      (alpha + beta = 1)
s.t.  sum m_i x_i <= M_E ,   T <= D_max = kappa * T_min + eps
```

Assumptions (from the proposal): Edge and Cloud branches run concurrently; tasks inside a
branch run sequentially; Cloud tasks are transmitted sequentially; transmission and Cloud
execution are not pipelined; one RTT per offloaded batch; constant power values; the Cloud has
sufficient memory; Cloud-side energy is excluded; RTT waiting energy is included through `P0*T`.

## 5. Algorithms

**MILP pipeline** (`optimization.solve_pipeline`, proposal Section IV)

1. Latency-only MILP: minimize `t` s.t. memory, `t >= T_E`, `t >= T_comm + T_C`, Cloud-indicator
   constraints and no deadline -> `T_min`.
2. `D_max = kappa * T_min + eps`.
3. Weighted MILP: minimize `J` with the auxiliary variable `t` and `t <= D_max`.
4. Every solver output is re-evaluated with the direct equations of `system_model.py`
   (integrality, `y` consistency, memory, deadline, `t` equals the maximum branch latency,
   solver objective equals the direct objective). A result counts as a solution only if
   the solver reports `optimal` **and** all checks pass.

**Exhaustive Search** (`exhaustive_search.exhaustive_search`): independent of the MILP; enumerates
all `2^N` codes (`x_i = (code >> i) & 1`) in vectorized chunks, computes `T_min` itself, derives
`D_max`, and returns the feasible assignment with minimum `J`. The winner is re-evaluated with the
direct equations. Refuses `N > exhaustive_search.max_tasks` (20); it is never run for N = 20 or 30
in the experiments (`exhaustive_N_values: [5, 10]`).

**Baselines** (`baselines.py`, all use the same `D_max` as the MILP):

- _All-Edge_ (`x = 1`) and _All-Cloud_ (`x = 0`) always return an assignment, but their
  feasibility (memory, deadline) is reported separately and never presented as feasible when it is not.
- _Greedy_: tasks sorted by descending `L_i^E` (stable); for each task both placements are evaluated on
  the partial assignment (unassigned tasks excluded; `T_ref`, `E_ref` of the full instance); infeasible
  placements (partial memory or deadline) are discarded; the lower partial `J` wins (ties -> Edge, from
  config). If neither placement is feasible the algorithm stops and reports failure.

## 6. Equation-to-code map

| Proposal equation                                                   | Implementation                                                                                                                           |
| ------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------- |
| `L_i^C = L_i^E / rho_C` (cloud_task_latency)                        | `system_model.cloud_latency_s`; `optimization._build_problem`                                                                            |
| Cloud indicator constraints (cloud_indicator_lower/upper)           | `system_model.cloud_indicator`, `cloud_indicator_constraints_satisfied`; `optimization._build_problem` (`y >= 1 - x`, `y <= sum(1 - x)`) |
| `T_E` (edge_latency)                                                | `system_model.edge_latency_s`                                                                                                            |
| `T_tx` (transmission_latency)                                       | `system_model.tx_latency_s`                                                                                                              |
| `T_comm` (communication_latency)                                    | `system_model.comm_latency_s`                                                                                                            |
| `T_C` (cloud_latency)                                               | `system_model.cloud_latency_s`                                                                                                           |
| `T` (total_latency)                                                 | `system_model.total_latency_s`                                                                                                           |
| `E_0, E_E, E_comm, E` (baseline/edge/communication/total_energy)    | `system_model.energy_J`                                                                                                                  |
| `alpha + beta = 1` (weights)                                        | `SystemParams.validate`                                                                                                                  |
| `T_ref`, `E_ref` (latency/energy_reference)                         | `system_model.reference_values`                                                                                                          |
| `J` (objective); `J_All-Edge = 1`                                   | `system_model.evaluate_assignment`; tested in `tests/test_system_model.py`                                                               |
| Edge memory (edge_memory)                                           | `evaluate_assignment` (`memory_ok`); MILP row `(m/M_E) @ x <= 1`                                                                         |
| Deadline (deadline)                                                 | `evaluate_assignment` (`deadline_ok`); MILP row `t <= D_max`                                                                             |
| `T_min` (minimum_latency, latency_only_milp)                        | `optimization.solve_latency_only`; by enumeration in `exhaustive_search`                                                                 |
| `D_max = kappa*T_min + eps` (relative_deadline, deadline_tolerance) | `system_model.deadline_from_tmin`                                                                                                        |
| `t >= T_E`, `t >= T_comm + T_C` (linearization1/2)                  | `optimization._build_problem`                                                                                                            |
| MILP objective and problem (milp_objective, milp_problem)           | `optimization._build_problem`, `solve_weighted`                                                                                          |
| MILP algorithm (five steps)                                         | `optimization.solve_pipeline`                                                                                                            |
| Exhaustive Search, `2^N`, `O(N 2^N)`                                | `exhaustive_search.exhaustive_search`                                                                                                    |
| All-Edge, All-Cloud                                                 | `baselines.all_edge`, `baselines.all_cloud`                                                                                              |
| Greedy                                                              | `baselines.greedy`                                                                                                                       |
| Feasibility rate FR (feasibility_rate)                              | `evaluation.aggregate` -> `feasibility_rate_pct`                                                                                         |
| Edge share `P_E`, `P_C = 100 - P_E`                                 | `AssignmentMetrics.edge_ratio_pct`; columns `edge_ratio_pct`, `cloud_ratio_pct`                                                          |
| Greedy gap (greedy_gap)                                             | `evaluation.greedy_gap_pct`, `evaluation.add_greedy_gap` -> `greedy_gap_pct`                                                             |
| Mean and standard deviation over instances                          | `evaluation.aggregate` (sample std, `ddof = 1`)                                                                                          |

## 7. Experiments

| Experiment                           | Swept variable(s)                                                                    | Output name(s)  |
| ------------------------------------ | ------------------------------------------------------------------------------------ | --------------- |
| 1. Baseline comparison               | N in {5, 10, 20, 30}; MILP, All-Edge, All-Cloud, Greedy, Exhaustive (N in {5, 10})   | `exp1_baseline` |
| 2. Latency-energy trade-off          | alpha in {0, .2, .4, .5, .6, .8, 1}, beta = 1 - alpha; N in {10, 20}                 | `exp2_tradeoff` |
| 3. Network sensitivity               | R in {1, 5, 10, 25, 50, 100} Mbps x tau in {5, 20, 50} ms (full grid); N in {10, 20} | `exp3_network`  |
| 3b. Cloud capability (supplementary) | rho_C in {2, 4, 8}; N in {10, 20}                                                    | `exp3_rho_C`    |
| 4. Deadline sensitivity              | kappa in {1, 1.2, 1.5, 2, 3}; N in {10, 20}                                          | `exp4_deadline` |

Instance `k` uses seed `base_seed + k` (`reproducibility.base_seed`, default 2026). With
`common_random_numbers: true` the same instances are reused for every method and every swept value,
so differences are not caused by different workloads. Experiments 2-4 also run Exhaustive Search for
N = 10, which gives an additional MILP verification.

## 8. Output files

`results/data/` (`<exp>` is one of the output names above):

| File                             | Content                                                                                                                                                                                                                                                                                                                                                                                                                                                                               |
| -------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `<exp>_raw.csv`                  | one row per (method, instance, setting): assignment bits `x_bits` (read it with `dtype={"x_bits": str}`), `T_s`, `T_E_s`, `T_tx_s`, `T_comm_s`, `T_C_s`, `E_J` (+ components), `J`, `T_ref_s`, `E_ref_J`, `edge_ratio_pct`, `memory_ok`, `deadline_ok`, `feasible`, `has_solution`, `d_max_s`, `T_min_s`, `runtime_s`, `mip_gap`, `status`, `greedy_gap_pct`, and the setting columns (`N`, `seed`, `rho_C`, `bandwidth_Mbps`, `rtt_ms`, `kappa`, `alpha`, `beta`, `edge_memory_MiB`) |
| `<exp>_agg.csv`                  | per group: `n_instances`, `n_with_solution`, `n_feasible`, `feasibility_rate_pct`, and `<metric>_mean` / `<metric>_std` over all rows **with a solution**                                                                                                                                                                                                                                                                                                                             |
| `<exp>_agg_feasible.csv`         | same, restricted to **feasible** rows                                                                                                                                                                                                                                                                                                                                                                                                                                                 |
| `<exp>_config.yaml`              | experiment name, mode, number of instances, seeds, settings (internal units), package versions, and the full configuration used                                                                                                                                                                                                                                                                                                                                                       |
| `<exp>_validation.txt`           | only if consistency problems were found                                                                                                                                                                                                                                                                                                                                                                                                                                               |
| `run_manifest_<experiment>.yaml` | command line, mode, instance count, size and SHA-256 of every output file                                                                                                                                                                                                                                                                                                                                                                                                             |

Reading the aggregates: `feasibility_rate_pct` counts all instances (a failed method counts as
infeasible). For All-Edge and All-Cloud the means in `*_agg.csv` describe an assignment that may
violate the memory or deadline constraint; they are reference values and must be reported together
with `feasibility_rate_pct` (or taken from `*_agg_feasible.csv`). Greedy means are computed over the
instances where Greedy found a feasible solution, so they are not over the same instances as MILP;
the Greedy gap, in contrast, is computed pairwise per instance.

`results/figures/` (PNG 300 dpi and PDF): `fig_exp1_metrics`, `fig_exp1_feasibility_runtime`,
`fig_exp2_tradeoff`, `fig_exp3_heatmaps_N<n>`, `fig_exp3_lines`, `fig_exp3_rho_C`,
`fig_exp4_deadline`. Colour encodes the method, line style the number of tasks N, hatched bars
mark methods that are not 100 % feasible, and each figure footer states the fixed settings. Before
plotting, `visualization.load_experiment` rejects stale or inconsistent inputs (missing columns, seeds
different from the saved configuration, aggregates that do not reproduce from the raw rows).

## 9. Parameter provenance

Every parameter in `configs/default.yaml` carries a tag.

| Tag                 | Meaning                                    | Examples                                                                                                                                                       |
| ------------------- | ------------------------------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Published reference | used only as an anchor                     | SmolVLA-450M, 2 camera views of 512 x 512, action chunk of 50; Jetson Orin Nano Super 8 GB, 67 INT8 TOPS; 120 ms per action chunk and 1,146 MiB process memory |
| `[ASSUMPTION]`      | simulation assumption (proposal, Table IV) | `rho_C`, `R`, `tau`, `P0`, `dPE`, `P_tx`, `M_E`, `kappa`, `alpha`, `beta`                                                                                      |
| `[GENERATED]`       | generated workload parameters              | per-task `L_i^E`, `d_i`, `m_i`                                                                                                                                 |
| `[IMPL]`            | implementation choice                      | tolerances, solver options, seeds, `max_tasks`                                                                                                                 |
| Actual results      | produced by this code                      | everything in `results/`                                                                                                                                       |

Workload generator: each of `L^E`, `d`, `m` is `clip(median * exp(sigma * Z), lower, upper)`, `Z ~ N(0, 1)`.
The 120 ms and 1,146 MiB reference values are **not** assigned to every task: 120 ms anchors the median
of `L^E` (30-500 ms range), and 1,146 MiB is only the upper bound of `m`. The upper bound of `d`
(12.58 Mbit) is the raw size of two 512 x 512 RGB uint8 images. Instances are nested across N
(the first n tasks of a larger instance equal the smaller instance for the same seed).

## 10. Implementation decisions and interpretations to state in the report

- **Units.** Internal units are s, bit, MiB, W, J. Mbps -> bit/s (x 1e6), ms -> s, and the 6 GB memory
  budget is interpreted as 6 GiB = 6144 MiB (binary units, consistent with the MiB reference value).
- **Deadline tolerance.** `D_max = kappa * T_min + eps` with `eps = deadline_eps_rel * T_min`
  (relative, default 1e-6) instead of a fixed 1e-9 s, so the tolerance scales with the instance.
- **Verification tolerances.** Relative tolerances with an absolute floor (`tolerances` section);
  MILP and Exhaustive objectives are compared with `objective_match_rel`.
- **Solver scaling.** The solver uses `t / T_ref` and normalized constraint rows
  (algebraically equivalent); reported latencies are always recomputed from the direct equations.
- **Solver settings.** HiGHS, single thread, fixed seed, `mip_rel_gap = 1e-9`, 300 s limit per solve.
- **MILP runtime** in the CSV files is the sum of the two solves (latency-only + weighted).
- **Ties.** Exhaustive Search returns the smallest code among optimal assignments and records how
  many assignments are within tolerance of the optimum (`n_near_optimal`); several optimal
  assignments can exist, so MILP and Exhaustive are compared by objective value, not by assignment.

## 11. Validation

Automated tests (`pytest -q`) cover: generated parameters are valid and positive; all equations
against hand calculations; `J_All-Edge = 1` without actual constraints; All-Edge `x = 1, y = 0` and
All-Cloud `x = 0, y = 1`; Cloud-indicator constraints; memory and deadline satisfaction of feasible
solutions; MILP latency, energy and objective equal to the direct recalculation; auxiliary `t` equal to
the maximum branch latency; MILP equal to Exhaustive Search on small instances; `alpha = 0`, `alpha = 1`
and `kappa = 1`; explicit handling of infeasible and failed solves; experiment row counts, reproducibility
and file output; figure inputs and labels; the full `main.py` pipeline.

At run time, `evaluation.validate_records` checks every record (assignment counts, `y` consistency,
energy decomposition, `T = max(T_E, T_comm + T_C)`, `J` recomputed from `T` and `E`, feasibility flags,
no feasible method better than the MILP, MILP equals Exhaustive). Any problem is written to
`<exp>_validation.txt` and aborts the run unless `--no-strict` is given.

## 12. Limitations

Constant power values and a fixed network (no dynamics, no channel sharing); sequential execution
inside each branch without pipelining (a conservative estimate of the Cloud branch); no Cloud-side
energy; independent tasks without dependencies; a weighted-sum scalarization (one Pareto point per
weight); task counts up to 30; no real hardware measurements. All numerical results depend on the
assumed parameters in `configs/default.yaml` and should be reported as simulation results.

## 13. Simulation Results

This section presents the simulation results from the four experiments. All figures are generated from the experimental data saved in `results/data/`.

### 13.1. Experiment 1: Baseline Comparison

Comparison of MILP, All-Edge, All-Cloud, Greedy, and Exhaustive Search in terms of latency, robot-side energy consumption, objective value, feasibility, and computational runtime.

**Performance Metrics**

![Experiment 1 - Performance Metrics](results/figures/fig_exp1_metrics.png)

**Feasibility and Runtime**

![Experiment 1 - Feasibility and Runtime](results/figures/fig_exp1_feasibility_runtime.png)

### 13.2. Experiment 2: Latency-Energy Trade-off

Evaluation of how different objective weights (`alpha` and `beta`) affect task allocation, system latency, and robot-side energy consumption.

![Experiment 2 - Latency-Energy Trade-off](results/figures/fig_exp2_tradeoff.png)

### 13.3. Experiment 3: Network Sensitivity

Analysis of the effects of network bandwidth (`R`) and round-trip time (`tau`) on task offloading decisions and system performance.

**Network Sensitivity with N = 10 Tasks**

![Experiment 3 - Network Sensitivity N10](results/figures/fig_exp3_heatmaps_N10.png)

**Network Sensitivity with N = 20 Tasks**

![Experiment 3 - Network Sensitivity N20](results/figures/fig_exp3_heatmaps_N20.png)

**Network Sensitivity Trends**

![Experiment 3 - Network Sensitivity Lines](results/figures/fig_exp3_lines.png)

**Supplementary Experiment: Cloud Computing Capability**

Evaluation of the impact of Cloud computing capability (`rho_C`) on task allocation and system performance.

![Experiment 3 - Cloud Capability](results/figures/fig_exp3_rho_C.png)

### 14.4. Experiment 4: Deadline Sensitivity

Investigation of how the deadline relaxation factor (`kappa`) affects feasible task assignments, latency, energy consumption, and optimization performance.

![Experiment 4 - Deadline Sensitivity](results/figures/fig_exp4_deadline.png)

## 14. References

Model and hardware reference values come from the sources cited in the research proposal
(SmolVLA, NVIDIA Jetson Orin Nano Super specification, the ExecuTorch-TensorRT blog post, the
`jetson-orin-nano-vla` benchmark repository and the LeRobot SmolVLA configuration).
