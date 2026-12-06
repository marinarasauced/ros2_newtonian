# Benchmarks

- [File structure](#file-structure)
- [`rtf`, `trial`, `seeds`](#rtf-trial-seeds)
- [`robot`](#robot)
- [`limits` and `controllers`](#limits-and-controllers)
- [`axes`](#axes)
- [`suites`](#suites)
- [Thresholds and pass rule](#thresholds-and-pass-rule)
- [Outputs and resuming](#outputs-and-resuming)
- [Example controller](#example-controller)

## File structure

The config file `config/benchmarks.yaml` of `newtonian_benchmarks` is a parameter file for the node `benchmark`. It holds a whole run : the robot with its simulator scene, the controllers, the factors to vary, and the suites that cross them.

```yaml
/**/benchmark:
  ros__parameters:
    rtf: auto                    # real-time factor ('auto' or positive number)
    video: auto                  # 'auto' (failures + 1 rep), 'all', or 'none'
    plot: true                   # generate plots automatically after the run
    reference_controller: ""     # optional baseline name for delta columns in summary.csv
    trial: {...}                 # defaults of every trial
    seeds: [42, 43, 44, 45, 46]
    robot: {...}                 # robot scene, namespace, topics, thresholds, pass rule
    limits: {...}                # command velocity envelope
    controllers: [...]           # controllers (and optional auxiliary stacks) under test
    axes: {...}                  # library of factors
    suites: {...}                # suites that cross the factors
```

Run it via `ros2 launch` or `ros2 run`:

```zsh
ros2 launch newtonian_benchmarks bench.launch.py only:=smoke video:=true plot:=true
ros2 launch newtonian_benchmarks plot.launch.py dirs:=results
```

Or directly via CLI (`ros2 run newtonian_benchmarks bench [--out results]`):

| Flag | Description |
|---|---|
| `--config <name\|uri\|path>` | config file in `config/`, `package://` URI, or path (default `benchmarks`) |
| `--only a,b` | run only the listed suites |
| `--only-controller a,b` | run only the listed controllers |
| `--seeds 42,43,44` | override suite seeds from the command line |
| `--terrain flat,smooth,stairs` | override the `terrain` axis with terrain presets from the command line |
| `--resume` | resume an interrupted run in `--out` (accepts a timestamped run dir, `results/latest`, or root `results`; verifies `config_hash` including external config YAMLs) |
| `--limit N` | run only the first `N` trials |
| `--rtf F\|auto` | override real-time factor (`auto` or positive float) |
| `--domain D` | ROS 2 domain ID (default `60`) |
| `--reanalyze` | recompute metrics, `trials.csv`, and `summary.csv` from saved trial CSVs in `--out` |
| `--video` / `--no-video` | enable (`auto`) or disable (`none`) tiled MP4 rendering (launch arg `video:=true\|false`) |
| `--video-mode auto\|all\|none` | explicit video selection policy (`auto` = failing seeds + 1 rep per scenario; launch arg `video_mode:=...`) |
| `--plot` / `--no-plot` | enable or disable generating plots automatically after the run (launch arg `plot:=true\|false`) |

Offline plotting (no ROS required, auto-resolves `results/latest`, supports comparing multiple results folders):

```zsh
ros2 run newtonian_benchmarks plot <results> [<results2> ...] [--kinds overview,survival,envelope,compare,health] [--scenario <name>] [--seed <N>] [--controller <name>] [--format png|pdf|svg]
```

Additional on-demand `--kinds` values: `failures` (standalone failure-mode bar chart) and `video` (render `compare_s<seed>.mp4` offline from saved traces).

The sweep part (`trial`, `axes`, `suites`) does not name a robot, a scene, or a topic. Velocities are fractions of the command limits, pushes are multiples of body weight, and terrain keys ending in `_rel` are multiples of nominal standing height.

## `rtf`, `trial`, `seeds`

| Key | Description |
|---|---|
| `rtf` | real-time factor of the run. `1.0` is real time. `auto` finds the highest factor at which simulator and controller keep up, among `rtf_candidates` (default `[1.0, 1.25, 1.5, 2.0, 3.0, 4.0]`) |
| `trial` | defaults of every trial : `duration` (s of sim time), `settle` (s of standing before the command), `profile` (`step`, `ramp`, `sine`, `stop_and_go`), profile keys (`ramp`, `freq`, `go`), and optional `yaw_hold` (`true`/`false`, active only when `wz == 0`). `height` comes from `robot` |
| `seeds` | one trial for each sweep point and seed. Sets the simulator RNG seed (sensor noise, jitter, drop), `${SEED}` for restarted processes, and any terrain with `seed: "trial"` |
| `latency_mode` | `"add"` (default, adds `sensor_latency` / `cmd_latency` on top of each sensor's configured baseline latency) or `"set"` (replaces baseline latency) |

## `robot`

| Key | Description |
|---|---|
| `name` | name of the robot |
| `namespace` | optional ROS 2 namespace (e.g. `unitree_go2`, or `""` for root) applied via `-r __ns:=/<namespace>` to the simulator, benchmark node, and controller stack so all relative topics resolve cleanly |
| `height` | nominal base height in m (default command height and unit of `*_rel` terrain keys) |
| `topics` | `ground_truth` (noise-free odometry read by the benchmark only), `joint_state`, `joint_command` |
| `defaults` | `thresholds` and `pass` of the suites ; suites can override individual keys |
| `scene` | either a path / `package://` URI to a `newtonian` YAML, `{base: "package://newtonian/config/unitree_go2.yaml", overrides: {...}}` (deep-merged), or an inline parameter tree |

The benchmark scene typically overrides `sim.viewer: "none"`, `sim.viewer_thread: false`, `drives.*.lazy: false`, and adds a clean `ground_truth` odometry sensor.

## `limits` and `controllers`

`limits` is the claimed envelope `vx`, `vy`, `wz` as `[min, max]`. `controllers` is a list of controller stacks under test (or a single `controller:` block).

| Key | Description |
|---|---|
| `name` | controller name (`controller` column of `trials.csv` and `summary.csv`) |
| `command.topic` | where the benchmark publishes `newtonian_msgs/CommandBase` |
| `launch.cmd` | main controller command line (`${VAR}`, `${SEED}`, and `${OUT}` are expanded) |
| `nodes` | optional list of auxiliary stack processes (`{name, cmd, reset?}`), e.g. odometry or terrain estimators, each logged to its own file and health-checked during trials |
| `reset` | `"none"` (default ; keep running across simulator resets) or `"restart"` (restart process before each trial, passing the trial's `${SEED}`) |
| `reset_services` | optional list of `std_srvs/Trigger` services called on trial reset (e.g. `["odometry/reset"]`) so estimators reset cleanly without process restarts |
| `rate_hz` | expected rate of `CommandJoints` |
| `startup_timeout` | s until initial joint commands arrive (default `90`) |

## `axes`

`axes` is a library of factors. Each entry is a list of values, `{from_limits: vx, n: 5, scale: 1.0}`, or `{frac_of: vx, values: [0.3, 0.6]}`.

| Axis | Values |
|---|---|
| `vx`, `vy`, `wz`, `height`, `yaw_hold` | command parameters (`yaw_hold` captures heading at the end of `settle` when `wz == 0`) |
| `profile` | `step`, `ramp`, `sine`, `stop_and_go` |
| `terrain` | `"flat"`, a preset name (`"smooth"`, `"slope"`, `"stairs"` from `newtonian/config/terrains/`), `{preset: "smooth", amplitude: 0.45, seed: 42}`, or a raw `{kind: flat\|slope\|smooth\|stairs, ...}` dict. Keys ending in `_rel` scale by `robot.height`. Setting `seed: "trial"` couples terrain generation to each trial seed (note : each unique terrain seed builds its own simulator scene). Non-flat terrains replace `groundplane` and ensure `solver.mujoco.nconmax >= 850` |
| `friction` | friction coefficient of all shapes |
| `payload`, `payload_frac` | kg added to the base, or fraction of robot mass |
| `push` | `"none"` or `{dir: ±x\|±y\|±z\|rx\|ry\|rz, force_body_weight\|force, duration, at}` (or a list of pushes) |
| `cmd_latency`, `sensor_latency` | s, in sim time (additive over baseline sensor latency by default) |
| `jitter`, `drop` | uniform jitter (±s) and drop probability of commands and sensors |
| `start` | start state offsets : `xyz`, `rpy`, `v`, `w`, `joint_std`, `joint_q` |
| `rtf` | real-time factor of the trial |

## `suites`

Each suite crosses the axes it lists in `cross`, and every combination is a trial for each seed.

| Key | Description |
|---|---|
| `cross` | axes to cross |
| `sampling` | `grid` (default), `random` (`samples`, `sampling_seed`), or `ablation` |
| `trial`, `thresholds`, `pass`, `fixed`, `sim` | merged key by key over top-level defaults |
| `seeds` and any other key | replace the default |

## Thresholds and pass rule

Height and roll/pitch metrics are evaluated **relative to the local terrain surface** (`height_rel = z - ground_z(x, y)`, and roll/pitch against a footprint-smoothed local surface normal), while `fall_tilt` checks world vertical tilt.

**Thresholds (`robot.defaults.thresholds`):**

| Threshold | Default | Description |
|---|---|---|
| `fall_tilt` | `1.0` rad | world-vertical tilt that counts as a fall |
| `fall_height` | `0.10` m | height above local terrain below which a collapse counts as a fall |
| `rp_limit` | `0.35` rad | terrain-relative roll and pitch limit for `rp_exceed_frac` |
| `transient` | `1.0` s | initial window excluded from steady-state metrics |
| `gait_window` | `0.45` s | moving-average window (~1 gait cycle) for smoothed speed and `vx_osc` |
| `stall_ratio`, `stall_duration` | `0.40`, `1.5` s | smoothed speed ratio below `stall_ratio` for `stall_duration` flags a stall |
| `saturation_level` | `0.98` | fraction of joint `effort_limit` counted as torque saturation |
| `warn_speed_ratio_low`, `warn_speed_ratio_high` | `0.90`, `1.15` | non-fatal speed-ratio warning band |
| `warn_saturation_frac` | `0.10` | non-fatal torque-saturation warning threshold |
| `warn_overrun_ratio` | `0.70` | fraction of `overrun_frac` that triggers a health warning band |
| `recover_tilt`, `recover_vel`, `recover_wz` | `0.10` rad, `0.15` m/s, `0.30` rad/s | recovery margins above pre-push baseline |
| `recover_smooth`, `recover_hold`, `recover_window` | `0.3` s, `0.5` s, `4.0` s | smoothing, hold, and search windows after a push |
| `overrun_frac` | `0.10` | maximum allowed late-frame share for `rt_ok` |
| `gap_limit` | `0.10` s | maximum allowed pause between joint commands for `rt_ok` |

**Pass criteria (`robot.defaults.pass`, overridable per suite):**

| Key | Description |
|---|---|
| `min_speed_ratio`, `max_speed_ratio` | allowed steady-state speed ratio on locomotion trials |
| `max_heading_err`, `max_drift` | maximum heading error (rad) and lateral drift (m) on straight locomotion trials |
| `max_rp_exceed_frac` | maximum share of time exceeding `rp_limit` |
| `max_rmse_ss_vx`, `max_rmse_ss_vy`, `max_rmse_ss_wz` | maximum steady-state velocity RMSE |
| `require_recovery` | require recovery from all pushes (`1` / `true`) |

A trial passes if it does not fall, satisfies `rt_ok`, meets every configured `pass` criterion, and recovers when `require_recovery` is enabled. Non-fatal conditions (speed near limits, high torque saturation, or sim overruns in the warning band) are recorded as warnings rather than failures.

## Outputs and resuming

Each fresh run creates a timestamped directory under `--out` (default `results`): `results/YYYY-MM-DD_HH-MM-SS/` and updates the `results/latest` symlink so successive runs never overwrite each other.

Each run directory contains:
- `overview.png` : run-level pass/fail matrix, locomotion pass counts, failure modes, and trust/health footer
- `summary.csv` : one row per `(suite, scenario, controller)` with means, worst values, reference deltas, health flags, and locomotion ranks
- `trials.csv` : one row per trial (ordered columns, constant parameters moved to `meta/run.json`, single failure/warning `label`)
- `figures/` : run-level figures (`survival.png`, `envelope_<axis>.png`, and `health.png` when real-time issues occur)
- `scenarios/<suite>__<scenario>/` :
  - `compare.png` : multi-controller comparison plot (5-panel locomotion layout or 4-panel stance layout)
  - `compare_s<seed>.mp4` : side-by-side tiled video of all controllers for that scenario & seed (when video is enabled)
  - `<controller>__s<seed>.csv.gz` : merged per-trial time-series (ground truth, commands, joints)
  - `<controller>__s<seed>_events.csv` : push/disturbance event log (omitted when empty)
- `meta/` : `run.json` (config paths, SHA-256 hashes of configs and binaries, ranking rule, constant params, host/GPU metadata), `config/` (frozen YAML snapshots), `scenes/` (generated simulator YAMLs), `logs/` (process logs), `progress.jsonl` (resume log), `health.csv`, and `trials/*.json`

## Example controller

`ros2 run newtonian_benchmarks example` is a minimal Python stand controller for `unitree_go2` (configurable parameters: `rate`, `kp`, `kd`, `busy_ms`, `joint_command`, `base_command`, `joint_states`, defaulting to `/unitree_go2/*`).

To benchmark an external controller stack with auxiliary estimator nodes, add an entry under `controllers:` in your own config file:

```yaml
controllers:
  - name: my_controller
    command: {topic: base_command}
    rate_hz: 500
    reset: none
    reset_services: ["odometry/reset"]
    nodes:
      - name: odometry
        cmd: ["ros2", "run", "my_odometry", "odometry", "--ros-args", "--params-file", "${ODOM_CFG}", "-p", "use_sim_time:=true"]
    launch:
      cmd: ["ros2", "run", "my_controller", "controller", "--ros-args", "--params-file", "${CTL_CFG}", "-p", "use_sim_time:=true"]
    startup_timeout: 60
```
