# Runtime

- [Launch](#launch)
- [Visualizer](#visualizer)
- [Topics](#topics)
- [Services](#services)
- [Change the scene at runtime](#change-the-scene-at-runtime)
- [Viewer](#viewer)

## Launch

```zsh
ros2 launch newtonian sim.launch.py config:=<scene>
```

| `config` value | File used |
|---|---|
| none | `config/racecar.yaml` of the installed package |
| a name, for example `racecar` | `config/<name>.yaml` of the installed package |
| an absolute path | that file |

A relative path is read as a name. Use an absolute path for files outside the package.

**Launch arguments:**

| Argument | Default | Description |
|---|---|---|
| `config` | `racecar` | scene config name in `config/` or absolute YAML path |
| `namespace` | `""` | optional ROS 2 namespace for the simulator node |
| `terrain` | `""` | terrain preset name in `config/terrains/` (`flat`, `slope`, `smooth`, `stairs`) or absolute YAML path |
| `step_height` | `""` | optional override for stair `step_height` (m) |
| `step_length` | `""` | optional override for stair `step_length` (m) |
| `slope_angle` | `""` | optional override for slope `angle` (°) |
| `use_sim_time` | `true` | sets `use_sim_time` for the nodes of this launch. The simulator always steps on wall-clock time |

## Visualizer

`viz.launch.py` runs `newtonian_viz`, a kinematics-only OpenGL viewer that subscribes to robot odometry, joint states, and `MarkerArray` topics (useful when running the simulator headless):

```zsh
ros2 launch newtonian viz.launch.py config:=unitree_go2 namespace:=unitree_go2
```

| Argument | Default | Description |
|---|---|---|
| `config` | `unitree_go2` | robot config name in `config/` or absolute YAML path |
| `namespace` | `""` | optional ROS 2 namespace |
| `marker_topics` | `""` | optional comma-separated `MarkerArray` topics override |

## Topics

| Topic | Type | Direction |
|---|---|---|
| `/clock` | `rosgraph_msgs/Clock` | out, one message per frame |
| sensor topics | per sensor type, see [`sensors`](configuration.md#sensors) | out |
| input topics | per input type, see [`inputs`](configuration.md#inputs) | in |

Message stamps use simulation time, which starts at 0. Set `use_sim_time` to `true` in the nodes that read them.

The node itself runs on wall-clock time. It steps one frame each `1 / (frame_rate × real_time_factor)` s. If it cannot keep this rate, it logs a warning every 5 s.

## Services

Services are exposed under the node's private namespace (`/<namespace>/newtonian/...`, or `/newtonian/...` when `namespace` is empty):

| Service | Type | Action |
|---|---|---|
| `~/pause` | `std_srvs/SetBool` | `true` pauses, `false` resumes |
| `~/reset` | `std_srvs/Trigger` | returns the scene to its start state |
| `~/rebuild` | `std_srvs/Trigger` | builds the scene again from the current parameters |
| `~/configure` | `newtonian_srvs/Configure` | JSON request/response hook for runtime disturbances and queries |

```zsh
ros2 service call /newtonian/pause std_srvs/srv/SetBool "{data: true}"
ros2 service call /newtonian/reset std_srvs/srv/Trigger
```

**`~/configure` JSON keys** (used by `newtonian_benchmarks` or custom scripts without rebuilding the scene):

| Key | Action |
|---|---|
| `reset`, `defaults` | reset the scene; restore original friction, payload, and sensor/input delays |
| `seed` | reseed the simulator RNG (noise, jitter, drop) |
| `friction`, `payload_mass` | scale shape friction or base mass/inertia at runtime |
| `state` | start state offset (`xyz`, `rpy`, `v`, `w`, `joint_std`, `joint_q`), applied after warm-up |
| `push` | list of `{force, torque, start, duration, body}` wrenches applied inside the physics step |
| `inputs`, `sensors` | `{name or "*": {latency, latency_add, jitter, drop}}` |
| `rtf` | change the real-time factor |
| `timing`, `query` | return step timing stats since last call; `"info"` returns scene metadata |

A reset sets the time to 0, the robot to its start pose and joint positions, and the drive targets to their start values. It clears the last input commands, and turns off lazy drives again.

## Change the scene at runtime

1. Change one or more parameters.
2. Call `rebuild`.

```zsh
ros2 param set /newtonian sim.substeps 8
ros2 service call /newtonian/rebuild std_srvs/srv/Trigger
```

To load many changes, put them in a parameter file and use `ros2 param load /newtonian <file>`.

A rebuild makes a new scene: time starts at 0 again, and topics are created again. If the rebuild fails, the old scene continues to run, and the service response gives the error.

## Viewer

With `sim.viewer: "gl"`, the node opens an OpenGL window. When you close the window, the node stops.

**Control panel** (right side of the window):

| Button | Action |
|---|---|
| Pause / Resume | stops or starts stepping |
| Step | one frame, when paused |
| Reset | same as the `reset` service |

**Mouse and keyboard:**

| Input | Action |
|---|---|
| left drag | look around |
| middle drag | orbit the camera |
| Shift + middle drag | pan the camera |
| Ctrl + middle drag | move the camera nearer or farther |
| scroll | move the camera nearer or farther |
| Ctrl + scroll | change the field of view |
| right drag on a body | pull the body |
| W A S D, arrow keys | move the camera |
| Q, E | move the camera down, up |
| Space | pause or resume |
| `.` | one frame, when paused |
| F | point the camera at the model |
| H | show or hide the panels |
| Esc | close the window |
