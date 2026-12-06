# newtonian

![Ubuntu](https://img.shields.io/badge/Ubuntu-26.04-E95420?logo=ubuntu&logoColor=white)
![ROS 2](https://img.shields.io/badge/ROS_2-Lyrical-22314E?logo=ros&logoColor=white)
![Python](https://img.shields.io/badge/Python-3.14-3776AB?logo=python&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-yellow)

ROS 2 packages wrapping the [Newton](https://github.com/newton-physics/newton) physics engine. Scenes (environments, robots, sensors, inputs, solvers) are defined in a single YAML parameter file and can be rebuilt or reconfigured at runtime.

![Unitree Go2 on smooth terrain](docs/images/terrains/smooth.png)

| Package | Description |
|---|---|
| `newtonian` | Simulator node (`sim`), kinematics/marker viewer (`viz`), scene configs, terrains, and robot descriptions |
| `newtonian_msgs` | ROS 2 message definitions (`CommandBase`, `CommandJoints`) |
| `newtonian_srvs` | ROS 2 service definitions (`Configure`) |
| `newtonian_benchmarks` | Standalone controller benchmarking, metrics, plotting, and video comparison suite |

## License

This package is released under an [MIT license](LICENSE).

Authors : [Marina Nelson](https://github.com/marinarasauced) <br/>
Maintainer : Marina Nelson, marinarasauced@outlook.com

Parts of this repository (benchmarking, code reviews, documentation) were developed with AI coding assistance. All AI contributions were reviewed, tested, and applied by the author.

## Contents

- [Requirements](#requirements)
- [Installation](#installation)
- [Usage](#usage)
- [Docs](#docs)

## Requirements

| Component | Version tested |
|---|---|
| ROS 2 | Lyrical |
| Python | 3.14 |
| Newton | 1.8.0 |
| Warp | 1.18.0 |
| GPU (optional) | NVIDIA, CUDA 13 |

Install Python dependencies into a virtual environment (site-packages installation works but is not recommended) and ROS dependencies with `rosdep`.

## Installation

Clone the repository into your ROS 2 workspace:

```zsh
cd ~/ros2_ws/src
git clone https://github.com/marinarasauced/ros2_newton newtonian
```

Create a virtual environment and install the Python dependencies:

```zsh
python3 -m venv --system-site-packages ~/.virtualenvs/newtonian
source ~/.virtualenvs/newtonian/bin/activate
pip install -r ~/ros2_ws/src/newtonian/requirements.txt
```

Install ROS dependencies and build the packages:

```zsh
cd ~/ros2_ws
rosdep install --from-paths src/newtonian --ignore-src -r -y
python3 -m colcon build --symlink-install --packages-select newtonian_msgs newtonian_srvs newtonian newtonian_benchmarks
source install/setup.zsh
```

With `--symlink-install`, edits to existing Python modules and `config/*.yaml` files take effect without rebuilding.

## Usage

### Simulator

Start the default racecar scene:

```zsh
ros2 launch newtonian sim.launch.py
```

Start a quadruped scene with a terrain preset and namespace:

```zsh
ros2 launch newtonian sim.launch.py config:=unitree_go2 terrain:=smooth namespace:=unitree_go2
```

Start a custom scene from an absolute path:

```zsh
ros2 launch newtonian sim.launch.py config:=/path/to/your/scene.yaml
```

### Visualizer

Start the standalone kinematics and `MarkerArray` OpenGL viewer:

```zsh
ros2 launch newtonian viz.launch.py config:=unitree_go2 namespace:=unitree_go2
```

### Benchmarks

Run a controller benchmark suite (any ROS 2 controller node following the contract in [docs/benchmarks.md](docs/benchmarks.md#limits-and-controllers)):

```zsh
# Smoke suite using the built-in example controller
ros2 launch newtonian_benchmarks bench.launch.py config:=benchmarks only:=smoke video:=true

# Run with a custom config file or package:// URI
ros2 launch newtonian_benchmarks bench.launch.py config:=/path/to/my_benchmarks.yaml only:=smoke

# Offline re-plotting (no ROS required; defaults to results/latest)
ros2 launch newtonian_benchmarks plot.launch.py dirs:=results
```

## Docs

| Page | Contents |
|---|---|
| [Configuration](docs/configuration.md) | Scene YAML keys (`sim`, `solver`, `environments`, `robots`, `sensors`, `inputs`), defaults, and units |
| [Runtime](docs/runtime.md) | Launch files (`sim`, `viz`), topics, services (`pause`, `reset`, `rebuild`, `configure`), and GL viewer controls |
| [Benchmarks](docs/benchmarks.md) | Benchmark config (`robot`, `controllers`, `axes`, `suites`), CLI/launch options, thresholds, and output layout |
| [Development](docs/development.md) | Package layout, build/step lifecycle, adding plugins, and type checking |
| [Troubleshooting](docs/troubleshooting.md) | Common parameter, build, and runtime errors and fixes |
