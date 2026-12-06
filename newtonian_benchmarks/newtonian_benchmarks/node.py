
from __future__ import annotations

from typing import Any

import argparse
import json
import math
import os
import signal
import threading
import time
from pathlib import Path

import rclpy
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import QoSProfile, qos_profile_sensor_data

from nav_msgs.msg import Odometry
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import JointState
from std_srvs.srv import Trigger

from newtonian_msgs.msg import CommandBase, CommandJoints
from newtonian_srvs.srv import Configure

from newtonian_benchmarks.modules.metrics import tilt_angle
from newtonian_benchmarks.modules.profiles import Command
from newtonian_benchmarks.modules.runner.processes import stop_all
from newtonian_benchmarks.modules.runner.runner import BenchmarkRunner
from newtonian_benchmarks.modules.scene import TerrainSurface


class BenchmarkNode(Node):
    """
    ROS 2 node of the benchmark.
    """

    def __init__(self, topics: dict[str, str], command_topic: str, namespace: str = "", fall_tilt: float = 1.0, fall_height: float = 0.10) -> None:
        """
        Creates the subscriptions, the publisher, and the service client inside 'namespace'.
        """
        ns = namespace.strip("/")
        super().__init__(
            "benchmark",
            namespace=f"/{ns}" if ns else "",
            parameter_overrides=[Parameter("use_sim_time", Parameter.Type.BOOL, True)],
        )

        # sim clock
        self.clock = 0.0
        self.clock_wall = 0.0
        self.clock_jumped_back = 0

        # recording
        self.odom: list[tuple] = []
        self.js: list[tuple] = []
        self.js_names: list[str] = []
        self.cmd_rx: list[tuple[float, float]] = []
        self.cmd_u: list[tuple[float, list[float], list[float]]] = []
        self.cmd_names: list[str] = []
        self.cmd_tx: list[tuple[float, float, float, float, float]] = []
        self.recording = False

        # command driver
        self.command: Command | None = None
        self.duration = 0.0
        self.rate = 50.0
        self._next_tx = 0.0
        self.done = False
        self._yaw = 0.0
        self._yaw_target: float | None = None

        # fall detection & terrain surface
        self.fall_time: float | None = None
        self.fall_tilt = fall_tilt
        self.fall_height = fall_height
        self._surface = TerrainSurface.flat()

        # subscriptions
        self.create_subscription(Clock, "/clock", self._on_clock, QoSProfile(depth=1))
        self.create_subscription(Odometry, topics["ground_truth"], self._on_odometry, qos_profile_sensor_data)
        self.create_subscription(JointState, topics["joint_state"], self._on_joint_state, qos_profile_sensor_data)
        self.create_subscription(CommandJoints, topics["joint_command"], self._on_command, QoSProfile(depth=50))

        # publisher and service clients (relative 'newtonian/configure' follows the node namespace)
        self.command_topic = command_topic
        self.pub = self.create_publisher(CommandBase, command_topic, QoSProfile(depth=5))
        self.configure_cli = self.create_client(Configure, "newtonian/configure")
        self._trigger_clients: dict[str, Any] = {}

        # spin in a thread, so that the runner can wait on the records
        self.executor_ = SingleThreadedExecutor()
        self.executor_.add_node(self)
        self.thread = threading.Thread(target=self.executor_.spin, daemon=True)
        self.thread.start()

    def check_domain_clean(self, domain: int, wait: float = 0.5) -> None:
        """
        Refuses to start if another simulator is already publishing /clock or serving newtonian/configure
        on the same ROS_DOMAIN_ID (prevents silent dual-simulator trace corruption).
        """
        deadline = time.monotonic() + wait
        while time.monotonic() < deadline:
            clock_pubs = self.count_publishers("/clock")
            cfg_ready = self.configure_cli.service_is_ready()
            if clock_pubs > 0 or cfg_ready:
                reasons = []
                if clock_pubs > 0:
                    reasons.append(f"/clock already has {clock_pubs} publisher(s)")
                if cfg_ready:
                    reasons.append(f"{self.configure_cli.srv_name} is already active")
                raise RuntimeError(
                    f"ROS_DOMAIN_ID={domain} is already in use ({'; '.join(reasons)}). "
                    f"Stop lingering simulator/controller processes or pass a different --domain / domain:=<id>."
                )
            time.sleep(0.05)

    def set_terrain(self, surface: TerrainSurface) -> None:
        """
        Sets the active terrain surface used for terrain-relative fall height detection.
        """
        self._surface = surface

    def configure(self, request: dict[str, Any], timeout: float = 30.0) -> dict[str, Any]:
        """
        Calls the '/newtonian/configure' service and returns its response.
        """
        if not self.configure_cli.wait_for_service(timeout_sec=timeout):
            raise TimeoutError(f"service {self.configure_cli.srv_name} not available")

        future = self.configure_cli.call_async(Configure.Request(request=json.dumps(request)))
        t = time.monotonic()
        while not future.done():
            if time.monotonic() - t > timeout:
                raise TimeoutError("configure timed out")
            time.sleep(0.002)

        r = future.result()
        if r is None:
            raise RuntimeError("configure returned no response")
        if not r.success:
            raise RuntimeError(f"configure failed: {r.message}")

        return json.loads(r.response) if r.response else {}

    def call_trigger(self, service: str, timeout: float = 10.0) -> None:
        """
        Calls a std_srvs/Trigger service (e.g. an estimator's '~/reset' service).
        """
        cli = self._trigger_clients.get(service)
        if cli is None:
            cli = self.create_client(Trigger, service)
            self._trigger_clients[service] = cli
        if not cli.wait_for_service(timeout_sec=timeout):
            raise TimeoutError(f"trigger service {service!r} not available")

        future = cli.call_async(Trigger.Request())
        t = time.monotonic()
        while not future.done():
            if time.monotonic() - t > timeout:
                raise TimeoutError(f"trigger service {service!r} timed out")
            time.sleep(0.002)

        r = future.result()
        if r is None or not r.success:
            msg = r.message if r is not None else "no response"
            raise RuntimeError(f"trigger service {service!r} failed: {msg}")

    def set_command_topic(self, topic: str) -> None:
        """
        Publishes the base command on 'topic'.
        """
        if topic == self.command_topic:
            return

        self.destroy_publisher(self.pub)
        self.pub = self.create_publisher(CommandBase, topic, QoSProfile(depth=5))
        self.command_topic = topic

    def start(self, profile: dict[str, Any], duration: float, fall_tilt: float | None = None, fall_height: float | None = None) -> None:
        """
        Starts the command and the recording with per-trial fall thresholds.
        """
        self.odom, self.js, self.cmd_rx, self.cmd_tx, self.cmd_u = [], [], [], [], []
        self.js_names, self.cmd_names = [], []
        self.fall_time = None
        if fall_tilt is not None:
            self.fall_tilt = float(fall_tilt)
        if fall_height is not None:
            self.fall_height = float(fall_height)
        self.done = False
        self.clock_jumped_back = 0
        self._yaw_target = None

        self.duration = duration
        self._next_tx = 0.0
        self.command = Command(p=profile)
        self.recording = True

    def stop(self) -> None:
        """
        Stops the command and the recording.
        """
        self.recording = False
        self.command = None

    def close(self) -> None:
        """
        Stops the executor and destroys the node.
        """
        self.executor_.shutdown()
        self.destroy_node()

    def _on_clock(self, msg: Clock) -> None:
        """
        Stores the clock and publishes the base command when it is due.
        """
        t = msg.clock.sec + 1.0e-9 * msg.clock.nanosec

        if t < self.clock - 0.5:
            self.clock_jumped_back += 1
        self.clock = t
        self.clock_wall = time.monotonic()

        if self.command is None or self.done:
            return
        if t + 1.0e-9 < self._next_tx:
            return

        self._next_tx = max(self._next_tx + 1.0 / self.rate, t + 0.5 / self.rate)
        vx, vy, wz, h = self.command.at(t=t)

        m = CommandBase()
        m.header.stamp = msg.clock
        m.vx, m.vy, m.yaw_rate, m.height = vx, vy, wz, h
        if self.command.yaw_hold and t >= self.command.settle and abs(wz) < 1.0e-6:
            if self._yaw_target is None:
                self._yaw_target = self._yaw
            m.yaw_hold = True
            m.yaw = float(self._yaw_target)
        self.pub.publish(m)

        if self.recording:
            self.cmd_tx.append((t, vx, vy, wz, h))

        if t >= self.duration or (self.fall_time is not None and t >= self.fall_time + 0.5):
            self.done = True

    def _on_odometry(self, msg: Odometry) -> None:
        """
        Records ground-truth odometry, tracks yaw, and detects terrain-relative falls.
        """
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        self._yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))

        if not self.recording:
            return

        t = msg.header.stamp.sec + 1.0e-9 * msg.header.stamp.nanosec
        v, w = msg.twist.twist.linear, msg.twist.twist.angular
        self.odom.append((t, p.x, p.y, p.z, q.x, q.y, q.z, q.w, v.x, v.y, v.z, w.x, w.y, w.z))

        if self.fall_time is None:
            tilt = float(tilt_angle(qx=q.x, qy=q.y))
            height_rel = p.z - self._surface.height_at(p.x, p.y)
            if tilt > self.fall_tilt or height_rel < self.fall_height:
                self.fall_time = t

    def _on_joint_state(self, msg: JointState) -> None:
        """
        Records the joint velocities and efforts.
        """
        if not self.recording:
            return

        if not self.js_names and msg.name:
            self.js_names = list(msg.name)
        t = msg.header.stamp.sec + 1.0e-9 * msg.header.stamp.nanosec
        self.js.append((t, list(msg.position), list(msg.velocity), list(msg.effort)))

    def _on_command(self, msg: CommandJoints) -> None:
        """
        Records the arrival of a joint command.
        """
        if not self.recording:
            return

        if not self.cmd_names and msg.name:
            self.cmd_names = list(msg.name)
        stamp = msg.header.stamp.sec + 1.0e-9 * msg.header.stamp.nanosec
        self.cmd_rx.append((self.clock, stamp))
        self.cmd_u.append((stamp, list(msg.position), list(msg.effort)))


def parse_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    """
    Returns the command line arguments.
    """
    ap = argparse.ArgumentParser(description="newtonian robustness benchmark")
    ap.add_argument("--config", "--suite", dest="config", default="benchmarks", help="config file: name in config/ of this package, package:// URI, or path")
    ap.add_argument("--only", help="comma-separated names of the suites of the file to run")
    ap.add_argument("--only-controller", help="comma-separated names of the controllers of the file to run")
    ap.add_argument("--seeds", help="comma-separated integer seeds overriding the config seeds")
    ap.add_argument("--terrain", help="comma-separated terrain preset names (e.g. flat,smooth,stairs) overriding the terrain axis")
    ap.add_argument("--resume", action="store_true", help="resume an interrupted run in --out (accepts a run dir, 'results/latest', or root 'results')")
    ap.add_argument("--out", default="results", help="results root folder (default: results; each run writes to <out>/YYYY-MM-DD_HH-MM-SS/ and updates <out>/latest)")
    ap.add_argument("--reanalyze", action="store_true", help="recompute metrics, trials.csv, and summary.csv from trial CSVs in --out (or <out>/latest), run nothing")
    ap.add_argument("--domain", type=int, default=60, help="ROS_DOMAIN_ID of the run")
    ap.add_argument("--limit", type=int, default=None, help="run only the first N trials")
    ap.add_argument("--rtf", type=str, default=None, help="real-time factor of the run ('auto' or positive number, default of config file)")
    ap.add_argument("--video", action=argparse.BooleanOptionalAction, default=None, help="enable or disable compare.mp4 rendering (default: auto = failures + 1 rep per scenario)")
    ap.add_argument("--video-mode", choices=("auto", "all", "none"), default=None, help="video selection policy: auto (failures + 1 rep), all, or none")
    ap.add_argument("--plot", action=argparse.BooleanOptionalAction, default=None, help="enable or disable generating plots after the run (default: enabled)")

    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """
    Runs the benchmark.
    """
    args = parse_arguments(argv)
    out = Path(args.out)

    if args.reanalyze:
        BenchmarkRunner.reanalyze(out=out)
        return

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()] if args.seeds else None
    terrains = [t.strip() for t in args.terrain.split(",") if t.strip()] if args.terrain else None

    vmode = args.video_mode
    if vmode is None and args.video is not None:
        vmode = "auto" if args.video else "none"

    rtf_override: float | str | None = None
    if args.rtf is not None:
        rtf_override = "auto" if args.rtf.strip().lower() == "auto" else float(args.rtf)

    runner = BenchmarkRunner.from_yaml(
        path=args.config,
        out=out,
        domain=args.domain,
        rtf=rtf_override,
        only_controllers=args.only_controller.split(",") if args.only_controller else None,
        seeds=seeds,
        terrains=terrains,
        resume=args.resume,
        video_mode=vmode,
        plot=args.plot,
    )

    os.environ["ROS_DOMAIN_ID"] = str(runner.domain)
    rclpy.init()

    def _on_sigterm(signum: int, frame: Any) -> None:
        raise KeyboardInterrupt(f"received signal {signum}")

    prev_sigterm = signal.signal(signal.SIGTERM, _on_sigterm)

    node = None
    try:
        thresholds = runner.suite["thresholds"]
        node = BenchmarkNode(
            topics=runner.profile["topics"],
            command_topic=runner.controllers[0]["command"]["topic"],
            namespace=str(runner.profile.get("namespace", "")),
            fall_tilt=float(thresholds.get("fall_tilt", 1.0)),
            fall_height=float(thresholds.get("fall_height", 0.10)),
        )
        node.check_domain_clean(domain=runner.domain)
        runner.run(node=node, only=args.only.split(",") if args.only else None, limit=args.limit)
    finally:
        signal.signal(signal.SIGTERM, prev_sigterm)
        stop_all()
        if node is not None:
            node.close()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
