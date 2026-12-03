
from __future__ import annotations

import signal
import time

import newton
import newton.viewer
import numpy as np
import warp as wp

import rclpy
import rclpy.executors
from rclpy.clock import Clock as RosClock
from rclpy.clock_type import ClockType
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, qos_profile_sensor_data

from nav_msgs.msg import Odometry
from sensor_msgs.msg import JointState
from visualization_msgs.msg import Marker, MarkerArray

from newtonian.modules.arrays import require, to_numpy
from newtonian.modules.params import ParameterError, Parameters
from newtonian.modules.paths import resolve
from newtonian.modules.physics.viewer import _SKY_LOWER, _SKY_UPPER
from newtonian.modules.plugins.robots import ROBOTS
from newtonian.modules.plugins.robots.base import JOINT_TYPES, apply_colors, apply_initial_joint_q, shorthand
from newtonian.modules.transforms import convert_pose_to_transform


_LINES = (Marker.LINE_LIST, Marker.LINE_STRIP)
_POINTS = (Marker.POINTS, Marker.SPHERE_LIST, Marker.CUBE_LIST)


class NewtonianVisualizerNode(Node):
    """
    Kinematics-only Newton GL visualizer that subscribes to robot state and marker topics in an open world.
    """

    def __init__(self) -> None:
        """
        Loads the robot model from the robot config, opens the GL viewer, and subscribes to state and marker topics.
        """
        super().__init__("newtonian_viz")

        self.declare_parameter("config", "")
        self.declare_parameter("device", "")
        self.declare_parameter("rate", 40.0)
        self.declare_parameter("line_width", 2.0)
        self.declare_parameter("timeout", 2.0)
        self.declare_parameter("odom", "")
        self.declare_parameter("joint_states", "")
        self.declare_parameter("marker_topics", ["/unitree_go2/terrain/markers"])

        config_path = str(self.get_parameter("config").value)
        if not config_path:
            raise ParameterError("config parameter must be set to a robot YAML path")
        p = Parameters.from_yaml(path=config_path, node_name="newtonian")

        device_name = str(self.get_parameter("device").value) or p.get(key="sim.device", default=None)
        self.device = wp.get_device(device_name)
        self.rate = float(self.get_parameter("rate").value)
        self.line_width = float(self.get_parameter("line_width").value)
        self.timeout = float(self.get_parameter("timeout").value)

        odom_topic = str(self.get_parameter("odom").value) or p.get(key="sensors.odom.topic", default="/unitree_go2/odometry")
        joints_topic = str(self.get_parameter("joint_states").value) or p.get(key="sensors.joint_states.topic", default="/unitree_go2/joint_states")
        marker_topics = [str(name) for name in self.get_parameter("marker_topics").value if str(name)]

        with wp.ScopedDevice(device=self.device):
            self._build_scene(p=p)
            self._open_viewer()

        self._state_dirty = True
        self._marker_msgs: dict[str, MarkerArray | None] = {name: None for name in marker_topics}
        self._marker_times: dict[str, float | None] = {name: None for name in marker_topics}
        self._marker_lines: dict[str, set[str]] = {name: set() for name in marker_topics}
        self._marker_points: dict[str, set[str]] = {name: set() for name in marker_topics}
        self._start_wall = time.monotonic()

        marker_qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.BEST_EFFORT)
        if odom_topic:
            self.create_subscription(msg_type=Odometry, topic=odom_topic, callback=self._on_odom, qos_profile=qos_profile_sensor_data)
        if joints_topic:
            self.create_subscription(msg_type=JointState, topic=joints_topic, callback=self._on_joint_state, qos_profile=qos_profile_sensor_data)
        for topic in marker_topics:
            self.create_subscription(msg_type=MarkerArray, topic=topic, callback=lambda msg, name=topic: self._marker_msgs.__setitem__(name, msg), qos_profile=marker_qos)

        self._timer = self.create_timer(timer_period_sec=1.0 / self.rate, callback=self._on_render, clock=RosClock(clock_type=ClockType.SYSTEM_TIME))
        self.get_logger().info(f"visualizer ready : odom='{odom_topic}', joints='{joints_topic}', marker_topics={marker_topics}")

    def _build_scene(self, p: Parameters) -> None:
        """
        Builds a robot-only Newton model with no solver or ground geometry.
        """
        entries = p.entries("robots")
        if len(entries) != 1:
            raise ParameterError(f"visualizer expects 1 robot in config, got {len(entries)}")
        name, q = entries[0]

        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        robot = ROBOTS.get(q.get(key="type"))(name, q)
        robot.load(
            builder=builder,
            path=resolve(q.get(key="file")),
            xform=convert_pose_to_transform(pose=q.get(key="pose", default=None), where=f"{q.prefix}pose"),
            floating=q.get_bool(key="floating", default=True),
            args=q.subtree("loader_args").as_kwargs(),
        )
        apply_colors(builder=builder, colors=q.subtree("colors"))
        apply_initial_joint_q(builder=builder, values=q.subtree("initial_joint_q").as_kwargs(), where=f"{q.prefix}initial_joint_q")

        self.model = builder.finalize(device=self.device)
        self.state = self.model.state()
        self._joint_q = to_numpy(arr=require(arr=self.model.joint_q)).astype(np.float32).copy()
        self._joint_q_dev = require(arr=self.model.joint_q)
        self._joint_qd_dev = require(arr=self.model.joint_qd)

        joint_type = to_numpy(arr=self.model.joint_type)
        joint_q_start = to_numpy(arr=self.model.joint_q_start)
        self._free_q_start: int | None = None
        self._joint_index: dict[str, int] = {}
        for j, label in enumerate(self.model.joint_label):
            if int(joint_type[j]) == int(newton.JointType.FREE):
                self._free_q_start = int(joint_q_start[j])
            elif int(joint_type[j]) in JOINT_TYPES:
                self._joint_index[shorthand(label=label)] = int(joint_q_start[j])

        newton.eval_fk(model=self.model, joint_q=self._joint_q_dev, joint_qd=self._joint_qd_dev, state=self.state)

    def _open_viewer(self) -> None:
        """
        Opens the Newton GL viewer with soft overcast sky and no physics control panel.
        """
        self.gl = newton.viewer.ViewerGL()
        self.gl.renderer.sky_upper = _SKY_UPPER
        self.gl.renderer.sky_lower = _SKY_LOWER
        self.gl.wind = None
        if self.gl.gui is not None:
            self.gl.gui._render_left_panel = lambda: None    # type: ignore[method-assign]
        self.gl.set_model(model=self.model)

    def _on_odom(self, msg: Odometry) -> None:
        """
        Updates the floating-base pose from 'msg'.
        """
        if self._free_q_start is None:
            return
        pos = msg.pose.pose.position
        ori = msg.pose.pose.orientation
        pose = np.array([pos.x, pos.y, pos.z, ori.x, ori.y, ori.z, ori.w], dtype=np.float64)
        if not np.isfinite(pose).all():
            return
        norm = float(np.linalg.norm(pose[3:]))
        if norm <= 0.0:
            return
        pose[3:] /= norm
        self._joint_q[self._free_q_start : self._free_q_start + 7] = pose.astype(np.float32)
        self._state_dirty = True

    def _on_joint_state(self, msg: JointState) -> None:
        """
        Updates the articulated joint positions from 'msg'.
        """
        updated = False
        for name, position in zip(msg.name, msg.position):
            idx = self._joint_index.get(name)
            if idx is not None and np.isfinite(position):
                self._joint_q[idx] = float(position)
                updated = True
        if updated:
            self._state_dirty = True

    def _draw_lines(self, name: str, starts: np.ndarray | None, ends: np.ndarray | None, colors: np.ndarray | None) -> None:
        """
        Draws or hides a line batch in the viewer.
        """
        if starts is None or ends is None or colors is None or len(starts) == 0:
            self.gl.log_lines(name=name, starts=None, ends=None, colors=None)
            return
        self.gl.renderer.line_width = self.line_width
        self.gl.log_lines(
            name=name,
            starts=wp.array(starts, dtype=wp.vec3, device=self.device),
            ends=wp.array(ends, dtype=wp.vec3, device=self.device),
            colors=wp.array(colors, dtype=wp.vec3, device=self.device),
        )

    def _draw_points(self, name: str, points: np.ndarray | None, colors: np.ndarray | None, radius: float) -> None:
        """
        Draws or hides a sphere/point batch in the viewer.
        """
        if points is None or colors is None or len(points) == 0:
            self.gl.log_points(name=name, points=None)
            return
        self.gl.log_points(
            name=name,
            points=wp.array(points, dtype=wp.vec3, device=self.device),
            radii=radius,
            colors=wp.array(colors, dtype=wp.vec3, device=self.device),
        )

    def _hide_topic(self, topic: str) -> None:
        """
        Hides all marker batches drawn for 'topic'.
        """
        for name in self._marker_lines[topic]:
            self._draw_lines(name=name, starts=None, ends=None, colors=None)
        for name in self._marker_points[topic]:
            self._draw_points(name=name, points=None, colors=None, radius=0.0)

    def _update_markers(self, now: float) -> None:
        """
        Draws each topic's newest marker array, or hides stale batches after 'timeout'.
        """
        for topic in self._marker_msgs:
            msg, self._marker_msgs[topic] = self._marker_msgs[topic], None
            if msg is not None:
                lines = self._marker_lines[topic]
                pts_set = self._marker_points[topic]
                for marker in msg.markers:
                    name = f"{topic}/{marker.ns}/{marker.id}"
                    if marker.action == Marker.DELETEALL:
                        self._hide_topic(topic=topic)
                        continue
                    if marker.action == Marker.DELETE or (marker.type in _LINES + _POINTS and not marker.points):
                        if name in lines:
                            self._draw_lines(name=name, starts=None, ends=None, colors=None)
                        if name in pts_set:
                            self._draw_points(name=name, points=None, colors=None, radius=0.0)
                        continue
                    if marker.type not in _LINES + _POINTS:
                        continue
                    points = np.array([(q.x, q.y, q.z) for q in marker.points], dtype=np.float32)
                    if marker.colors:
                        colors = np.array([(c.r, c.g, c.b) for c in marker.colors], dtype=np.float32)
                    else:
                        colors = np.tile(np.array([marker.color.r, marker.color.g, marker.color.b], dtype=np.float32), (len(points), 1))
                    if marker.type in _POINTS:
                        pts_set.add(name)
                        self._draw_points(name=name, points=points, colors=colors, radius=0.5 * float(marker.scale.x))
                        continue
                    if marker.type == Marker.LINE_LIST:
                        count = len(points) // 2
                        starts, ends, colors = points[0 : 2 * count : 2], points[1 : 2 * count : 2], colors[0 : 2 * count : 2]
                    else:
                        starts, ends, colors = points[:-1], points[1:], colors[:-1]
                    lines.add(name)
                    self._draw_lines(name=name, starts=starts, ends=ends, colors=colors)
                self._marker_times[topic] = now
            elif self.timeout > 0.0 and self._marker_times[topic] is not None and now - self._marker_times[topic] > self.timeout:
                self._hide_topic(topic=topic)
                self._marker_times[topic] = None

    def _on_render(self) -> None:
        """
        Runs forward kinematics when state changed and renders one GL viewer frame.
        """
        if not self.gl.is_running():
            self.get_logger().info("viewer closed, shutting down ...")
            self._timer.cancel()
            rclpy.shutdown()
            return

        now = time.monotonic()
        with wp.ScopedDevice(device=self.device):
            if self._state_dirty:
                self._joint_q_dev.assign(self._joint_q)
                newton.eval_fk(model=self.model, joint_q=self._joint_q_dev, joint_qd=self._joint_qd_dev, state=self.state)
                self._state_dirty = False
            self._update_markers(now=now)
            self.gl.begin_frame(time=now - self._start_wall)
            self.gl.log_state(state=self.state)
            self.gl.end_frame()

    def close(self) -> None:
        """
        Closes the viewer window.
        """
        if hasattr(self, "gl") and self.gl is not None:
            self.gl.close()


def main(args: list[str] | None = None) -> None:
    """
    Runs the kinematics-only visualizer node until the window closes or SIGINT/SIGTERM arrives.
    """
    rclpy.init(args=args)
    node = NewtonianVisualizerNode()
    executor = rclpy.executors.SingleThreadedExecutor()
    executor.add_node(node)

    def _stop(_sig, _frame) -> None:
        if rclpy.ok():
            rclpy.shutdown()

    signal.signal(signal.SIGINT, _stop)
    signal.signal(signal.SIGTERM, _stop)

    try:
        executor.spin()
    finally:
        executor.shutdown()
        node.close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
