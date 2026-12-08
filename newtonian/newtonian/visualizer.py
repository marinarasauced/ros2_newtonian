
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
from newtonian.modules.physics.viewer import _PANEL_ALPHA, _PANEL_MARGIN, _SKY_LOWER, _SKY_UPPER
from newtonian.modules.plugins.robots import ROBOTS
from newtonian.modules.plugins.robots.base import JOINT_TYPES, apply_colors, apply_initial_joint_q, shorthand
from newtonian.modules.transforms import convert_pose_to_transform


_LINES = (Marker.LINE_LIST, Marker.LINE_STRIP)
_POINTS = (Marker.POINTS, Marker.SPHERE_LIST, Marker.CUBE_LIST)
_COLORBAR_STEPS = 32
_COLORBAR_STOPS = (
    (0.08, 0.20, 0.82),  # blue
    (0.00, 0.70, 0.92),  # cyan
    (0.18, 0.82, 0.32),  # green
    (0.98, 0.80, 0.08),  # yellow
    (0.86, 0.12, 0.08),  # red
)


def _height_color(fraction: float) -> tuple[float, float, float]:
    """
    Returns RGB in [0, 1] on the blue-to-red elevation scale matching estimators_terrain.
    """
    x = max(0.0, min(1.0, fraction)) * (len(_COLORBAR_STOPS) - 1)
    i = min(int(x), len(_COLORBAR_STOPS) - 2)
    u = x - i
    c0, c1 = _COLORBAR_STOPS[i], _COLORBAR_STOPS[i + 1]
    return (c0[0] + u * (c1[0] - c0[0]), c0[1] + u * (c1[1] - c0[1]), c0[2] + u * (c1[2] - c0[2]))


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
        self.declare_parameter("timeout", 10.0)
        self.declare_parameter("odom", "")
        self.declare_parameter("joint_states", "")
        self.declare_parameter("marker_topics", ["terrain/markers"])
        self.declare_parameter("colorbar", True)
        self.declare_parameter("colorbar_topic", "terrain/markers")
        self.declare_parameter("colorbar_min", -0.2)
        self.declare_parameter("colorbar_max", 0.3)
        self.declare_parameter("colorbar_label", "Rel. height (m)")

        config_path = str(self.get_parameter("config").value)
        if not config_path:
            raise ParameterError("config parameter must be set to a robot YAML path")
        p = Parameters.from_yaml(path=config_path, node_name="newtonian")

        device_name = str(self.get_parameter("device").value) or p.get(key="sim.device", default=None)
        self.device = wp.get_device(device_name)
        self.rate = float(self.get_parameter("rate").value)
        self.line_width = float(self.get_parameter("line_width").value)
        self.timeout = float(self.get_parameter("timeout").value)
        self.colorbar = bool(self.get_parameter("colorbar").value)
        self.colorbar_topic = str(self.get_parameter("colorbar_topic").value).strip()
        self.colorbar_min = float(self.get_parameter("colorbar_min").value)
        self.colorbar_max = float(self.get_parameter("colorbar_max").value)
        self.colorbar_label = str(self.get_parameter("colorbar_label").value)

        odom_topic = str(self.get_parameter("odom").value) or p.get(key="sensors.odom.topic", default="odometry")
        joints_topic = str(self.get_parameter("joint_states").value) or p.get(key="sensors.joint_states.topic", default="joint_states")
        marker_topics = [str(name) for name in self.get_parameter("marker_topics").value if str(name)]
        if self.colorbar and self.colorbar_topic and self.colorbar_topic not in marker_topics:
            self.get_logger().warning(f"colorbar_topic '{self.colorbar_topic}' is not in marker_topics {marker_topics}")

        with wp.ScopedDevice(device=self.device):
            self._build_scene(p=p)
            self._open_viewer()

        self._state_dirty = True
        self._marker_msgs: dict[str, MarkerArray | None] = {name: None for name in marker_topics}
        self._marker_times: dict[str, float | None] = {name: None for name in marker_topics}
        self._marker_lines: dict[str, set[str]] = {name: set() for name in marker_topics}
        self._marker_points: dict[str, set[str]] = {name: set() for name in marker_topics}
        self._colorbar_active = False
        self._colorbar_meta: tuple[float, float, str] | None = None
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
            if self.colorbar and self.colorbar_topic:
                self.gl.register_ui_callback(callback=self._ui_colorbar, position="free")
        self.gl.set_model(model=self.model)

    def _colorbar_spec(self) -> tuple[float, float, str] | None:
        """
        Returns (min, max, label) while 'colorbar_topic' is active, preferring marker metadata over configured defaults.
        """
        if not self._colorbar_active:
            return None
        if self._colorbar_meta is not None:
            return self._colorbar_meta
        if self.colorbar_max > self.colorbar_min:
            return (self.colorbar_min, self.colorbar_max, self.colorbar_label)
        return None

    def _parse_colorbar(self, text: str) -> tuple[float, float, str] | None:
        """
        Parses optional 'colorbar:<min>:<max>:<label>' metadata carried in Marker.text.
        """
        if not text.startswith("colorbar:"):
            return None
        parts = text.split(":", 3)
        if len(parts) < 3:
            return None
        try:
            lo, hi = float(parts[1]), float(parts[2])
        except ValueError:
            return None
        if not (np.isfinite(lo) and np.isfinite(hi) and hi > lo):
            return None
        label = parts[3].strip() if len(parts) == 4 and parts[3].strip() else self.colorbar_label
        return (lo, hi, label)

    def _ui_colorbar(self, imgui) -> None:
        """
        Draws a relative elevation colorbar overlay in the bottom-right corner matching Newton's stats panel style.
        """
        gui = self.gl.gui
        spec = self._colorbar_spec()
        if gui is None or spec is None:
            return

        scale = gui.ui.dpi_scale
        lo, hi, label = spec
        bar_w = 14.0 * scale
        bar_h = 136.0 * scale
        swatch_h = 10.0 * scale
        gap = 8.0 * scale
        pad_x = 6.0 * scale
        text_h = imgui.get_text_line_height()

        ticks: list[tuple[float, str]] = [(1.0, f"{hi:+.2f}"), (0.0, f"{lo:+.2f}")]
        if lo < 0.0 < hi:
            ticks.insert(1, (-lo / (hi - lo), " 0.00"))
        label_w = max(imgui.calc_text_size(text).x for _, text in ticks)
        label_w = max(label_w, imgui.calc_text_size("filled").x)
        content_w = max(bar_w + pad_x + label_w, imgui.calc_text_size(label).x)
        content_h = bar_h + gap + swatch_h

        io = imgui.get_io()
        imgui.set_next_window_pos(imgui.ImVec2(io.display_size.x - _PANEL_MARGIN * scale, io.display_size.y - _PANEL_MARGIN * scale), pivot=imgui.ImVec2(1.0, 1.0))
        imgui.set_next_window_bg_alpha(_PANEL_ALPHA)
        flags = (imgui.WindowFlags_.no_decoration.value | imgui.WindowFlags_.always_auto_resize.value | imgui.WindowFlags_.no_resize.value | imgui.WindowFlags_.no_saved_settings.value | imgui.WindowFlags_.no_focus_on_appearing.value | imgui.WindowFlags_.no_nav.value | imgui.WindowFlags_.no_move.value)

        expanded, _ = imgui.begin("Elevation Colorbar", flags=flags)
        if expanded:
            imgui.text(label)
            imgui.separator()
            origin = imgui.get_cursor_screen_pos()
            imgui.dummy(imgui.ImVec2(content_w, content_h))

            dl = imgui.get_window_draw_list()
            x0, y0 = origin.x, origin.y
            x1, y1 = x0 + bar_w, y0 + bar_h
            border = imgui.get_color_u32(imgui.ImVec4(0.85, 0.85, 0.85, 0.8))
            text_col = imgui.get_color_u32(imgui.ImVec4(0.95, 0.95, 0.95, 1.0))

            for k in range(_COLORBAR_STEPS):
                f_top = 1.0 - k / _COLORBAR_STEPS
                f_bot = 1.0 - (k + 1) / _COLORBAR_STEPS
                sy0 = y0 + (k / _COLORBAR_STEPS) * bar_h
                sy1 = y0 + ((k + 1) / _COLORBAR_STEPS) * bar_h
                ct = imgui.get_color_u32(imgui.ImVec4(*_height_color(f_top), 1.0))
                cb = imgui.get_color_u32(imgui.ImVec4(*_height_color(f_bot), 1.0))
                dl.add_rect_filled_multi_color(imgui.ImVec2(x0, sy0), imgui.ImVec2(x1, sy1), ct, ct, cb, cb)
            dl.add_rect(imgui.ImVec2(x0, y0), imgui.ImVec2(x1, y1), border)

            for frac, text in ticks:
                ty = y0 + (1.0 - frac) * bar_h
                dl.add_line(imgui.ImVec2(x1, ty), imgui.ImVec2(x1 + 3.0 * scale, ty), border)
                text_y = max(y0 - 0.15 * text_h, min(y1 - 0.85 * text_h, ty - 0.5 * text_h))
                dl.add_text(imgui.ImVec2(x1 + pad_x, text_y), text_col, text)

            gy0 = y1 + gap
            gy1 = gy0 + swatch_h
            gray = imgui.get_color_u32(imgui.ImVec4(0.5, 0.5, 0.5, 1.0))
            dl.add_rect_filled(imgui.ImVec2(x0, gy0), imgui.ImVec2(x1, gy1), gray)
            dl.add_rect(imgui.ImVec2(x0, gy0), imgui.ImVec2(x1, gy1), border)
            dl.add_text(imgui.ImVec2(x1 + pad_x, gy0 + 0.5 * (swatch_h - text_h)), text_col, "filled")

        imgui.end()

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
        if topic == self.colorbar_topic:
            self._colorbar_active = False
            self._colorbar_meta = None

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
                    if topic == self.colorbar_topic:
                        self._colorbar_active = True
                        spec = self._parse_colorbar(text=marker.text)
                        if spec is not None:
                            self._colorbar_meta = spec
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
