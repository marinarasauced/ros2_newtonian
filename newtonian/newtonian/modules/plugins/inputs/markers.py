
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from visualization_msgs.msg import Marker, MarkerArray

from newtonian.modules.params import Parameters
from newtonian.modules.plugins.inputs.base import INPUTS, Input

if TYPE_CHECKING:
    from newtonian.modules.physics.simulator import NewtonianSimulator
    from newtonian.modules.physics.viewer import Viewer


_LINES = (Marker.LINE_LIST, Marker.LINE_STRIP)
_POINTS = (Marker.POINTS, Marker.SPHERE_LIST, Marker.CUBE_LIST)


@INPUTS.register("markers")
class InputMarkers(Input):
    """
    Draws the line and point markers of a 'MarkerArray' topic in the viewer without commanding the robot.
    """
    msg_type = MarkerArray
    default_timeout = 0.5

    def __init__(self, name: str, p: Parameters) -> None:
        """
        Reads the common input keys.
        """
        super().__init__(name=name, p=p)

        self.line_width = p.get_float(key="line_width", default=2.0, above=0.0)
        self._lines: set[str] = set()
        self._points: set[str] = set()
        self._time_drawn: float | None = None
        self._hide = False

    def _hide_all(self, sim: NewtonianSimulator, viewer: Viewer) -> None:
        """
        Hides all the batches that this input drew.
        """
        for name in self._lines:
            viewer.draw_lines(name=name, starts=None, ends=None, colors=None, device=sim.device)
        for name in self._points:
            viewer.draw_points(name=name, points=None, colors=None, radius=0.0, device=sim.device)

    def _hide_one(self, sim: NewtonianSimulator, viewer: Viewer, name: str) -> None:
        """
        Hides the batch 'name' if this input drew it.
        """
        if name in self._lines:
            viewer.draw_lines(name=name, starts=None, ends=None, colors=None, device=sim.device)
        if name in self._points:
            viewer.draw_points(name=name, points=None, colors=None, radius=0.0, device=sim.device)

    def _draw(self, sim: NewtonianSimulator, viewer: Viewer, msg: MarkerArray) -> None:
        """
        Draws the 'LINE_LIST' and 'LINE_STRIP' markers as lines, and the 'POINTS', 'SPHERE_LIST', and 'CUBE_LIST' markers as spheres, one batch per namespace and id.
        A 'DELETEALL' marker hides all batches, and a 'DELETE' marker or a marker without points hides its batch.
        """
        for marker in msg.markers:
            name = f"{self.name}/{marker.ns}/{marker.id}"
            if marker.action == Marker.DELETEALL:
                self._hide_all(sim=sim, viewer=viewer)
                continue
            if marker.action == Marker.DELETE or (marker.type in _LINES + _POINTS and not marker.points):
                self._hide_one(sim=sim, viewer=viewer, name=name)
                continue
            if marker.type not in _LINES + _POINTS:
                continue
            points = np.array([(q.x, q.y, q.z) for q in marker.points], dtype=np.float32)
            if marker.colors:
                colors = np.array([(c.r, c.g, c.b) for c in marker.colors], dtype=np.float32)
            else:
                colors = np.tile(np.array([marker.color.r, marker.color.g, marker.color.b], dtype=np.float32), (len(points), 1))
            if marker.type in _POINTS:
                self._points.add(name)
                viewer.draw_points(name=name, points=points, colors=colors, radius=0.5 * float(marker.scale.x), device=sim.device)
                continue
            if marker.type == Marker.LINE_LIST:
                count = len(points) // 2
                starts, ends, colors = points[0:2 * count:2], points[1:2 * count:2], colors[0:2 * count:2]
            else:
                starts, ends, colors = points[:-1], points[1:], colors[:-1]
            self._lines.add(name)
            viewer.draw_lines(name=name, starts=starts, ends=ends, colors=colors, device=sim.device, width=self.line_width)

    def control(self, sim: NewtonianSimulator) -> None:
        """
        Draws a new message, and hides the markers when the last message is older than 'timeout' or after a reset.
        """
        viewer = sim.viewer
        if viewer is None:
            return
        if self._hide:
            self._hide_all(sim=sim, viewer=viewer)
            self._hide = False
        msg, self._msg = self._msg, None
        if msg is not None:
            self._draw(sim=sim, viewer=viewer, msg=msg)
            self._time_drawn = sim.sim_time
        elif self.timeout > 0.0 and self._time_drawn is not None and sim.sim_time - self._time_drawn > self.timeout:
            self._hide_all(sim=sim, viewer=viewer)
            self._time_drawn = None

    def reset(self) -> None:
        """
        Forgets the drawing time, and hides the markers at the next step.
        """
        super().reset()

        self._time_drawn = None
        self._hide = True
