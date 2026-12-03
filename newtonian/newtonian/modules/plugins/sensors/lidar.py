
from __future__ import annotations

from typing import TYPE_CHECKING, cast

import numpy as np
import warp as wp

from builtin_interfaces.msg import Time
from sensor_msgs.msg import LaserScan, PointCloud2, PointField

from newtonian.modules.params import Parameters
from newtonian.modules.plugins.sensors.base import SENSORS, Cache, SensorRaytrace, noise

if TYPE_CHECKING:
    from newtonian.modules.physics.simulator import NewtonianSimulator


class _Base(SensorRaytrace):
    """
    2D lidar that scans in the xy plane of its site.
    """
    msg_type = LaserScan

    def __init__(self, name: str, p: Parameters) -> None:
        """
        Reads the scan keys.
        """
        super().__init__(name=name, p=p)

        self.samples = p.get_int(key="samples", default=1080, at_least=1)
        self.angle_min = p.get_float(key="angle_min", default=-2.356194)
        self.angle_max = p.get_float(key="angle_max", default=2.356194)
        self.range_min = p.get_float(key="range_min", default=0.06, at_least=0.0)
        self.range_max = p.get_float(key="range_max", default=30.0, above=0.0)
        self.noise_std = p.get_float(key="noise_std", default=0.0, at_least=0.0)

    def max_distance(self) -> float:
        """
        Returns 'range_max'.
        """
        return self.range_max

    def on_model(self, sim: NewtonianSimulator) -> None:
        """
        Computes the ray directions, and creates the range output.
        """
        super().on_model(sim=sim)

        n = self.samples
        self.angles = np.linspace(start=self.angle_min, stop=self.angle_max, num=n)

        rays = np.zeros(shape=(1, n, 1, 2, 3), dtype=np.float32)
        rays[0, :, 0, 1, 0] = -np.sin(self.angles)
        rays[0, :, 0, 1, 2] = -np.cos(self.angles)
        self.rays = cast(typ="wp.array4d[wp.vec3f]", val=wp.array(data=rays, dtype=wp.vec3f, device=sim.device))
        self.depth = self.tracer.allocate_image_depth(view_count=1, width=n, height=1)
        self.period = 1.0 / self.rate if self.rate > 0.0 else sim.frame_dt

    def _laserscan(self, stamp: Time, data: np.ndarray) -> LaserScan:
        """
        Returns 'data' as a laser scan message.
        """
        msg = LaserScan()
        msg.header.stamp = stamp
        msg.header.frame_id = self.frame_id

        msg.angle_min = self.angle_min
        msg.angle_max = self.angle_max
        msg.angle_increment = (self.angle_max - self.angle_min) / max(self.samples - 1, 1)
        msg.time_increment = 0.0
        msg.scan_time = self.period
        msg.range_min = self.range_min
        msg.range_max = self.range_max
        msg.ranges = data.astype(np.float32).tolist()

        return msg


@SENSORS.register("lidar_2d")
class SensorLidar2D(_Base):
    """
    2D lidar with Gaussian noise ; no hit is inf.
    """

    def to_msg(self, stamp: Time) -> LaserScan:
        """
        Returns the last scan.
        """
        return self._laserscan(stamp=stamp, data=self.data)

    def update(self, sim: NewtonianSimulator, cache: Cache) -> None:
        """
        Casts the rays, and adds noise to the ranges.
        """
        cache.bvh_refit_shapes()
        self.tracer.update(state=sim.state, camera_transforms=self.transform(sim=sim, cache=cache), camera_rays=self.rays, depth_image=self.depth)
        ranges = cast(typ="wp.array", val=self.depth).numpy().reshape(-1).astype(np.float64)
        misses = (ranges <= 0.0) | (ranges > self.range_max)
        ranges = ranges + noise(sim=sim, std=self.noise_std, shape=ranges.shape)
        ranges[ranges < self.range_min] = -np.inf
        ranges[misses] = np.inf
        self.data = ranges


@SENSORS.register("lidar_3d")
class SensorLidar3D(SensorRaytrace):
    """
    3D lidar with random ray directions in each scan, as a non-repetitive scan pattern ; publishes the hits as a point cloud in the site frame.
    """
    msg_type = PointCloud2

    def __init__(self, name: str, p: Parameters) -> None:
        """
        Reads the scan keys.
        """
        super().__init__(name=name, p=p)

        self.points_per_second = p.get_float(key="points_per_second", default=21600.0, above=0.0)
        self.azimuth_min = p.get_float(key="azimuth_min", default=-np.pi)
        self.azimuth_max = p.get_float(key="azimuth_max", default=np.pi)
        self.elevation_min = p.get_float(key="elevation_min", default=0.0)
        self.elevation_max = p.get_float(key="elevation_max", default=0.5 * np.pi)
        self.range_min = p.get_float(key="range_min", default=0.05, at_least=0.0)
        self.range_max = p.get_float(key="range_max", default=30.0, above=0.0)
        self.noise_std = p.get_float(key="noise_std", default=0.0, at_least=0.0)

    def max_distance(self) -> float:
        """
        Returns 'range_max'.
        """
        return self.range_max

    def on_model(self, sim: NewtonianSimulator) -> None:
        """
        Computes the number of rays of one scan, and creates the range output.
        """
        super().on_model(sim=sim)

        self.count = max(int(round(self.points_per_second / self.rate)) if self.rate > 0.0 else int(round(self.points_per_second * sim.frame_dt)), 1)
        self.depth = self.tracer.allocate_image_depth(view_count=1, width=self.count, height=1)
        self.data = np.zeros(shape=(0, 3), dtype=np.float32)

    def _directions(self, sim: NewtonianSimulator) -> np.ndarray:
        """
        Returns 'count' random unit directions in the site frame (x forward, y left, z up).
        """
        azimuth = sim.rng.uniform(self.azimuth_min, self.azimuth_max, self.count)
        elevation = sim.rng.uniform(self.elevation_min, self.elevation_max, self.count)
        return np.stack([np.cos(elevation) * np.cos(azimuth), np.cos(elevation) * np.sin(azimuth), np.sin(elevation)], axis=-1)

    def to_msg(self, stamp: Time) -> PointCloud2:
        """
        Returns the last hits as 'x', 'y', 'z' float32 fields.
        """
        msg = PointCloud2()
        msg.header.stamp = stamp
        msg.header.frame_id = self.frame_id
        msg.height = 1
        msg.width = len(self.data)
        msg.fields = [PointField(name=n, offset=4 * i, datatype=PointField.FLOAT32, count=1) for i, n in enumerate(("x", "y", "z"))]
        msg.is_bigendian = False
        msg.point_step = 12
        msg.row_step = 12 * len(self.data)
        msg.is_dense = True
        msg.data = self.data.astype(np.float32).tobytes()

        return msg

    def update(self, sim: NewtonianSimulator, cache: Cache) -> None:
        """
        Casts the rays in new random directions, adds range noise, and keeps the hits in range.
        """
        cache.bvh_refit_shapes()
        directions = self._directions(sim=sim)
        rays = np.zeros(shape=(1, self.count, 1, 2, 3), dtype=np.float32)
        rays[0, :, 0, 1, 0] = -directions[:, 1]
        rays[0, :, 0, 1, 1] = directions[:, 2]
        rays[0, :, 0, 1, 2] = -directions[:, 0]
        rays_wp = cast(typ="wp.array4d[wp.vec3f]", val=wp.array(data=rays, dtype=wp.vec3f, device=sim.device))
        self.tracer.update(state=sim.state, camera_transforms=self.transform(sim=sim, cache=cache), camera_rays=rays_wp, depth_image=self.depth)
        ranges = cast(typ="wp.array", val=self.depth).numpy().reshape(-1).astype(np.float64)
        hits = (ranges > 0.0) & (ranges <= self.range_max)
        ranges = ranges + noise(sim=sim, std=self.noise_std, shape=ranges.shape)
        keep = hits & (ranges >= self.range_min)
        self.data = (directions[keep] * ranges[keep, None]).astype(np.float32)
