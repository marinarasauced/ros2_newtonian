
from __future__ import annotations

from typing import TYPE_CHECKING

import copy
import math
import newton
import numpy as np
import warp as wp

from newtonian.modules.params import ParameterError
from newtonian.modules.plugins.environments.base import ENVIRONMENTS, Environment

if TYPE_CHECKING:
    from newtonian.modules.physics.simulator import NewtonianSimulator


@ENVIRONMENTS.register("terrain")
class EnvironmentTerrain(Environment):
    """
    Heightfield terrain around the origin, with a flat disk of radius 'clear' at the start.
    """
    default_color = (0.8, 0.8, 0.8)

    def heights(self, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
        """
        Returns the heights and shape of the heightfield.
        """
        p = self.p
        kind = p.get_choice(key="kind", choices=("flat", "slope", "smooth", "stairs"), default="flat")
        X, Y = np.meshgrid(xs, ys)
        h = np.zeros_like(X)
        start = p.get_float(key="start", default=1.0)

        if kind == "smooth":
            amplitude = p.get_float(key="amplitude", default=0.08, at_least=0.0)
            wavelength = p.get_float(key="wavelength", default=0.8, above=0.0)
            octaves = p.get_int(key="octaves", default=3, at_least=1)
            persistence = p.get_float(key="persistence", default=0.5, above=0.0)
            rng = np.random.default_rng(p.get_int(key="seed", default=42))
            h = _fractal_noise(X=X, Y=Y, wavelength=wavelength, octaves=octaves, persistence=persistence, rng=rng)
            h = amplitude * (h - h.min()) / max(float(np.ptp(h)), 1.0e-9)
            clear = p.get_float(key="clear", default=0.6, at_least=0.0)
            blend = p.get_float(key="blend", default=0.5, above=0.0)
            r = np.clip((np.hypot(X, Y) - clear) / blend, 0.0, 1.0)
            h = h * r * r * (3.0 - 2.0 * r)
            ramps = [float(v) for v in p.get(key="ramps", default=[])]
            if len(ramps) % 3:
                raise ParameterError(f"{p.prefix}ramps expected triplets [x_start, x_end, angle_deg] but got {ramps!r}")
            for x0, x1, angle in zip(ramps[0::3], ramps[1::3], ramps[2::3]):
                dx = max(x1 - x0, 0.0)
                if dx > 0.0:
                    t = np.clip((X - x0) / dx, 0.0, 1.0)
                    h = h + (t * t * (3.0 - 2.0 * t)) * dx * math.tan(math.radians(angle))
            return h
        elif kind == "slope":
            angle = math.radians(p.get_float(key="angle", default=15.0))
            length = p.get_float(key="length", default=3.5, above=0.0)
            down = p.get_bool(key="down", default=True)
            platform = p.get_float(key="platform", default=3.0, at_least=0.0)
            up = np.clip(X - start, 0.0, length)
            back = np.clip(X - (start + length + platform), 0.0, length) if down else 0.0
            h = (up - back) * math.tan(angle)
        elif kind == "stairs":
            for x0, x1, top in self._stairs_segments(hx=float(xs[-1])):
                h = np.where((X >= x0) & (X < x1), top, h)

        clear = p.get_float(key="clear", default=0.6, at_least=0.0)
        h = np.where(np.hypot(X, Y) < clear, 0.0, h)
        return h

    def on_build(self, sim: NewtonianSimulator, builder: newton.ModelBuilder) -> None:
        """
        Adds the terrain geometry to 'builder'.
        """
        super().on_build(sim=sim, builder=builder)
        p = self.p

        hx = p.get_float(key="size_x", default=20.0, above=0.0)
        hy = p.get_float(key="size_y", default=10.0, above=0.0)
        resolution = p.get_float(key="resolution", default=0.05, above=0.0)

        columns = int(round(2 * hx / resolution)) + 1
        rows = int(round(2 * hy / resolution)) + 1
        if columns * rows > 8_000_000:
            raise ParameterError(f"{p.prefix}resolution gives {columns * rows} cells which exceeds allowed quantity")

        h = self.heights(xs=np.linspace(start=-hx, stop=hx, num=columns), ys=np.linspace(start=-hy, stop=hy, num=rows)).astype(np.float32)
        hmin, self.hmax = float(h.min()), float(h.max())
        field = newton.Heightfield(data=h, nrow=rows, ncol=columns, hx=hx, hy=hy, min_z=hmin, max_z=max(self.hmax, hmin + 1.0e-3))

        natural = p.get_bool(key="natural", default=False)
        hfield_cfg = copy.copy(self.cfg)
        if natural:
            hfield_cfg.is_visible = False
        custom = {"mujoco:hfield_base": 1.0} if "mujoco:hfield_base" in builder.custom_attributes else None
        builder.add_shape_heightfield(xform=wp.transform(wp.vec3(0.0, 0.0, 0.0), wp.quat_identity()), heightfield=field, cfg=hfield_cfg, color=self.color, custom_attributes=custom)
        if natural:
            stone_ranges = self._stairs_stone_ranges(hx=hx) if p.get(key="kind", default="flat") == "stairs" else None
            self._natural_mesh(builder=builder, h=h, hx=hx, hy=hy, resolution=resolution, stone_ranges=stone_ranges)

    def _stairs_segments(self, hx: float) -> list[tuple[float, float, float]]:
        """
        Returns the stair tread intervals (x0, x1, height) along x from 'step_height' (or 'step_heights'), 'step_length', 'steps', 'down', and 'platform'.
        """
        p = self.p
        start = p.get_float(key="start", default=1.0)
        length = p.get_float(key="step_length", default=0.35, above=0.0)
        down = p.get_bool(key="down", default=True)
        platform = p.get_float(key="platform", default=3.0, above=0.0)
        raw = p.get(key="step_heights", default=None)
        if raw is not None:
            deltas = [float(v) for v in raw]
            if not deltas:
                raise ParameterError(f"{p.prefix}step_heights must not be empty")
        else:
            height = p.get_float(key="step_height", default=0.08)
            count = p.get_int(key="steps", default=5, at_least=1)
            deltas = [height] * count

        levels = np.cumsum(deltas).tolist()
        segments: list[tuple[float, float, float]] = []
        x = start
        for k, top in enumerate(levels):
            is_top = k == len(levels) - 1
            if is_top:
                x_next = min(x + platform, hx) if down else hx + 1.0
            else:
                x_next = min(x + length, hx)
            if x_next > x:
                segments.append((x, x_next, float(top)))
            x = x_next
            if x >= hx:
                return segments
        if down:
            for top in reversed(levels[:-1]):
                x_next = min(x + length, hx)
                if x_next > x:
                    segments.append((x, x_next, float(top)))
                x = x_next
                if x >= hx:
                    break
        return segments

    def _stairs_stone_ranges(self, hx: float) -> list[tuple[float, float]]:
        """
        Returns the x intervals covered by cobblestone steps, leaving the middle of the top platform as natural grass.
        """
        p = self.p
        length = p.get_float(key="step_length", default=0.35, above=0.0)
        down = p.get_bool(key="down", default=True)
        segments = self._stairs_segments(hx=hx)
        if not segments:
            return []
        raw = p.get(key="step_heights", default=None)
        count = len(raw) if raw is not None else p.get_int(key="steps", default=5, at_least=1)
        top_idx = min(count - 1, len(segments) - 1)
        top_x0, top_x1, _ = segments[top_idx]
        lip = min(length, 0.25 * max(top_x1 - top_x0, 0.0))
        ranges = [(segments[0][0], min(top_x0 + lip, top_x1))]
        if down and top_idx + 1 < len(segments):
            ranges.append((max(top_x1 - lip, top_x0), segments[-1][1]))
        return ranges

    def _natural_mesh(self, builder: newton.ModelBuilder, h: np.ndarray, hx: float, hy: float, resolution: float, stone_ranges: list[tuple[float, float]] | None = None) -> None:
        """
        Adds a visual-only textured mesh of 'h' shaded as grass on flat ground, dirt on moderate slopes, and gravel on steep slopes, or cobblestone inside 'stone_ranges'.
        """
        p = self.p
        slope_dirt = p.get_float(key="slope_dirt", default=12.0, above=0.0)
        slope_rock = p.get_float(key="slope_rock", default=24.0, above=slope_dirt)
        seed = p.get_int(key="seed", default=42)

        rows, columns = h.shape
        xs, ys = np.linspace(start=-hx, stop=hx, num=columns), np.linspace(start=-hy, stop=hy, num=rows)
        X, Y = np.meshgrid(xs, ys)
        vertices = np.stack([X.ravel(), Y.ravel(), h.ravel()], axis=-1).astype(np.float32)
        dy, dx = np.gradient(h.astype(np.float64), resolution)
        normals = np.stack([-dx.ravel(), -dy.ravel(), np.ones(rows * columns, dtype=np.float64)], axis=-1)
        normals = (normals / np.linalg.norm(normals, axis=-1, keepdims=True)).astype(np.float32)
        r, c = np.meshgrid(np.arange(rows - 1), np.arange(columns - 1), indexing="ij")
        v0 = (r * columns + c).ravel()
        indices = np.stack([v0, v0 + 1, v0 + columns + 1, v0, v0 + columns + 1, v0 + columns], axis=-1).astype(np.int32).ravel()

        scale = max(1, min(2, 1536 // max(rows, columns)))
        th, tw = rows * scale, columns * scale
        texture = _natural_texture(h=h, hx=hx, hy=hy, resolution=resolution, scale=scale, slope_dirt=slope_dirt, slope_rock=slope_rock, seed=seed, stone_ranges=stone_ranges)

        u = np.linspace(start=0.5 / tw, stop=1.0 - 0.5 / tw, num=columns, dtype=np.float32)
        v = np.linspace(start=1.0 - 0.5 / th, stop=0.5 / th, num=rows, dtype=np.float32)
        U, V = np.meshgrid(u, v)
        uvs = np.stack([U.ravel(), V.ravel()], axis=-1)

        cfg = copy.copy(self.cfg)
        cfg.has_shape_collision = False
        cfg.has_particle_collision = False
        mesh = newton.Mesh(vertices, indices, normals=normals, uvs=uvs, texture=texture, roughness=0.92, compute_inertia=False)
        builder.add_shape_mesh(body=-1, mesh=mesh, cfg=cfg, color=(1.0, 1.0, 1.0))



# --- Helper Functions -----------------------------------------------------------


def _fractal_noise(X: np.ndarray, Y: np.ndarray, wavelength: float, octaves: int, persistence: float, rng: np.random.Generator) -> np.ndarray:
    """
    Returns fractal value noise at (X, Y): each octave rotates the lattice, halves the wavelength, multiplies the amplitude by 'persistence', and interpolates with a smoothstep.
    """
    total = np.zeros_like(X, dtype=np.float32)
    amplitude = np.float32(1.0)
    for o in range(octaves):
        cell = np.float32(wavelength / 2 ** o)
        c, s = np.float32(math.cos(0.65 * o)), np.float32(math.sin(0.65 * o))
        rx = c * X - s * Y
        ry = s * X + c * Y
        u = (rx - rx.min()) / cell
        v = (ry - ry.min()) / cell
        lattice = rng.standard_normal(size=(int(v.max()) + 2, int(u.max()) + 2)).astype(np.float32)
        i, j = u.astype(np.int32), v.astype(np.int32)
        fu, fv = u - i, v - j
        su, sv = fu * fu * (np.float32(3.0) - np.float32(2.0) * fu), fv * fv * (np.float32(3.0) - np.float32(2.0) * fv)
        a = lattice[j, i] + su * (lattice[j, i + 1] - lattice[j, i])
        b = lattice[j + 1, i] + su * (lattice[j + 1, i + 1] - lattice[j + 1, i])
        total += amplitude * (a + sv * (b - a))
        amplitude *= np.float32(persistence)
    return total


def _smoothstep(x: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """
    Returns the cubic Hermite interpolation of 'x' between 'lo' and 'hi'.
    """
    t = np.clip((x - lo) / max(hi - lo, 1.0e-6), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _box_blur(a: np.ndarray, radius: int) -> np.ndarray:
    """
    Returns a separable box-filtered copy of 2D array 'a' with half-width 'radius'.
    """
    w = 2 * radius + 1
    out = a
    for axis in (0, 1):
        pad = [(radius, radius), (0, 0)] if axis == 0 else [(0, 0), (radius, radius)]
        p = np.pad(array=out, pad_width=pad, mode="edge")
        c = np.cumsum(p, axis=axis)
        if axis == 0:
            c = np.concatenate([np.zeros(shape=(1, p.shape[1]), dtype=p.dtype), c], axis=0)
            out = (c[w:] - c[:-w]) / w
        else:
            c = np.concatenate([np.zeros(shape=(p.shape[0], 1), dtype=p.dtype), c], axis=1)
            out = (c[:, w:] - c[:, :-w]) / w
    return out


def _upsample(a: np.ndarray, scale: int) -> np.ndarray:
    """
    Bilinearly upsamples 2D array 'a' by integer factor 'scale'.
    """
    if scale <= 1:
        return a
    rows, columns = a.shape
    ry = np.linspace(start=0.0, stop=rows - 1.0, num=rows * scale)
    rx = np.linspace(start=0.0, stop=columns - 1.0, num=columns * scale)
    iy = np.clip(ry.astype(int), 0, rows - 2)
    ix = np.clip(rx.astype(int), 0, columns - 2)
    fy, fx = (ry - iy)[:, None], (rx - ix)[None, :]
    return (
        (1.0 - fy) * ((1.0 - fx) * a[iy[:, None], ix[None, :]] + fx * a[iy[:, None], ix[None, :] + 1])
        + fy * ((1.0 - fx) * a[iy[:, None] + 1, ix[None, :]] + fx * a[iy[:, None] + 1, ix[None, :] + 1])
    )


def _cobblestone_rgb(X: np.ndarray, Y: np.ndarray, grain: np.ndarray, speckle: np.ndarray) -> np.ndarray:
    """
    Returns float32 RGB in [0, 1] of weathered staggered cobblestone with dark mossy mortar seams.
    """
    sx, sy = np.float32(0.20), np.float32(0.16)
    wx = X + np.float32(0.014) * grain
    wy = Y + np.float32(0.014) * np.roll(grain, shift=7, axis=0)

    row_f = wy / sy
    row = np.floor(row_f).astype(np.int32)
    fy = row_f - row
    column_f = (wx + np.float32(0.5) * sx * (row & 1)) / sx
    column = np.floor(column_f).astype(np.int32)
    fx = column_f - column

    h1 = np.mod(np.sin(column * np.float32(127.1) + row * np.float32(311.7)) * np.float32(43758.5453), np.float32(1.0))
    h2 = np.mod(np.sin(column * np.float32(269.5) + row * np.float32(183.3)) * np.float32(43758.5453), np.float32(1.0))

    dx = np.minimum(fx, np.float32(1.0) - fx) * sx
    dy = np.minimum(fy, np.float32(1.0) - fy) * sy
    corner = np.hypot(np.maximum(np.float32(0.028) - dx, np.float32(0.0)), np.maximum(np.float32(0.028) - dy, np.float32(0.0)))
    edge_dist = np.minimum(dx, dy) - np.float32(0.45) * corner
    stone_mask = _smoothstep(x=edge_dist, lo=0.004, hi=0.016)[..., None]
    crown = (np.float32(0.86) + np.float32(0.18) * _smoothstep(x=edge_dist, lo=0.008, hi=0.055))[..., None]

    slate = np.array([0.16, 0.16, 0.17], dtype=np.float32)
    granite = np.array([0.23, 0.22, 0.21], dtype=np.float32)
    warm = np.array([0.25, 0.22, 0.18], dtype=np.float32)
    mortar = np.array([0.08, 0.10, 0.06], dtype=np.float32)

    base = (np.float32(1.0) - h1[..., None]) * slate + h1[..., None] * granite
    stone = (np.float32(1.0) - np.float32(0.55) * h2[..., None]) * base + (np.float32(0.55) * h2[..., None]) * warm
    stone = stone * crown
    rgb = (np.float32(1.0) - stone_mask) * mortar + stone_mask * stone
    return np.clip(rgb + (np.float32(0.022) * grain + speckle)[..., None], 0.0, 1.0)


def _natural_texture(h: np.ndarray, hx: float, hy: float, resolution: float, scale: int, slope_dirt: float, slope_rock: float, seed: int, stone_ranges: list[tuple[float, float]] | None = None) -> np.ndarray:
    """
    Returns an uint8 RGB texture of shape (rows * scale, columns * scale, 3) blending grass, dirt, and gravel by slope with cavity and elevation shading.
    When 'stone_ranges' is given, those x intervals are shaded as cobblestone while surrounding ground and the top platform stay natural grass.
    """
    hf = h.astype(np.float64)
    dy, dx = np.gradient(hf, resolution)
    slope_deg = _upsample(a=np.degrees(np.arctan(np.hypot(dx, dy))), scale=scale)

    radius = max(1, int(round(0.45 / resolution)))
    local_mean = _box_blur(a=_box_blur(a=hf, radius=radius), radius=radius)
    relief = _upsample(a=hf - local_mean, scale=scale)
    h_span = float(np.ptp(hf))
    hn = _upsample(a=(hf - float(hf.min())) / max(h_span, 1.0e-6), scale=scale)
    elev_strength = min(h_span / 0.35, 1.0)

    th, tw = slope_deg.shape
    X, Y = np.meshgrid(np.linspace(start=-hx, stop=hx, num=tw, dtype=np.float32), np.linspace(start=-hy, stop=hy, num=th, dtype=np.float32))
    rng = np.random.default_rng(seed + 1337)
    patch = _fractal_noise(X=X, Y=Y, wavelength=1.6, octaves=3, persistence=0.5, rng=rng)
    patch = (patch - patch.mean()) / max(float(patch.std()), 1.0e-6)
    grain = _fractal_noise(X=X, Y=Y, wavelength=0.18, octaves=2, persistence=0.55, rng=rng)
    grain = (grain - grain.mean()) / max(float(grain.std()), 1.0e-6)
    speckle = rng.normal(loc=0.0, scale=0.022, size=(th, tw)).astype(np.float32)

    grass_a = np.array([0.12, 0.21, 0.07], dtype=np.float32)
    grass_b = np.array([0.20, 0.29, 0.11], dtype=np.float32)
    dirt_a = np.array([0.14, 0.09, 0.05], dtype=np.float32)
    dirt_b = np.array([0.22, 0.15, 0.09], dtype=np.float32)
    rock_a = np.array([0.16, 0.16, 0.15], dtype=np.float32)
    rock_b = np.array([0.24, 0.23, 0.21], dtype=np.float32)

    mix = _smoothstep(x=patch, lo=-1.4, hi=1.4)[..., None]
    grass = (1.0 - mix) * grass_a + mix * grass_b
    dirt = (1.0 - mix) * dirt_a + mix * dirt_b
    rock = (1.0 - mix) * rock_a + mix * rock_b

    eff_slope = slope_deg + 5.0 * patch + 2.0 * grain
    w_dirt = _smoothstep(x=eff_slope, lo=0.55 * slope_dirt, hi=1.55 * slope_dirt)[..., None]
    w_rock = _smoothstep(x=eff_slope, lo=0.65 * slope_rock, hi=1.45 * slope_rock)[..., None]

    rgb = (1.0 - w_dirt) * grass + w_dirt * dirt
    rgb = (1.0 - w_rock) * rgb + w_rock * rock

    ao = 0.94 + 0.28 * np.tanh(relief / 0.07)
    elev = 1.0 + elev_strength * (0.20 * (hn - 0.5))
    rgb = rgb * (ao * elev)[..., None]
    rgb = np.clip(rgb + (0.022 * grain + speckle)[..., None], 0.0, 1.0)

    if stone_ranges:
        xw = X + np.float32(0.06) * patch + np.float32(0.02) * grain
        mask = np.zeros_like(X, dtype=np.float32)
        for x0, x1 in stone_ranges:
            m = _smoothstep(x=xw, lo=x0 - 0.04, hi=x0 + 0.04) * (np.float32(1.0) - _smoothstep(x=xw, lo=x1 - 0.08, hi=x1 + 0.08))
            mask = np.maximum(mask, m)
        w_stone = mask[..., None]
        cobble = _cobblestone_rgb(X=X, Y=Y, grain=grain, speckle=speckle)
        riser_shade = (np.float32(1.0) - np.float32(0.28) * _smoothstep(x=slope_deg, lo=20.0, hi=55.0))[..., None]
        cobble = np.clip(cobble * riser_shade * (0.94 + 0.16 * np.tanh(relief / 0.07))[..., None], 0.0, 1.0)
        rgb = (np.float32(1.0) - w_stone) * rgb + w_stone * cobble

    return (255.0 * rgb).astype(np.uint8)
