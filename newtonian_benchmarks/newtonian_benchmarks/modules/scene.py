
from __future__ import annotations

from typing import Any

import fnmatch
import json
from pathlib import Path

import numpy as np
import yaml

from newtonian.modules.params import Parameters
from newtonian.modules.plugins.environments.terrain import EnvironmentTerrain
from newtonian_benchmarks.modules.config import deep_merge, load_terrain_preset, scene_params


_TERRAIN_PRESETS = ("smooth", "slope", "stairs")
_MIN_TERRAIN_NCONMAX = 850


def resolve_terrain(terrain: Any, height: float, trial_seed: int | None = None) -> Any:
    """
    Resolves a terrain spec (preset name, {'preset': ..., ...}, or raw dict), scales '*_rel' keys by 'height',
    and substitutes seed='trial' with 'trial_seed'.
    """
    if terrain in (None, "flat"):
        return "flat"

    preset_name: str | None = None
    overrides: dict[str, Any] = {}
    if isinstance(terrain, str):
        preset_name = terrain
    elif isinstance(terrain, dict):
        if "preset" in terrain:
            preset_name = str(terrain["preset"])
            overrides = {k: v for k, v in terrain.items() if k != "preset"}
        else:
            overrides = dict(terrain)
    else:
        raise ValueError(f"unsupported terrain spec {terrain!r}")

    base_env: dict[str, Any] = {}
    solver_over: dict[str, Any] = {}
    if preset_name is not None:
        preset_rp = load_terrain_preset(name=preset_name)
        base_env = dict(preset_rp.get("environments", {}).get("ground", {}))
        base_env.pop("type", None)
        if "solver" in preset_rp:
            solver_over = preset_rp["solver"]

    merged: dict[str, Any] = {**base_env}
    for k, v in overrides.items():
        if k.endswith("_rel"):
            merged[k[:-4]] = round(float(v) * height, 5)
        else:
            merged[k] = v

    if merged.get("seed") == "trial" and trial_seed is not None:
        merged["seed"] = int(trial_seed)
    elif preset_name is not None and "seed" not in overrides and "seed" in base_env and trial_seed is not None:
        # Couple preset terrain seed to trial seed unless the benchmark config explicitly pins an integer seed
        merged["seed"] = int(trial_seed)

    if preset_name is not None:
        merged["_preset"] = preset_name
    if solver_over:
        merged["_solver"] = solver_over

    return merged


def resolve_parameters(params: dict[str, Any], mass: float, height: float, gravity: float = 9.81) -> dict[str, Any]:
    """
    Returns 'params' with the push forces and the payload in absolute units.
    """
    out = dict(params)

    # payload
    if "payload_frac" in out:
        out["payload"] = float(out.pop("payload_frac")) * mass

    # pushes
    pushes = out.get("push")
    if pushes and not isinstance(pushes, str):
        resolved = []
        for p in [pushes] if isinstance(pushes, dict) else pushes:
            p = dict(p)

            bw_key = "force_body_weight" if "force_body_weight" in p else ("force_bw" if "force_bw" in p else None)
            if bw_key is not None:
                is_rotation = str(p["dir"]).lstrip("+-").startswith("r")
                scale = mass * gravity * (height if is_rotation else 1.0)
                p["force"] = float(p.pop(bw_key)) * scale

            resolved.append(p)
        out["push"] = resolved

    return out


def find_pushes(params: dict[str, Any]) -> list[dict[str, Any]]:
    """
    Returns the pushes of 'params' that have a force.
    """
    p = params.get("push")
    if not p or isinstance(p, str):
        return []

    p = [p] if isinstance(p, dict) else p

    return [x for x in p if x.get("force", 0)]


def to_request(params: dict[str, Any], sensors: list[str], latency_mode: str = "add") -> dict[str, Any]:
    """
    Returns the '/newtonian/configure' request dict of 'params'.
    When 'latency_mode' is 'add' (default), 'sensor_latency' adds to each sensor's configured baseline latency.
    """
    settle = float(params.get("settle", 1.0))
    req: dict[str, Any] = {"reset": True, "defaults": True}

    # physics
    if "friction" in params:
        req["friction"] = float(params["friction"])
    if "payload" in params:
        req["payload_mass"] = float(params["payload"])

    # start state
    if "start" in params:
        req["state"] = params["start"]

    # pushes : a direction '+x' or 'rz' with its force or torque, from the end of the settle time
    pushes = find_pushes(params=params)
    if pushes:
        req["push"] = []
        for p in pushes:
            direction = str(p["dir"])
            sign = -1.0 if direction.startswith("-") else 1.0
            axis = direction.lstrip("+-")

            key = "force"
            if axis.startswith("r"):
                key, axis = "torque", axis[1:]

            vec = [0.0, 0.0, 0.0]
            vec["xyz".index(axis)] = sign * float(p["force"])
            req["push"].append({key: vec, "start": settle + float(p.get("at", 3.0)), "duration": float(p.get("duration", 0.2)), "body": p.get("body")})

    # latency of the commands and of the sensors ; jitter and drop apply to both
    lat_key = "latency_add" if latency_mode == "add" else "latency"
    lat = {k: float(params[k]) for k in ("jitter", "drop") if k in params}
    if "cmd_latency" in params or lat:
        req["inputs"] = {"*": {lat_key: float(params.get("cmd_latency", 0.0)), **lat}}
    if "sensor_latency" in params or lat:
        req["sensors"] = {s: {lat_key: float(params.get("sensor_latency", 0.0)), **lat} for s in sensors}

    # speed of the run
    if "rtf" in params:
        req["rtf"] = float(params["rtf"])

    return req


def scene_key(params: dict[str, Any], suite: dict[str, Any]) -> str:
    """
    Returns the canonical JSON text that identifies the simulator scene of a trial.
    """
    return json.dumps({"terrain": params.get("terrain", "flat") or "flat", "sim": suite.get("sim", {})}, sort_keys=True)


def write_scene(base: dict[str, Any], key: str, out: Path) -> Path:
    """
    Writes the simulator scene YAML of 'key' to 'out' and returns its path.
    Replaces any groundplane with the heightfield terrain and ensures MuJoCo nconmax >= 850 for non-flat terrains.
    """
    spec = json.loads(key)
    cfg = json.loads(json.dumps(base))
    rp = scene_params(cfg)

    terrain = spec["terrain"]
    if terrain not in ("flat", None):
        terrain = dict(terrain)
        solver_over = terrain.pop("_solver", None)
        terrain.pop("_preset", None)

        envs = rp.setdefault("environments", {})
        ground = envs.get("ground", {})
        # replace groundplane entries so there are no duplicate contacts at z = 0
        envs = {k: v for k, v in envs.items() if v.get("type") != "groundplane"}
        env_cfg = {
            "type": "terrain",
            "mu": ground.get("mu", 1.0),
            **({"color": list(ground["color"])} if "color" in ground else {}),
            **terrain,
        }
        envs["ground"] = env_cfg
        rp["environments"] = envs

        # merge preset solver overrides and ensure nconmax is large enough for heightfield contacts
        if isinstance(solver_over, dict):
            rp["solver"] = deep_merge(base=rp.get("solver", {}), over=solver_over)
        mujoco = rp.setdefault("solver", {}).setdefault("mujoco", {})
        if int(mujoco.get("nconmax", 0)) < _MIN_TERRAIN_NCONMAX:
            mujoco["nconmax"] = _MIN_TERRAIN_NCONMAX

    # values of 'sim' of the suite
    for k, v in spec["sim"].items():
        rp.setdefault("sim", {})[k] = v

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(yaml.safe_dump(cfg, sort_keys=False))

    return out


def _clean_group_name(name: str) -> str:
    low = name.strip().lower()
    if "hip" in low and ("thigh" in low or "thight" in low):
        return "hip_thigh"
    if "calf" in low or "calves" in low:
        return "calf"
    return low


def extract_effort_limits(scene_cfg: Path | dict[str, Any]) -> list[dict[str, Any]]:
    """
    Extracts drive effort_limit specs per joint group from a newtonian scene YAML or dict.
    Returns [{'group': str, 'patterns': list[str], 'effort_limit': float}, ...].
    """
    if isinstance(scene_cfg, (str, Path)):
        raw = yaml.safe_load(Path(scene_cfg).read_text())
    else:
        raw = scene_cfg
    rp = scene_params(raw)
    specs: list[dict[str, Any]] = []
    for robot_cfg in rp.get("robots", {}).values():
        if not isinstance(robot_cfg, dict):
            continue
        for drv_name, drv in robot_cfg.get("drives", {}).items():
            if not isinstance(drv, dict) or "effort_limit" not in drv:
                continue
            raw_j = drv.get("joints", "*")
            patterns = [str(raw_j)] if isinstance(raw_j, str) else [str(x) for x in raw_j]
            specs.append({
                "group": _clean_group_name(str(drv_name)),
                "patterns": patterns,
                "effort_limit": float(drv["effort_limit"]),
            })
    return specs


def match_joint_limits(joint_names: list[str], drive_specs: list[dict[str, Any]]) -> tuple[np.ndarray, dict[str, list[int]]]:
    """
    Maps each joint name to its effort_limit (NaN if unmatched) and returns group -> [joint indices].
    """
    limits = np.full(len(joint_names), np.nan, dtype=float)
    groups: dict[str, list[int]] = {}
    for idx, jname in enumerate(joint_names):
        for spec in drive_specs:
            if any(fnmatch.fnmatch(jname, pat) for pat in spec["patterns"]):
                limits[idx] = float(spec["effort_limit"])
                groups.setdefault(str(spec["group"]), []).append(idx)
                break
    return limits, groups


def _gaussian_blur_2d(grid: np.ndarray, sigma_cells: float) -> np.ndarray:
    """
    Separable 2D Gaussian smoothing (pure NumPy, edge-replicated padding) for footprint-scale terrain normals.
    """
    if sigma_cells <= 0.25:
        return grid
    radius = max(1, int(round(3.0 * sigma_cells)))
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    k = np.exp(-0.5 * (x / sigma_cells) ** 2)
    k /= k.sum()
    pad_y = np.pad(grid, ((radius, radius), (0, 0)), mode="edge")
    tmp = np.apply_along_axis(lambda col: np.convolve(col, k, mode="valid"), 0, pad_y)
    pad_x = np.pad(tmp, ((0, 0), (radius, radius)), mode="edge")
    return np.apply_along_axis(lambda row: np.convolve(row, k, mode="valid"), 1, pad_x)


class TerrainSurface:
    """
    Fast ground height and footprint-smoothed surface-normal evaluator for a benchmark scene.
    """

    def __init__(self, h: np.ndarray | None = None, hx: float = 0.0, hy: float = 0.0, resolution: float = 0.05, normal_footprint_m: float = 0.40) -> None:
        self.h = h
        self.hx = float(hx)
        self.hy = float(hy)
        self.resolution = float(resolution)
        self.normal_footprint_m = float(normal_footprint_m)
        if h is not None:
            self.rows, self.cols = h.shape
            sigma_cells = (0.5 * self.normal_footprint_m) / max(self.resolution, 1.0e-6)
            h_smooth = _gaussian_blur_2d(h.astype(np.float64), sigma_cells=sigma_cells)
            self.dy, self.dx = np.gradient(h_smooth, self.resolution)
        else:
            self.rows = self.cols = 0
            self.dx = self.dy = None

    @classmethod
    def flat(cls) -> TerrainSurface:
        """
        Returns a flat z = 0 terrain surface.
        """
        return cls()

    @classmethod
    def from_scene(cls, scene_cfg: Path | dict[str, Any]) -> TerrainSurface:
        """
        Builds a TerrainSurface from a scene YAML path or parameter dict.
        """
        if isinstance(scene_cfg, (str, Path)):
            raw = yaml.safe_load(Path(scene_cfg).read_text())
        else:
            raw = scene_cfg
        rp = scene_params(raw)
        envs = rp.get("environments", {})
        terrain_name, terrain_entry = next(((k, v) for k, v in envs.items() if isinstance(v, dict) and v.get("type") == "terrain"), (None, None))
        if terrain_name is None or terrain_entry is None or terrain_entry.get("kind", "flat") == "flat":
            return cls.flat()

        flat = {f"{terrain_name}.{k}": v for k, v in terrain_entry.items()}
        p = Parameters(flat).subtree(terrain_name)
        env = EnvironmentTerrain("ground", p)
        hx = p.get_float(key="size_x", default=20.0, above=0.0)
        hy = p.get_float(key="size_y", default=10.0, above=0.0)
        res = p.get_float(key="resolution", default=0.05, above=0.0)
        cols = int(round(2 * hx / res)) + 1
        rows = int(round(2 * hy / res)) + 1
        h = env.heights(xs=np.linspace(-hx, hx, cols), ys=np.linspace(-hy, hy, rows)).astype(np.float64)
        return cls(h=h, hx=hx, hy=hy, resolution=res)

    def _interp(self, grid: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """
        Bilinearly interpolates 'grid' at world coordinates (x, y), clamping to the grid bounds.
        """
        u = np.clip((x + self.hx) / (2.0 * self.hx) * (self.cols - 1), 0.0, self.cols - 1.0 - 1.0e-9)
        v = np.clip((y + self.hy) / (2.0 * self.hy) * (self.rows - 1), 0.0, self.rows - 1.0 - 1.0e-9)
        ix = u.astype(np.int64)
        iy = v.astype(np.int64)
        fx = u - ix
        fy = v - iy
        return (
            (1.0 - fy) * ((1.0 - fx) * grid[iy, ix] + fx * grid[iy, ix + 1])
            + fy * ((1.0 - fx) * grid[iy + 1, ix] + fx * grid[iy + 1, ix + 1])
        )

    def height_at(self, x: float, y: float) -> float:
        """
        Returns the terrain elevation at a single (x, y) point.
        """
        if self.h is None:
            return 0.0
        return float(self._interp(self.h, np.array([x], dtype=np.float64), np.array([y], dtype=np.float64))[0])

    def heights(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """
        Returns the terrain elevation for arrays (x, y).
        """
        if self.h is None:
            return np.zeros_like(x, dtype=np.float64)
        return self._interp(self.h, np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64))

    def normals(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """
        Returns unit surface normals of shape (N, 3) for arrays (x, y).
        """
        n = len(x)
        if self.h is None or self.dx is None or self.dy is None:
            out = np.zeros((n, 3), dtype=np.float64)
            out[:, 2] = 1.0
            return out
        gx = self._interp(self.dx, np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64))
        gy = self._interp(self.dy, np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64))
        vec = np.stack([-gx, -gy, np.ones(n, dtype=np.float64)], axis=1)
        return vec / np.linalg.norm(vec, axis=1, keepdims=True)
