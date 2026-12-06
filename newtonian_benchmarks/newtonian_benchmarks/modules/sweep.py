
from __future__ import annotations

from typing import Any

import hashlib
import itertools
import json
import random
import re
from pathlib import Path

import numpy as np

from newtonian_benchmarks.modules.config import defaults
from newtonian_benchmarks.modules.scene import resolve_terrain


def _slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9.+_-]+", "_", text).strip("_")[:100]


_NOMINAL_VALUES: dict[str, Any] = {
    "vy": 0.0,
    "wz": 0.0,
    "friction": 1.0,
    "payload": 0.0,
    "payload_frac": 0.0,
    "cmd_latency": 0.0,
    "sensor_latency": 0.0,
    "jitter": 0.0,
    "drop": 0.0,
}


def _is_nominal(key: str, value: Any) -> bool:
    if key == "push":
        return not value or value == "none"
    if key in _NOMINAL_VALUES:
        try:
            return abs(float(value) - float(_NOMINAL_VALUES[key])) < 1.0e-9
        except (TypeError, ValueError):
            return False
    return False


def scenario_name(params: dict[str, Any], varied: dict[str, Any]) -> str:
    """
    Returns a clean, human-readable scenario folder name with no seed or hash IDs (e.g. 'smooth_vx-0.6').
    When more than 3 axes vary (e.g. ablation or random suites), omits nominal/no-op secondary values
    (wz=0, friction=1.0, push=none, payload_frac=0, latencies=0) so labels stay compact and readable.
    """
    compact = len(varied) > 3
    parts: list[str] = []
    if "terrain" in varied:
        parts.append(label(value=varied["terrain"]))
    else:
        t = params.get("terrain", "flat")
        if isinstance(t, dict):
            parts.append(str(t.get("_preset") or t.get("kind") or "flat"))
        else:
            parts.append("flat" if t in (None, "flat") else str(t))

    for k, v in varied.items():
        if k == "terrain":
            continue
        if compact and _is_nominal(k, v):
            continue
        if k == "push":
            parts.append(f"push-{_push_label(v)}")
        else:
            parts.append(f"{k}-{label(value=v)}")

    return _slug("_".join(parts)) or "default"


def trial_name(params: dict[str, Any], varied: dict[str, Any], seed: int) -> str:
    """
    Returns a clean, human-readable trial identifier (e.g. 'smooth_vx-0.6/seed-42').
    """
    return f"{scenario_name(params=params, varied=varied)}/seed-{int(seed)}"


COMMAND_KEYS = ("vx", "vy", "wz", "height", "yaw_hold", "profile", "ramp", "freq", "go", "duration", "settle")
OTHER_KEYS = ("friction", "payload", "payload_frac", "cmd_latency", "sensor_latency", "jitter", "drop", "push", "terrain", "start", "rtf")
KEYS = COMMAND_KEYS + OTHER_KEYS

# keys of a suite that are merged, key by key, over the defaults of the file
MERGE_KEYS = ("trial", "thresholds", "pass", "fixed", "sim")


def label(value: Any) -> str:
    """
    Returns a short text for an axis value, hiding internal keys (starting with '_') and seed='trial'.
    """
    if isinstance(value, dict):
        items = [str(v) for k, v in value.items() if not str(k).startswith("_") and not (k == "seed" and v == "trial")]
        return "_".join(items) if items else "flat"

    return str(value)


def _push_label(push: Any) -> str:
    if not push or push == "none":
        return "none"
    items = [push] if isinstance(push, dict) else list(push)
    parts = []
    for p in items:
        d = str(p.get("dir", ""))
        if "force_body_weight" in p:
            mag = f"{p['force_body_weight']}bw"
        elif "force_bw" in p:
            mag = f"{p['force_bw']}bw"
        else:
            mag = f"{p.get('force', 0)}N"
        parts.append(f"{d}_{mag}")
    return "+".join(parts) or "none"


def flat_params(params: dict[str, Any], trial_defaults: dict[str, Any], raw_axes: dict[str, str] | None = None) -> dict[str, Any]:
    """
    Returns normalized 'param_*' columns for consistent CSV analysis across suites and runs.
    """
    p = {**trial_defaults, **params}
    terrain = p.get("terrain", "flat")
    if isinstance(terrain, dict):
        t_kind = str(terrain.get("kind", "flat"))
        t_preset = str(terrain.get("_preset", ""))
        t_seed = terrain.get("seed", "")
        t_label = (raw_axes or {}).get("terrain") or (t_preset or t_kind)
    else:
        t_kind = "flat"
        t_preset = "flat" if terrain in (None, "flat") else str(terrain)
        t_seed = ""
        t_label = "flat"

    return {
        "param_terrain": t_label,
        "param_terrain_kind": t_kind,
        "param_terrain_preset": t_preset,
        "param_terrain_seed": t_seed,
        "param_vx": float(p.get("vx", 0.0)),
        "param_vy": float(p.get("vy", 0.0)),
        "param_wz": float(p.get("wz", 0.0)),
        "param_height": float(p.get("height", 0.0)),
        "param_yaw_hold": bool(p.get("yaw_hold", False)),
        "param_profile": str(p.get("profile", "step")),
        "param_friction": p.get("friction", ""),
        "param_payload_frac": p.get("payload_frac", ""),
        "param_push": _push_label(p.get("push")),
        "param_cmd_latency": float(p.get("cmd_latency", 0.0)),
        "param_sensor_latency": float(p.get("sensor_latency", 0.0)),
        "param_jitter": float(p.get("jitter", 0.0)),
        "param_drop": float(p.get("drop", 0.0)),
    }


def expand(suite: dict[str, Any], limits: dict[str, list[float]] | None = None, height: float | None = None) -> list[dict[str, Any]]:
    """
    Returns the trials of 'suite'.
    """
    limits = limits or {}
    fixed = dict(suite.get("fixed", {}))
    nom_height = float(height if height is not None else suite.get("trial", {}).get("height", 0.27))

    # values of each axis
    axes: dict[str, list[Any]] = {}
    for name, values in suite.get("axes", {}).items():
        if name not in KEYS:
            raise ValueError(f"unknown axis {name!r}; allowed {KEYS}")
        axes[name] = _values(values=values, limits=limits)

    for name in fixed:
        if name not in KEYS:
            raise ValueError(f"unknown key {name!r}; allowed {KEYS}")

    # points of the sweep
    combos = _points(axes=axes, suite=suite)

    # one trial for each point and seed
    trials = []
    used_keys: set[tuple[str, int]] = set()
    suite_name = _slug(str(suite.get("name", "suite"))) or "suite"
    for combo in combos:
        varied = dict(zip(axes, combo))
        base_scen = scenario_name(params={**fixed, **varied}, varied=varied)
        for seed in suite.get("seeds", [42]):
            params = {**fixed, **varied}
            if "terrain" in params:
                params["terrain"] = resolve_terrain(terrain=params["terrain"], height=nom_height, trial_seed=int(seed))

            # the suite name is part of the id in a file with several suites, so that two suites can hold the same point
            key = [suite.get("name"), params, seed] if suite.get("_in_run") else [params, seed]
            tid = hashlib.sha1(json.dumps(key, sort_keys=True).encode()).hexdigest()[:10]

            scen = base_scen
            n = 2
            while (scen, int(seed)) in used_keys:
                scen = f"{base_scen}_{n}"
                n += 1
            used_keys.add((scen, int(seed)))

            scenario_key = f"{suite_name}__{scen}"
            trials.append({
                "id": tid,
                "name": f"{scen}__s{int(seed)}",
                "scenario": scen,
                "scenario_key": scenario_key,
                "dir": f"scenarios/{scenario_key}",
                "axes": {k: label(value=v) for k, v in varied.items()},
                "params": params,
                "seed": int(seed),
            })

    return trials


def _values(values: Any, limits: dict[str, list[float]]) -> list[Any]:
    """
    Returns the values of one axis.
    """
    if isinstance(values, dict) and "frac_of" in values:
        upper = limits[values["frac_of"]][1]
        return [round(float(v) * upper, 4) for v in values["values"]]

    if isinstance(values, dict) and "from_limits" in values:
        lo, hi = limits[values["from_limits"]]
        n = int(values.get("n", 5))
        k = float(values.get("scale", 1.0))
        return [round(lo * k + (hi * k - lo * k) * i / max(n - 1, 1), 4) for i in range(n)]

    return list(values)


def _points(axes: dict[str, list[Any]], suite: dict[str, Any]) -> list[tuple]:
    """
    Returns the points of the sweep.
    """
    sampling = suite.get("sampling", "grid")
    names = list(axes)

    if sampling == "grid":
        return list(itertools.product(*axes.values())) if axes else [()]

    if sampling == "ablation":
        base = [axes[n][0] for n in names]
        combos = [tuple(base)]
        for i, n in enumerate(names):
            for v in axes[n][1:]:
                c = list(base)
                c[i] = v
                combos.append(tuple(c))
        return combos

    if sampling != "random":
        raise ValueError(f"unknown sampling {sampling!r}")

    rng = random.Random(int(suite.get("sampling_seed", 42)))
    sizes = [len(axes[n]) for n in names]
    total = int(np.prod(sizes)) if sizes else 1
    picks = rng.sample(range(total), min(int(suite.get("samples", 20)), total))

    combos = []
    for index in sorted(picks):
        combo = []
        for n, size in zip(reversed(names), reversed(sizes)):
            index, k = divmod(index, size)
            combo.append(axes[n][k])
        combos.append(tuple(reversed(combo)))

    return combos


def find_suites(run: dict[str, Any]) -> list[dict[str, Any]]:
    """
    Returns the suites of 'run'.
    """
    base = defaults(run=run)
    if "suites" not in run:
        return [{**base, "name": base.get("name", "suite")}]

    library = run.get("axes", {})
    out = []
    for name, over in run["suites"].items():
        over = over or {}
        suite: dict[str, Any] = {**base, "name": name, "_in_run": True}

        for k, v in over.items():
            if k in ("cross", "axes"):
                continue
            suite[k] = {**base.get(k, {}), **v} if k in MERGE_KEYS and isinstance(v, dict) else v

        axes: dict[str, Any] = {}
        for item in over.get("cross", []):
            if isinstance(item, str):
                if item not in library:
                    raise ValueError(f"suite {name!r}: axis {item!r} is not in the 'axes' library {sorted(library)}")
                axes[item] = library[item]
            else:
                axes.update(item)
        axes.update(over.get("axes", {}))

        suite["axes"] = axes
        out.append(suite)

    return out


def expand_run(
    run: dict[str, Any],
    limits: dict[str, list[float]] | None = None,
    only: list[str] | None = None,
    seeds_override: list[int] | None = None,
    terrain_override: list[Any] | None = None,
) -> list[dict[str, Any]]:
    """
    Returns the trials of the suites of 'run'.
    """
    suites = find_suites(run=run)

    if only:
        unknown = sorted(set(only) - {s["name"] for s in suites})
        if unknown:
            raise ValueError(f"unknown suites {unknown}; the file has {[s['name'] for s in suites]}")
        suites = [s for s in suites if s["name"] in only]

    trials = []
    for suite in suites:
        if seeds_override is not None:
            suite = {**suite, "seeds": list(seeds_override)}
        if terrain_override is not None:
            suite = {**suite, "axes": {**suite.get("axes", {}), "terrain": list(terrain_override)}}
        cfg = {k: v for k, v in suite.items() if k != "axes"}
        for t in expand(suite=suite, limits=limits):
            trials.append({**t, "suite": suite["name"], "cfg": cfg})

    return trials
