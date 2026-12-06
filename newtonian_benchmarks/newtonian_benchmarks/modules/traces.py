
from __future__ import annotations

from typing import TYPE_CHECKING, Any

import csv
import gzip
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from newtonian_benchmarks.modules.metrics import Context


def sanitize_json(obj: Any) -> Any:
    """
    Recursively converts non-finite floats (NaN/Inf) and NumPy scalars to strict JSON-safe types.
    """
    if isinstance(obj, dict):
        return {str(k): sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return None if not math.isfinite(v) else v
    if isinstance(obj, (np.integer, int)) and not isinstance(obj, bool):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, Path):
        return str(obj)
    return obj


def dump_json(path: Path, obj: Any) -> None:
    """
    Writes strict JSON (allow_nan=False) with NaN/Inf sanitized to null.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(sanitize_json(obj), indent=2, allow_nan=False) + "\n")


def _joint_labels(names: list[str], count: int) -> list[str]:
    if len(names) >= count:
        return [str(n) for n in names[:count]]
    return [f"j{i}" for i in range(count)]


def _fmt(v: float) -> str:
    return "" if not math.isfinite(v) else f"{v:.6f}"


def _align_matrix(target_t: np.ndarray, src_t: np.ndarray, src_mat: np.ndarray) -> np.ndarray:
    """
    Linearly interpolates each column of src_mat (M, C) onto target_t (N,), clamping at endpoints.
    """
    n, c = len(target_t), src_mat.shape[1]
    if len(src_t) == 0 or c == 0:
        return np.zeros((n, c), dtype=float)
    if len(src_t) == 1:
        return np.tile(src_mat[0:1, :], (n, 1))
    order = np.argsort(src_t, kind="mergesort")
    st = src_t[order]
    sm = src_mat[order]
    out = np.empty((n, c), dtype=float)
    for k in range(c):
        out[:, k] = np.interp(target_t, st, sm[:, k])
    return out


def write_trial_trace(
    trace_path: Path,
    meta_path: Path,
    ctx: Context | None,
    js: list,
    js_names: list[str],
    cmd_u: list[tuple[float, list[float], list[float]]],
    cmd_names: list[str],
    cmd_timing: dict[str, Any],
    pushes: list[dict[str, Any]],
    timing: dict[str, Any],
    rtf: float,
    duration: float,
    frame_rate: float,
    profile: dict[str, Any],
    scene_cfg: str,
    drive_specs: list[dict[str, Any]],
) -> None:
    """
    Writes ONE merged gzipped CSV time-series file (<controller>__s<seed>.csv.gz) combining
    base pose/velocity/command/distance + joint q/dq/tau + joint command q_cmd aligned on base t.
    Writes a companion *_events.csv ONLY if there is at least one event (push or fall).
    Writes lightweight trial metadata JSON to meta_path (under meta/trials/) for --reanalyze & video.
    """
    trace_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.parent.mkdir(parents=True, exist_ok=True)

    js_count = len(js[0][1]) if js else 0
    js_labels = _joint_labels(js_names, js_count)
    cmd_count = len(cmd_u[0][1]) if cmd_u else 0
    cmd_labels = _joint_labels(cmd_names, cmd_count)

    base_cols = [
        "t", "x", "y", "z", "qx", "qy", "qz", "qw", "ground_z", "height_rel",
        "roll", "pitch", "yaw", "tilt",
        "vx_h", "vy_h", "wz",
        "cmd_vx", "cmd_vy", "cmd_wz", "cmd_height", "dist",
    ]
    js_cols = [f"q_{n}" for n in js_labels] + [f"dq_{n}" for n in js_labels] + [f"tau_{n}" for n in js_labels]
    cmd_cols = [f"q_cmd_{n}" for n in cmd_labels]
    header = base_cols + js_cols + cmd_cols

    with gzip.open(trace_path, "wt", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        if ctx is not None and len(ctx.t) > 0:
            t_arr = ctx.t
            n_rows = len(t_arr)

            if js_count > 0:
                tj = np.array([float(r[0]) for r in js], dtype=float)
                q_mat = np.array([[float(r[1][i]) if i < len(r[1]) else 0.0 for i in range(js_count)] for r in js], dtype=float)
                dq_mat = np.array([[float(r[2][i]) if i < len(r[2]) else 0.0 for i in range(js_count)] for r in js], dtype=float)
                tau_mat = np.array([[float(r[3][i]) if i < len(r[3]) else 0.0 for i in range(js_count)] for r in js], dtype=float)
                q_al = _align_matrix(t_arr, tj, q_mat)
                dq_al = _align_matrix(t_arr, tj, dq_mat)
                tau_al = _align_matrix(t_arr, tj, tau_mat)
            else:
                q_al = dq_al = tau_al = np.zeros((n_rows, 0), dtype=float)

            if cmd_count > 0:
                tc = np.array([float(r[0]) for r in cmd_u], dtype=float)
                qc_mat = np.array([[float(r[1][i]) if i < len(r[1]) else 0.0 for i in range(cmd_count)] for r in cmd_u], dtype=float)
                qc_al = _align_matrix(t_arr, tc, qc_mat)
            else:
                qc_al = np.zeros((n_rows, 0), dtype=float)

            for i in range(n_rows):
                row_vals = [
                    _fmt(float(ctx.t[i])),
                    _fmt(float(ctx.pos[i, 0])),
                    _fmt(float(ctx.pos[i, 1])),
                    _fmt(float(ctx.pos[i, 2])),
                    _fmt(float(ctx.quat[i, 0])),
                    _fmt(float(ctx.quat[i, 1])),
                    _fmt(float(ctx.quat[i, 2])),
                    _fmt(float(ctx.quat[i, 3])),
                    _fmt(float(ctx.ground_z[i])),
                    _fmt(float(ctx.height_rel[i])),
                    _fmt(float(ctx.roll[i])),
                    _fmt(float(ctx.pitch[i])),
                    _fmt(float(ctx.yaw[i])),
                    _fmt(float(ctx.tilt[i])),
                    _fmt(float(ctx.v_h[i, 0])),
                    _fmt(float(ctx.v_h[i, 1])),
                    _fmt(float(ctx.wz[i])),
                    _fmt(float(ctx.cmd[i, 0])),
                    _fmt(float(ctx.cmd[i, 1])),
                    _fmt(float(ctx.cmd[i, 2])),
                    _fmt(float(ctx.cmd[i, 3])),
                    _fmt(float(ctx.dist[i])),
                ]
                if js_count > 0:
                    row_vals.extend(_fmt(float(x)) for x in q_al[i])
                    row_vals.extend(_fmt(float(x)) for x in dq_al[i])
                    row_vals.extend(_fmt(float(x)) for x in tau_al[i])
                if cmd_count > 0:
                    row_vals.extend(_fmt(float(x)) for x in qc_al[i])
                w.writerow(row_vals)

    # Events: write companion *_events.csv ONLY if non-empty (remove stale file if empty)
    settle = float(profile.get("settle", 0.0))
    events_list: list[dict[str, Any]] = []
    for push in pushes:
        ts = settle + float(push["at"])
        te = ts + float(push["duration"])
        events_list.append({"kind": "push", "t_start": ts, "t_end": te, "detail": str(push.get("dir", ""))})
    if ctx is not None and ctx.fell and math.isfinite(ctx.t_fall):
        events_list.append({"kind": "fall", "t_start": float(ctx.t_fall), "t_end": float(ctx.t_fall), "detail": ctx.fell_cause})

    events_path = trace_path.parent / f"{trace_path.name.removesuffix('.csv.gz')}_events.csv"
    if events_list:
        with events_path.open("w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["kind", "t_start", "t_end", "detail"])
            for ev in events_list:
                w.writerow([ev["kind"], _fmt(float(ev["t_start"])), _fmt(float(ev["t_end"])), ev["detail"]])
    elif events_path.exists():
        events_path.unlink()

    dump_json(
        meta_path,
        {
            "profile": profile,
            "pushes": pushes,
            "timing": timing,
            "cmd_timing": cmd_timing,
            "rtf": rtf,
            "duration": duration,
            "frame_rate": frame_rate,
            "scene_cfg": scene_cfg,
            "js_names": js_labels,
            "cmd_names": cmd_labels,
            "drive_specs": drive_specs,
            "events": events_list,
        },
    )


def read_trial_trace(trace_path: Path, meta_path: Path | None = None) -> dict[str, Any]:
    """
    Loads a merged <controller>__s<seed>.csv.gz time-series file and its optional meta JSON and events.
    Requires no ROS or Newton imports.
    """
    df = pd.read_csv(trace_path) if trace_path.is_file() else pd.DataFrame()
    meta = json.loads(meta_path.read_text()) if meta_path is not None and meta_path.is_file() else {}
    events_path = trace_path.parent / f"{trace_path.name.removesuffix('.csv.gz')}_events.csv"
    if events_path.is_file():
        events = pd.read_csv(events_path)
    elif meta.get("events"):
        events = pd.DataFrame(meta["events"])
    else:
        events = pd.DataFrame(columns=["kind", "t_start", "t_end", "detail"])
    return {"df": df, "meta": meta, "events": events}


def trace_df_to_js_rows(df: pd.DataFrame) -> tuple[list[tuple[float, np.ndarray, np.ndarray, np.ndarray]], list[str]]:
    """
    Extracts (t, q, dq, tau) rows and joint names from a merged trial DataFrame for lossless --reanalyze.
    """
    if df.empty or "t" not in df.columns:
        return [], []
    tau_cols = [c for c in df.columns if c.startswith("tau_")]
    if not tau_cols:
        return [], []
    names = [c.removeprefix("tau_") for c in tau_cols]
    ts = df["t"].to_numpy(dtype=float)
    taus = df[tau_cols].to_numpy(dtype=float)
    qs = df[[f"q_{n}" for n in names]].to_numpy(dtype=float) if all(f"q_{n}" in df.columns for n in names) else np.zeros_like(taus)
    dqs = df[[f"dq_{n}" for n in names]].to_numpy(dtype=float) if all(f"dq_{n}" in df.columns for n in names) else np.zeros_like(taus)
    rows = [(float(ts[i]), qs[i], dqs[i], taus[i]) for i in range(len(ts))]
    return rows, names
