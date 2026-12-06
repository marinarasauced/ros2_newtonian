
from __future__ import annotations

from typing import TYPE_CHECKING, Any

import collections
import csv
import datetime
import hashlib
import json
import math
import os
import platform
import socket
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from newtonian_benchmarks.modules import metrics
from newtonian_benchmarks.modules.config import (
    apply_robot,
    collect_binaries,
    collect_config_files,
    collect_workspace_packages,
    defaults,
    load_yaml,
    resolved_controller_cmds,
    scene,
    snapshot_configs,
)
from newtonian_benchmarks.modules.runner.session import Session
from newtonian_benchmarks.modules.scene import scene_key, write_scene
from newtonian_benchmarks.modules.sweep import expand_run, flat_params
from newtonian_benchmarks.modules.traces import dump_json, read_trial_trace, sanitize_json, trace_df_to_js_rows

if TYPE_CHECKING:
    from newtonian_benchmarks.node import BenchmarkNode


HEALTH_COLUMNS = (
    "label", "suite", "scenario", "controller", "seed", "rt_ok",
    "cmd_rate_hz", "cmd_rate_ratio", "cmd_gap_max", "cmd_gap_p99", "cmd_missed_frac",
    "sim_rtf", "sim_rtf_max", "rtf_used", "sim_overrun_frac",
    "sim_step_ms_p50", "sim_step_ms_p99", "sim_step_ms_max", "clock_jumps",
)

TRIAL_ID_COLS = ("label", "suite", "scenario", "controller", "seed", "category")
TRIAL_VERDICT_COLS = ("status", "pass", "failure_mode", "failure_flags", "warnings", "fell", "health_ok")
TRIAL_KEY_METRIC_COLS = (
    "speed_ratio", "vx_osc", "heading_err_max", "drift_max",
    "rp_rel_rms", "height_rel_min",
    "torque_peak_frac", "torque_peak_frac_hip_thigh", "torque_peak_frac_calf",
    "saturation_frac", "saturation_frac_hip_thigh", "saturation_frac_calf", "saturated_groups",
    "distance",
)
TRIAL_PUSH_COLS = ("pushes", "recovered", "recovery_time", "peak_tilt_push", "peak_vel_dev_push")
TRIAL_DIAG_COLS = (
    "rmse_ss_vx", "rmse_ss_vy", "rmse_ss_wz",
    "roll_rms", "pitch_rms", "rp_exceed_frac",
    "effort_max", "mech_power", "duration_run", "stall_time", "wall_s", "trace_file",
)


def format_duration(seconds: float) -> str:
    seconds = int(round(seconds))
    hours, rest = divmod(seconds, 3600)
    minutes, seconds = divmod(rest, 60)
    if hours:
        return f"{hours} h {minutes:02d} min"
    if minutes:
        return f"{minutes} min {seconds:02d} s"
    return f"{seconds} s"


def speed(row: dict[str, Any]) -> str:
    sim, target, ratio = row.get("sim_rtf"), row.get("rtf_used"), row.get("cmd_rate_ratio")
    if not isinstance(sim, (int, float)) or not isinstance(target, (int, float)) or not np.isfinite(sim):
        return "no timing"
    limit = "simulator below target" if sim < 0.97 * target else "controller below its rate" if isinstance(ratio, (int, float)) and ratio < 0.9 else "both at target"
    maximum = row.get("sim_rtf_max")
    text = f"sim {sim:.2f}x of {target:.2f}x" + (f" (max about {maximum:.1f}x)" if isinstance(maximum, (int, float)) else "")
    if isinstance(ratio, (int, float)) and isinstance(row.get("cmd_rate_hz"), (int, float)):
        text += f", controller {row['cmd_rate_hz']:.0f} Hz ({100.0 * ratio:.0f} % of expected)"
    return f"{text} : {limit}"


def _clean_cell(val: Any) -> Any:
    if val is None:
        return ""
    if isinstance(val, (float, np.floating)):
        v = float(val)
        if not math.isfinite(v):
            return ""
        return round(v, 6)
    if isinstance(val, (np.integer,)):
        return int(val)
    if isinstance(val, (np.bool_,)):
        return bool(val)
    return val


def _collect_host_info() -> dict[str, Any]:
    versions: dict[str, str] = {"python": sys.version.split()[0], "numpy": np.__version__}
    device_info: dict[str, Any] = {}
    for mod_name in ("warp", "newton"):
        try:
            mod = __import__(mod_name)
            versions[mod_name] = str(getattr(mod, "__version__", "unknown"))
        except Exception:
            pass
    try:
        import warp as wp
        dev = wp.get_device()
        device_info = {"alias": str(dev.alias), "name": str(dev.name), "arch": int(getattr(dev, "arch", 0)), "is_cuda": bool(dev.is_cuda)}
    except Exception:
        pass
    return {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "host": socket.gethostname(),
        "platform": platform.platform(),
        "cpu": platform.processor() or platform.machine(),
        "device": device_info,
        "versions": versions,
    }


def _dedupe_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: dict[tuple[str, str], dict[str, Any]] = {}
    for r in rows:
        seen[(str(r.get("controller", "")), str(r["id"]))] = r
    return list(seen.values())


def _split_params(rows: list[dict[str, Any]]) -> tuple[list[str], list[str], dict[str, Any]]:
    """
    Splits param_* columns into:
      - trial_varied: param_* that vary across trials (excluding empty/redundant terrain sub-cols when param_terrain varies)
      - scenario_varied: param_* that vary across scenarios (excludes seed-coupled param_terrain_seed)
      - constants: dict of constant non-empty param_* values (stored in meta/run.json)
    """
    param_cols = sorted({k for r in rows for k in r if k.startswith("param_")})
    trial_varied: list[str] = []
    constants: dict[str, Any] = {}

    for col in param_cols:
        vals = [r.get(col, "") for r in rows]
        non_empty = [v for v in vals if v != "" and v is not None and not (isinstance(v, float) and not math.isfinite(v))]
        if not non_empty:
            continue
        uniq = list(dict.fromkeys(non_empty))
        if len(uniq) > 1 or len(non_empty) < len(rows):
            trial_varied.append(col)
        else:
            constants[col] = _clean_cell(uniq[0])

    if "param_terrain" in trial_varied:
        for sub in ("param_terrain_kind", "param_terrain_preset"):
            if sub in trial_varied:
                trial_varied.remove(sub)

    # Scenario-level varied params (exclude param_terrain_seed which is per-seed and summarized by n_terrains)
    scenario_varied = [c for c in trial_varied if c != "param_terrain_seed"]
    return trial_varied, scenario_varied, constants


def _mode_counts(sub: pd.DataFrame) -> dict[str, int]:
    """
    Counts specific failure modes across trials in 'sub' (checking failure_flags so compound modes are counted).
    """
    def _has(flag_set: set[str], *keys: str) -> bool:
        return any(k in flag_set for k in keys)

    counts = {"n_stall": 0, "n_fell": 0, "n_heading": 0, "n_drift": 0, "n_saturation": 0}
    for _, r in sub.iterrows():
        raw_flags = str(r.get("failure_flags", "") or "")
        primary = str(r.get("failure_mode", "") or "")
        fset = {x.strip() for x in raw_flags.split(",") if x.strip()}
        if primary:
            fset.add(primary)
        if _has(fset, "stall"):
            counts["n_stall"] += 1
        if bool(r.get("fell", False)) or _has(fset, "fell", "fell_tilt", "fell_height"):
            counts["n_fell"] += 1
        if _has(fset, "heading"):
            counts["n_heading"] += 1
        if _has(fset, "drift"):
            counts["n_drift"] += 1
        if _has(fset, "saturation"):
            counts["n_saturation"] += 1
    return counts


def _summarize_group(
    suite: str,
    scenario: str,
    controller: str,
    sub: pd.DataFrame,
    scenario_params: list[str],
    has_pushes: bool,
) -> dict[str, Any]:
    """
    Aggregates one (suite, scenario, controller) slice over seeds using mean and worst (never median/IQR).
    """
    n_trials = int(len(sub))
    n_seeds = int(sub["seed"].nunique(dropna=True)) if "seed" in sub else n_trials

    # Distinct terrains: (param_terrain, param_terrain_seed)
    t_keys = set()
    for _, r in sub.iterrows():
        t_keys.add((str(r.get("param_terrain", "")), str(r.get("param_terrain_seed", ""))))
    n_terrains = max(len(t_keys), 1)

    pass_bool = sub["pass"].astype(bool)
    passed = int(pass_bool.sum())
    pass_rate = passed / n_trials if n_trials else 0.0

    # Most common failure mode among failed trials
    failed_modes = [str(x) for x in sub.loc[~pass_bool, "failure_mode"].fillna("").astype(str) if x] if "failure_mode" in sub else []
    top_mode = collections.Counter(failed_modes).most_common(1)[0][0] if failed_modes else ""

    mc = _mode_counts(sub)

    def _num(col: str) -> pd.Series:
        return pd.to_numeric(sub[col], errors="coerce").dropna() if col in sub else pd.Series(dtype=float)

    sr = _num("speed_ratio")
    v_osc = _num("vx_osc")
    herr = _num("heading_err_max")
    drift = _num("drift_max")
    rp_rms = _num("rp_rel_rms")
    h_min = _num("height_rel_min")
    tq_pk = _num("torque_peak_frac")
    sat = _num("saturation_frac")

    category = str(sub["category"].iloc[0]) if "category" in sub and len(sub) else "locomotion"
    health_ok = bool(sub["health_ok"].astype(bool).all()) if "health_ok" in sub and len(sub) else True

    row: dict[str, Any] = {
        "suite": suite,
        "scenario": scenario,
        "controller": controller,
    }
    for pcol in scenario_params:
        row[pcol] = _clean_cell(sub[pcol].iloc[0]) if pcol in sub and len(sub) else ""

    row.update({
        "n_trials": n_trials,
        "n_seeds": n_seeds,
        "n_terrains": n_terrains,
        "passed": passed,
        "pass_rate": _clean_cell(pass_rate),
        "failure_mode": top_mode,
        "n_stall": mc["n_stall"],
        "n_fell": mc["n_fell"],
        "n_heading": mc["n_heading"],
        "n_drift": mc["n_drift"],
        "n_saturation": mc["n_saturation"],
        "speed_ratio_mean": _clean_cell(float(sr.mean())) if len(sr) else "",
        "speed_ratio_worst": _clean_cell(float(sr.min())) if len(sr) else "",
        "vx_osc_mean": _clean_cell(float(v_osc.mean())) if len(v_osc) else "",
        "heading_err_max": _clean_cell(float(herr.max())) if len(herr) else "",
        "drift_max": _clean_cell(float(drift.max())) if len(drift) else "",
        "rp_rel_rms_mean": _clean_cell(float(rp_rms.mean())) if len(rp_rms) else "",
        "height_rel_min": _clean_cell(float(h_min.min())) if len(h_min) else "",
        "torque_peak_frac_max": _clean_cell(float(tq_pk.max())) if len(tq_pk) else "",
        "saturation_frac_mean": _clean_cell(float(sat.mean())) if len(sat) else "",
    })

    if has_pushes:
        pushed = sub[pd.to_numeric(sub["pushes"], errors="coerce").fillna(0) > 0] if "pushes" in sub else sub.iloc[0:0]
        rec_k = int(pushed["recovered"].astype(bool).sum()) if len(pushed) and "recovered" in pushed else 0
        rec_t = pd.to_numeric(pushed["recovery_time"], errors="coerce").dropna() if len(pushed) and "recovery_time" in pushed else pd.Series(dtype=float)
        row["recovered"] = rec_k if len(pushed) else ""
        row["recovery_time_worst"] = _clean_cell(float(rec_t.max())) if len(rec_t) else ""

    row["category"] = category
    row["rank"] = ""
    row["speed_ratio_delta"] = ""
    row["pass_rate_vs_ref"] = ""
    row["health_ok"] = health_ok
    return row


def create_run_dir(root: Path) -> Path:
    """
    Creates an Isaac-Lab-style timestamped run directory '<root>/YYYY-MM-DD_HH-MM-SS/'
    and updates the relative '<root>/latest' symlink to point at it.
    """
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    while True:
        folder_name = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        run_dir = root / folder_name
        try:
            run_dir.mkdir(parents=True, exist_ok=False)
            break
        except FileExistsError:
            time.sleep(0.25)

    latest = root / "latest"
    try:
        if latest.is_symlink() or latest.is_file():
            latest.unlink()
        if not latest.exists():
            latest.symlink_to(folder_name)
    except OSError:
        pass
    return run_dir


def resolve_run_dir(path: Path) -> Path:
    """
    Resolves an existing run directory: accepts a direct run folder (with meta/run.json or trials.csv),
    a symlink such as 'results/latest', or a parent root folder containing a 'latest' symlink.
    """
    p = Path(path)
    if (p / "meta" / "run.json").is_file() or (p / "run.json").is_file() or (p / "trials.csv").is_file():
        return p.resolve()
    latest = p / "latest"
    if latest.is_dir():
        return latest.resolve()
    return p


class BenchmarkRunner:
    """
    Runs benchmark trials and writes overview.png, summary.csv, trials.csv, figures/, scenarios/, and meta/.
    """

    def __init__(
        self,
        config: dict[str, Any],
        controllers: list[dict[str, Any]],
        limits: dict[str, list[float]] | None,
        profile: dict[str, Any],
        out: Path,
        domain: int,
        seeds: list[int] | None = None,
        terrains: list[Any] | None = None,
        resume: bool = False,
        video_mode: str = "auto",
        plot: bool = True,
        reference_controller: str | None = None,
    ) -> None:
        self.config = config
        self.suite = defaults(run=config)
        self.controllers = controllers
        self.limits = limits
        self.profile = profile
        self.out = Path(out)
        self.domain = int(domain)
        self.seeds_override = seeds
        self.terrain_override = terrains
        self.resume = resume
        self.video_mode = video_mode
        self.plot = plot
        self.reference_controller = reference_controller or (str(controllers[0]["name"]) if controllers else "")

    @classmethod
    def from_yaml(
        cls,
        path: str,
        out: Path,
        domain: int = 60,
        rtf: float | str | None = None,
        only_controllers: list[str] | None = None,
        seeds: list[int] | None = None,
        terrains: list[Any] | None = None,
        resume: bool = False,
        video_mode: str | None = None,
        plot: bool | None = None,
    ) -> BenchmarkRunner:
        run = load_yaml(path_or_name=path)
        profile = run.pop("robot", None)
        controllers = run.pop("controllers", None)
        single = run.pop("controller", None)
        yaml_video = run.pop("video", "auto")
        yaml_plot = run.pop("plot", True)
        ref_ctl = run.pop("reference_controller", None)

        if controllers is None and single is not None:
            controllers = [single]
        if not isinstance(profile, dict) or not isinstance(controllers, list) or not controllers or not all(isinstance(c, dict) and "name" in c for c in controllers):
            raise ValueError(f"{run['_path']} needs a 'robot' block and a 'controllers' list (or one 'controller' block) with a name for each")

        names = [c["name"] for c in controllers]
        if len(set(names)) != len(names):
            raise ValueError(f"controller names must be different : {names}")

        limits = run.pop("limits", None) or controllers[0].get("limits")

        if only_controllers:
            missing = [n for n in only_controllers if n not in names]
            if missing:
                raise ValueError(f"no controller named {missing} in {run['_path']} : {names}")
            controllers = [c for c in controllers if c["name"] in only_controllers]

        if rtf is not None:
            run["rtf"] = rtf

        if video_mode is None:
            if isinstance(yaml_video, bool):
                resolved_vmode = "auto" if yaml_video else "none"
            else:
                resolved_vmode = str(yaml_video)
        else:
            resolved_vmode = str(video_mode)

        if ref_ctl and ref_ctl not in [c["name"] for c in controllers]:
            ref_ctl = controllers[0]["name"]

        return cls(
            config=apply_robot(run=run, profile=profile),
            controllers=controllers,
            limits=limits,
            profile=profile,
            out=out,
            domain=domain,
            seeds=seeds,
            terrains=terrains,
            resume=resume,
            video_mode=resolved_vmode,
            plot=bool(yaml_plot) if plot is None else bool(plot),
            reference_controller=str(ref_ctl) if ref_ctl else str(controllers[0]["name"]),
        )

    def _config_bundle(self) -> tuple[list[dict[str, Any]], dict[str, Any], list[dict[str, Any]]]:
        cfg_files = collect_config_files(
            config_path=self.config.get("_path"),
            profile=self.profile,
            controllers=self.controllers,
        )
        resolved_cmds = resolved_controller_cmds(controllers=self.controllers)
        binaries = collect_binaries(controllers=self.controllers)
        return cfg_files, resolved_cmds, binaries

    def config_hash(
        self,
        trials: list[dict[str, Any]],
        cfg_files: list[dict[str, Any]] | None = None,
        resolved_cmds: dict[str, Any] | None = None,
        binaries: list[dict[str, Any]] | None = None,
    ) -> str:
        if cfg_files is None or resolved_cmds is None or binaries is None:
            cfg_files, resolved_cmds, binaries = self._config_bundle()
        payload = {
            "scene": scene(profile=self.profile),
            "controllers": self.controllers,
            "resolved_cmds": resolved_cmds,
            "config_files": {e["role"]: e["sha256"] for e in cfg_files},
            "binaries": {b["role"]: b["sha256"] for b in binaries},
            "limits": self.limits,
            "trials": [(t["suite"], t["id"], t["seed"], t["params"]) for t in trials],
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()[:16]

    def trials(self, only: list[str] | None = None, limit: int | None = None) -> list[dict[str, Any]]:
        trials = expand_run(
            run=self.config,
            limits=self.limits,
            only=only,
            seeds_override=self.seeds_override,
            terrain_override=self.terrain_override,
        )
        return trials[:limit] if limit else trials

    def run(self, node: BenchmarkNode, only: list[str] | None = None, limit: int | None = None) -> None:
        trials = self.trials(only=only, limit=limit)
        cfg_files, resolved_cmds, binaries = self._config_bundle()
        cfg_hash = self.config_hash(trials=trials, cfg_files=cfg_files, resolved_cmds=resolved_cmds, binaries=binaries)

        completed: set[tuple[str, str]] = set()
        if self.resume:
            self.out = resolve_run_dir(self.out)
            run_json = self.out / "meta" / "run.json"
            if not run_json.exists():
                raise FileNotFoundError(f"cannot --resume {self.out}: missing {run_json}")
            prev = json.loads(run_json.read_text())
            prev_hash = prev.get("config_hash")
            if prev_hash and prev_hash != cfg_hash:
                prev_map = {e["role"]: e["sha256"] for e in prev.get("config_files", [])}
                curr_map = {e["role"]: e["sha256"] for e in cfg_files}
                changed = sorted({k for k in set(prev_map) | set(curr_map) if prev_map.get(k) != curr_map.get(k)})
                prev_bin = {b["role"]: b["sha256"] for b in prev.get("binaries", [])}
                curr_bin = {b["role"]: b["sha256"] for b in binaries}
                changed += sorted({f"bin:{k}" for k in set(prev_bin) | set(curr_bin) if prev_bin.get(k) != curr_bin.get(k)})
                detail = f" (changed: {', '.join(changed)})" if changed else ""
                raise RuntimeError(f"cannot --resume {self.out}: resolved config hash changed ({prev_hash} != {cfg_hash}){detail}")
            for r in self._read_rows(out=self.out):
                if r.get("status") == "ok":
                    completed.add((str(r.get("controller", "")), str(r["id"])))
            node.get_logger().info(f"resuming {self.out}: skipping {len(completed)} already-ok trials")
        else:
            self.out = create_run_dir(root=self.out)
            node.get_logger().info(f"run output directory: {self.out}")

        self.write_run_json(trials=trials, config_hash=cfg_hash, cfg_files=cfg_files, resolved_cmds=resolved_cmds, binaries=binaries)

        t0 = time.monotonic()
        self._execute(node=node, trials=trials, completed=completed)
        rows, const_params = self.write_tables(out=self.out, ref_controller=self.reference_controller)
        # Update meta/run.json with constant_params so nothing is lost when omitted from CSVs
        self._update_run_json_constants(const_params=const_params)

        node.get_logger().info(
            f"{len(rows)} trials in {format_duration(seconds=time.monotonic() - t0)}, "
            f"{sum(1 for r in rows if r.get('pass'))} passed -> {self.out}/trials.csv & summary.csv"
        )

        if self.video_mode != "none":
            t_vid = time.monotonic()
            try:
                from newtonian_benchmarks.modules.video import render_compare_videos

                mp4s = render_compare_videos(out=self.out, mode=self.video_mode)
                if mp4s:
                    node.get_logger().info(f"rendered {len(mp4s)} compare video(s) in {format_duration(seconds=time.monotonic() - t_vid)}")
            except Exception as e:
                node.get_logger().warning(f"video rendering skipped: {e}")

        if self.plot:
            t_plt = time.monotonic()
            try:
                from newtonian_benchmarks.plots import generate_plots

                imgs = generate_plots(dirs=[self.out])
                if imgs:
                    node.get_logger().info(f"wrote {len(imgs)} plot(s) in {format_duration(seconds=time.monotonic() - t_plt)}")
            except Exception as e:
                node.get_logger().warning(f"plot generation skipped: {e}")

    def write_run_json(
        self,
        trials: list[dict[str, Any]],
        config_hash: str,
        cfg_files: list[dict[str, Any]] | None = None,
        resolved_cmds: dict[str, Any] | None = None,
        binaries: list[dict[str, Any]] | None = None,
    ) -> None:
        (self.out / "meta").mkdir(parents=True, exist_ok=True)
        if cfg_files is None or resolved_cmds is None or binaries is None:
            cfg_files, resolved_cmds, binaries = self._config_bundle()
        if not self.resume or not (self.out / "meta" / "config").is_dir():
            snapshot_configs(entries=cfg_files, out=self.out)
        suites = sorted({t["suite"] for t in trials})
        ws_info = collect_workspace_packages(controllers=self.controllers)
        saved = {
            **_collect_host_info(),
            "run_dir": str(self.out.resolve()),
            "workspace": ws_info,
            "config_hash": config_hash,
            "config_files": cfg_files,
            "binaries": binaries,
            "resolved_cmds": resolved_cmds,
            "reference_controller": self.reference_controller,
            "ranking_rule": "Rank locomotion rows with passed > 0 by (-pass_rate, |speed_ratio_mean - 1.0|, torque_peak_frac_max); blank for stance or 0 passed.",
            "robot": self.profile.get("name"),
            "namespace": self.profile.get("namespace", ""),
            "suites": suites,
            "trials": len(trials),
            "controllers": self.controllers,
            "limits": self.limits,
            "seeds_override": self.seeds_override,
            "terrain_override": self.terrain_override,
            "constant_params": {},
            "suite": self.suite,
            "run": self.config,
        }
        dump_json(self.out / "meta" / "run.json", saved)

    def _update_run_json_constants(self, const_params: dict[str, Any]) -> None:
        p = self.out / "meta" / "run.json"
        if p.is_file():
            data = json.loads(p.read_text())
            data["constant_params"] = const_params
            dump_json(p, data)

    @staticmethod
    def write_tables(
        out: Path,
        rows: list[dict[str, Any]] | None = None,
        ref_controller: str | None = None,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """
        Writes:
          - trials.csv  (clean column order, varied params only, includes 'label')
          - summary.csv (one row per (suite, scenario, controller), mean & worst over seeds, rank & vs_ref)
          - meta/health.csv (real-time health diagnostics per trial)
        Returns (deduped_rows, constant_params).
        """
        if rows is None:
            rows = _dedupe_rows(BenchmarkRunner._read_rows(out=out))

        trial_varied, scenario_varied, const_params = _split_params(rows)
        has_pushes = any(float(r.get("pushes", 0) or 0) > 0 for r in rows)

        # 1. trials.csv
        present = {k for r in rows for k in r}
        t_fields = (
            [c for c in TRIAL_ID_COLS if c in present]
            + trial_varied
            + [c for c in TRIAL_VERDICT_COLS if c in present]
            + [c for c in TRIAL_KEY_METRIC_COLS if c in present]
            + ([c for c in TRIAL_PUSH_COLS if c in present] if has_pushes else [])
            + [c for c in TRIAL_DIAG_COLS if c in present]
        )
        with (out / "trials.csv").open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=t_fields, extrasaction="ignore")
            w.writeheader()
            for r in rows:
                w.writerow({k: _clean_cell(r.get(k, "")) for k in t_fields})

        # 2. meta/health.csv
        (out / "meta").mkdir(parents=True, exist_ok=True)
        h_fields = [c for c in HEALTH_COLUMNS if c in present or c in ("label", "suite", "scenario", "controller", "seed", "rt_ok")]
        with (out / "meta" / "health.csv").open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=h_fields, extrasaction="ignore")
            w.writeheader()
            for r in rows:
                w.writerow({k: _clean_cell(r.get(k, "")) for k in h_fields})

        # 3. summary.csv : one row per (suite, scenario, controller) — no pooled "all" row!
        df = pd.DataFrame(rows)
        summary_rows: list[dict[str, Any]] = []
        if not df.empty:
            ref = ref_controller or str(df["controller"].iloc[0])
            # Preserve suite -> scenario -> controller order
            scen_groups: list[tuple[str, str]] = list(dict.fromkeys(zip(df["suite"].astype(str), df["scenario"].astype(str))))
            ctls_order = list(dict.fromkeys(df["controller"].astype(str)))

            for st, sc in scen_groups:
                sub_sc = df[(df["suite"].astype(str) == st) & (df["scenario"].astype(str) == sc)]
                grp_rows: list[dict[str, Any]] = []
                for ctl in ctls_order:
                    sub_c = sub_sc[sub_sc["controller"].astype(str) == ctl]
                    if sub_c.empty:
                        continue
                    grp_rows.append(_summarize_group(suite=st, scenario=sc, controller=ctl, sub=sub_c, scenario_params=scenario_varied, has_pushes=has_pushes))

                # Comparison columns: rank only locomotion controllers with passed > 0; leave stance & stalled-ref deltas blank
                ref_row = next((r for r in grp_rows if r["controller"] == ref), grp_rows[0] if grp_rows else None)
                ref_stalled = bool(ref_row and (ref_row.get("failure_mode") == "stall" or (ref_row["speed_ratio_mean"] != "" and float(ref_row["speed_ratio_mean"]) < metrics.DEFAULTS["stall_ratio"])))
                ref_sr = float(ref_row["speed_ratio_mean"]) if ref_row and not ref_stalled and ref_row["speed_ratio_mean"] != "" else None
                ref_pr = float(ref_row["pass_rate"]) if ref_row and ref_row["pass_rate"] != "" else None

                passing_loco = [r for r in grp_rows if r["category"] != "stance" and int(r["passed"]) > 0]
                if passing_loco:
                    def _rank_key(r: dict[str, Any]) -> tuple[float, float, float]:
                        pr = float(r["pass_rate"]) if r["pass_rate"] != "" else 0.0
                        sr = float(r["speed_ratio_mean"]) if r["speed_ratio_mean"] != "" else 0.0
                        tq = float(r["torque_peak_frac_max"]) if r["torque_peak_frac_max"] != "" else 999.0
                        return (-pr, abs(sr - 1.0), tq)

                    ranked = sorted(passing_loco, key=_rank_key)
                    for idx, r in enumerate(ranked, start=1):
                        r["rank"] = idx

                for r in grp_rows:
                    if r["category"] == "stance":
                        continue
                    if ref_pr is not None and r["pass_rate"] != "":
                        r["pass_rate_vs_ref"] = _clean_cell(float(r["pass_rate"]) - ref_pr)
                    if ref_sr is not None and r["speed_ratio_mean"] != "":
                        r["speed_ratio_delta"] = _clean_cell(float(r["speed_ratio_mean"]) - ref_sr)

                summary_rows.extend(grp_rows)

        if summary_rows:
            s_fields = list(summary_rows[0].keys())
            with (out / "summary.csv").open("w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=s_fields)
                w.writeheader()
                w.writerows(summary_rows)

        return rows, const_params

    @staticmethod
    def reanalyze(out: Path) -> None:
        """
        Recomputes all metrics, trials.csv, summary.csv, and meta/health.csv from merged scenario CSV.gz files.
        """
        out = resolve_run_dir(out)
        run_json_path = out / "meta" / "run.json"
        saved = json.loads(run_json_path.read_text())
        controllers = {c["name"]: c for c in saved["controllers"]}
        first = next(iter(controllers))
        suite = saved["suite"]
        ref_ctl = saved.get("reference_controller", first)
        trials = {
            t["id"]: t
            for t in expand_run(
                run=saved.get("run", suite),
                limits=saved.get("limits"),
                seeds_override=saved.get("seeds_override"),
                terrain_override=saved.get("terrain_override"),
            )
        }

        rows = []
        for row in _dedupe_rows(BenchmarkRunner._read_rows(out=out)):
            tid = str(row["id"])
            ctl_name = str(row.get("controller", first))
            ctl = controllers.get(ctl_name, controllers[first])
            trace_rel = str(row.get("trace_file") or "")
            meta_rel = str(row.get("meta_file") or "")
            trace_path = out / trace_rel if trace_rel else None
            meta_path = out / meta_rel if meta_rel else None

            if trace_path is None or not trace_path.is_file() or tid not in trials:
                rows.append(row)
                continue

            tr = read_trial_trace(trace_path=trace_path, meta_path=meta_path)
            meta = tr["meta"]
            cfg = trials[tid].get("cfg", suite)
            profile = meta["profile"]
            pushes = meta.get("pushes", [])
            timing = meta.get("timing", {})
            cmd_timing = meta.get("cmd_timing", {})
            drive_specs = meta.get("drive_specs", [])
            rtf = float(meta.get("rtf", 1.0))
            duration = float(meta.get("duration", 8.0))
            frame_rate = meta.get("frame_rate")

            js_rows, js_names = trace_df_to_js_rows(tr["df"])
            thresholds = {**cfg.get("thresholds", {}), "cmd_period": 1.0 / float(ctl["rate_hz"]) if ctl.get("rate_hz") else None}

            m, _ = metrics.evaluate_trial(
                odom=None,
                trace_df=tr["df"],
                js=js_rows,
                js_names=js_names,
                drive_specs=drive_specs,
                cmd_rx=np.zeros((0, 2), dtype=float),
                cmd_timing_saved=cmd_timing,
                profile=profile,
                duration=duration,
                pushes=pushes,
                timing=timing,
                rtf=rtf,
                thresholds=thresholds,
                rule=cfg.get("pass", {}),
                status=str(row.get("status", "ok")),
                frame_rate=frame_rate,
            )

            for k in ("wall_s", "clock_jumps", "sim_rtf_max", "trace_file", "meta_file"):
                if k in row and k not in m:
                    m[k] = row[k]

            keep = {k: v for k, v in row.items() if k.startswith("param_") or k in ("id", "label", "suite", "scenario", "scenario_key", "seed", "controller")}
            rows.append(keep | m)

        _, const_params = BenchmarkRunner.write_tables(out=out, rows=rows, ref_controller=ref_ctl)
        saved["constant_params"] = const_params
        dump_json(run_json_path, saved)
        print(f"reanalyzed {len(rows)} trials, {sum(1 for r in rows if r.get('pass'))} passed -> {out}/trials.csv & summary.csv")

    def _execute(self, node: BenchmarkNode, trials: list[dict[str, Any]], completed: set[tuple[str, str]]) -> list[dict[str, Any]]:
        suite, out = self.suite, self.out
        env = dict(os.environ)
        env["ROS_DOMAIN_ID"] = str(self.domain)
        base = scene(profile=self.profile)

        groups: dict[str, list[dict[str, Any]]] = {}
        for t in trials:
            groups.setdefault(scene_key(params=t["params"], suite=t.get("cfg", suite)), []).append(t)

        logger = node.get_logger()
        pending_total = sum(1 for ctl in self.controllers for t in trials if (ctl["name"], t["id"]) not in completed)
        start = time.monotonic()
        rows: list[dict[str, Any]] = []
        (out / "scenarios").mkdir(parents=True, exist_ok=True)
        (out / "meta" / "logs").mkdir(parents=True, exist_ok=True)
        (out / "meta" / "scenes").mkdir(parents=True, exist_ok=True)
        jsonl_path = out / "meta" / "progress.jsonl"
        mode = "a" if self.resume and jsonl_path.exists() else "w"
        sink = jsonl_path.open(mode)

        def record(t: dict[str, Any], m: dict[str, Any], controller: str) -> None:
            row = self._row(t=t, m=m, controller=controller)
            rows.append(row)
            sink.write(json.dumps(sanitize_json(row), allow_nan=False) + "\n")
            sink.flush()

            elapsed = time.monotonic() - start
            remaining = elapsed / len(rows) * (pending_total - len(rows)) if pending_total else 0.0
            pct = 100 * len(rows) // max(pending_total, 1)
            mode_str = f" mode={row.get('failure_mode')}" if row.get("failure_mode") else ""
            logger.info(
                f"[{len(rows)}/{pending_total}, {pct} %] {row['label']} "
                f"pass={row['pass']}{mode_str} sr={_clean_cell(row.get('speed_ratio'))} "
                f"| {speed(row=row)} "
                f"| elapsed {format_duration(seconds=elapsed)}, remaining about {format_duration(seconds=remaining)}"
            )

        try:
            for gi, (key, items) in enumerate(groups.items()):
                pending_ctls = [ctl for ctl in self.controllers if any((ctl["name"], t["id"]) not in completed for t in items)]
                if not pending_ctls:
                    continue

                cfg = write_scene(base=base, key=key, out=out / "meta" / "scenes" / f"{hashlib.sha1(key.encode()).hexdigest()[:8]}.yaml")
                label = f"scene {gi + 1}/{len(groups)}"

                logger.info(f"{label} : {len(items)} trials, starting the simulator")
                try:
                    session = Session(suite=suite, scene_cfg=cfg, out=out, env=env, node=node, tag=f"g{gi}")
                except Exception as e:
                    logger.error(f"{label} failed : {e}")
                    for ctl in pending_ctls:
                        for t in items:
                            if (ctl["name"], t["id"]) not in completed:
                                record(t=t, m={"status": "scene_failed", "pass": False, "valid": False, "failure_mode": "scene_failed", "health_ok": False, "error": str(e)}, controller=ctl["name"])
                    continue

                try:
                    for ctl in pending_ctls:
                        name = ctl["name"]
                        pending_items = [t for t in items if (name, t["id"]) not in completed]

                        logger.info(f"{label}, controller {name} : starting")
                        try:
                            session.start(ctl=ctl)
                        except Exception as e:
                            logger.error(f"{label}, controller {name} failed : {e}")
                            for t in pending_items:
                                record(t=t, m={"status": "controller_failed", "pass": False, "valid": False, "failure_mode": "controller_failed", "health_ok": False, "error": str(e)}, controller=name)
                            continue

                        for t in pending_items:
                            try:
                                m = session.run(t=t)
                            except Exception as e:
                                m = {"status": "error", "pass": False, "valid": False, "failure_mode": "error", "health_ok": False, "error": f"{type(e).__name__}: {e}"}
                                try:
                                    session.close()
                                    session = Session(suite=suite, scene_cfg=cfg, out=out, env=env, node=node, tag=f"g{gi}r")
                                    session.start(ctl=ctl)
                                except Exception as e2:
                                    m["error"] += f" / restart failed: {e2}"

                            record(t=t, m=m, controller=name)
                finally:
                    session.close()
        finally:
            sink.close()

        return rows

    def _row(self, t: dict[str, Any], m: dict[str, Any], controller: str) -> dict[str, Any]:
        trial_defaults = t.get("cfg", self.suite).get("trial", {})
        params_flat = flat_params(params=t["params"], trial_defaults=trial_defaults, raw_axes=t.get("axes"))
        st = str(t.get("suite", self.suite.get("name", "suite")))
        sc = str(t.get("scenario", t["name"]))
        scen_key = str(t.get("scenario_key") or f"{st}__{sc}")
        seed = int(t["seed"])
        return {
            "id": t["id"],
            "label": f"{scen_key}__{controller}__s{seed}",
            "suite": st,
            "scenario": sc,
            "scenario_key": scen_key,
            "controller": controller,
            "seed": seed,
            **params_flat,
            **m,
        }

    @staticmethod
    def _read_rows(out: Path) -> list[dict[str, Any]]:
        files = sorted((out / "meta").glob("progress*.jsonl")) if (out / "meta").is_dir() else []
        if not files and (out / "logs").is_dir():
            files = sorted((out / "logs").glob("results*.jsonl"))
        return [json.loads(line) for f in files for line in f.read_text().splitlines() if line.strip()]
