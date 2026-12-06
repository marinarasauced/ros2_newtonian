
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import math

import numpy as np

from newtonian.modules.registry import Registry
from newtonian_benchmarks.modules.profiles import Command
from newtonian_benchmarks.modules.scene import TerrainSurface, match_joint_limits


METRICS: Registry = Registry("metric")

# order of the metrics : a metric may read the values of the ones before it
ORDER = ("survival", "tracking", "attitude", "pushes", "power", "controller", "realtime")

DEFAULTS = {
    "fall_tilt": 1.0,            # rad, angle between body z and world z
    "fall_height": 0.10,         # m, base height above local terrain surface
    "rp_limit": 0.35,            # rad, terrain-relative roll and pitch threshold
    "transient": 1.0,            # s after the start of the profile excluded from steady-state metrics
    "gait_window": 0.45,         # s, moving average window (~1 gait cycle) for smoothed speed & vx_osc
    "stall_ratio": 0.40,         # smoothed vx / cmd_vx below this counts as stalled
    "stall_duration": 1.5,       # s continuously below stall_ratio to flag a stall
    "saturation_level": 0.98,    # share of joint effort_limit counted as saturated
    "warn_speed_ratio_low": 0.90,
    "warn_speed_ratio_high": 1.15,
    "warn_saturation_frac": 0.10,
    "warn_overrun_ratio": 0.70,  # fraction of overrun_frac that triggers a health WARN band
    "recover_tilt": 0.10,        # rad above pre-push tilt
    "recover_vel": 0.15,         # m/s above pre-push velocity error (heading frame)
    "recover_wz": 0.30,          # rad/s above pre-push yaw-rate error
    "recover_smooth": 0.3,       # s, moving average window for push recovery
    "recover_hold": 0.5,         # s that recovery condition must hold
    "recover_window": 4.0,       # s after end of push
    "overrun_frac": 0.10,        # max allowed share of late simulator frames
    "gap_limit": 0.10,           # s, longest allowed pause between controller commands
}


def tilt_angle(qx: float | np.ndarray, qy: float | np.ndarray) -> Any:
    """
    Returns the angle (rad) between body z and world z for quaternion components (qx, qy).
    """
    return np.arccos(np.clip(1.0 - 2.0 * (qx * qx + qy * qy), -1.0, 1.0))


def euler(q: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Returns world-frame (roll, pitch, yaw) of quaternions 'q' [x, y, z, w].
    """
    x, y, z, w = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    roll = np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = np.arcsin(np.clip(2 * (w * y - z * x), -1.0, 1.0))
    yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return roll, pitch, yaw


def relative_attitude(q: np.ndarray, normals: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Returns terrain-relative (roll, pitch) of body quaternions 'q' against local unit surface normals 'normals'.
    Reduces identically to world-frame roll/pitch on flat ground where normals == (0, 0, 1).
    """
    x, y, z, w = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    bx = np.stack([1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y + w * z), 2.0 * (x * z - w * y)], axis=1)
    by = np.stack([2.0 * (x * y - w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z + w * x)], axis=1)
    bz = np.stack([2.0 * (x * z + w * y), 2.0 * (y * z - w * x), 1.0 - 2.0 * (x * x + y * y)], axis=1)

    pitch = np.arcsin(np.clip(-np.sum(bx * normals, axis=1), -1.0, 1.0))
    roll = np.arctan2(np.sum(by * normals, axis=1), np.sum(bz * normals, axis=1))
    return roll, pitch


def rotate(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """
    Returns vectors 'v' rotated by quaternions 'q'.
    """
    u = q[:, :3]
    w = q[:, 3:4]
    return v + 2.0 * np.cross(u, np.cross(u, v) + w * v)


def root_mean_square(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x)))) if len(x) else float("nan")


def count_episodes(mask: np.ndarray) -> int:
    return int(np.sum(mask[1:] & ~mask[:-1]) + (1 if len(mask) and mask[0] else 0))


def moving_average(t: np.ndarray, x: np.ndarray, window_s: float) -> np.ndarray:
    """
    Centered moving average of 'x' over 'window_s' seconds using edge-replicated padding.
    """
    if len(t) < 2 or window_s <= 0.0:
        return x.astype(float, copy=True)
    dt = float(np.median(np.diff(t)))
    if not math.isfinite(dt) or dt <= 0.0:
        return x.astype(float, copy=True)
    k = max(1, int(round(window_s / dt)))
    if k <= 1:
        return x.astype(float, copy=True)
    pad_l = k // 2
    pad_r = k - 1 - pad_l
    padded = np.pad(x.astype(float), (pad_l, pad_r), mode="edge")
    return np.convolve(padded, np.ones(k, dtype=float) / k, mode="valid")


def compute_path_distance(pos: np.ndarray, active: np.ndarray) -> np.ndarray:
    """
    Cumulative XY path distance (m), zeroed at the start of the active window (t == settle).
    Single unified distance definition used in CSVs, metrics, and plots.
    """
    if len(pos) < 2:
        return np.zeros(len(pos), dtype=float)
    step = np.hypot(np.diff(pos[:, 0]), np.diff(pos[:, 1]))
    cum = np.concatenate([[0.0], np.cumsum(step)])
    if active.any():
        cum = cum - cum[int(np.argmax(active))]
    return cum


def controller_timing(cmd_rx: np.ndarray, settle: float, t_end: float, period: float | None) -> dict[str, Any]:
    """
    Computes controller command timing statistics shared by MetricController and RTF calibration.
    """
    if len(cmd_rx) <= 10:
        return {"cmd_gap_max": float("inf")}
    ta, ts = cmd_rx[:, 0], cmd_rx[:, 1]
    sel = (ta >= settle) & (ta <= t_end)
    if sel.sum() <= 5:
        return {}
    gaps = np.diff(ta[sel])
    age = (ta - ts)[sel]
    med = float(np.median(gaps)) if len(gaps) else float("nan")
    expected = float(period or med)
    rate_hz = float(1.0 / med) if med and med > 0 else float("nan")
    missed = int(np.sum(gaps > 1.5 * expected + 0.002))
    return {
        "cmd_rate_hz": rate_hz,
        "cmd_gap_max": float(gaps.max()),
        "cmd_gap_p99": float(np.percentile(gaps, 99)),
        "cmd_age_p50": float(np.percentile(age, 50)),
        "cmd_age_p99": float(np.percentile(age, 99)),
        "cmd_missed": missed,
        "cmd_missed_frac": missed / max(len(gaps), 1),
        "cmd_rate_ratio": rate_hz * expected if np.isfinite(rate_hz) else 0.0,
    }


@dataclass
class Context:
    """
    Recorded trial and the signals that the metrics share.
    """
    th: dict[str, Any]
    settle: float
    yaw_hold: bool
    pushes: list[dict[str, Any]]
    js: list
    js_names: list[str]
    drive_specs: list[dict[str, Any]]
    cmd_rx: np.ndarray
    cmd_timing_saved: dict[str, Any]
    timing: dict[str, Any]
    rtf_target: float
    t: np.ndarray
    pos: np.ndarray
    quat: np.ndarray           # world orientation quaternion [x, y, z, w]
    ground_z: np.ndarray       # local terrain elevation under the base
    height_rel: np.ndarray     # base height above local terrain
    roll: np.ndarray           # terrain-relative roll
    pitch: np.ndarray          # terrain-relative pitch
    yaw: np.ndarray            # world yaw
    tilt: np.ndarray           # world tilt (angle from world +z)
    v_h: np.ndarray            # velocity in the heading frame (x, y)
    wz: np.ndarray             # yaw rate, world
    cmd: np.ndarray            # command at each sample : vx, vy, wz, height
    command: Command           # configured command of the trial
    dist: np.ndarray           # cumulative XY path distance zeroed at settle
    fell: bool
    fell_cause: str            # "", "fell_tilt", or "fell_height"
    t_fall: float
    t_end: float               # end of the run : the fall, or the last sample
    active: np.ndarray         # samples after the settle time, up to t_end
    steady: np.ndarray         # active samples after the transient

    @classmethod
    def _build(
        cls,
        t: np.ndarray,
        pos: np.ndarray,
        quat: np.ndarray,
        ground_z: np.ndarray,
        height_rel: np.ndarray,
        roll: np.ndarray,
        pitch: np.ndarray,
        yaw: np.ndarray,
        tilt: np.ndarray,
        v_h: np.ndarray,
        wz: np.ndarray,
        js: list,
        js_names: list[str],
        drive_specs: list[dict[str, Any]],
        cmd_rx: np.ndarray,
        cmd_timing_saved: dict[str, Any],
        profile: dict[str, Any],
        pushes: list[dict[str, Any]],
        timing: dict[str, Any],
        rtf_target: float,
        th: dict[str, Any],
    ) -> Context:
        settle = float(profile.get("settle", 1.0))
        yaw_hold = bool(profile.get("yaw_hold", False))

        fall_t_mask = tilt > th["fall_tilt"]
        fall_h_mask = height_rel < th["fall_height"]
        fall = fall_t_mask | fall_h_mask
        fell = bool(fall.any())
        if fell:
            idx_fall = int(np.argmax(fall))
            t_fall = float(t[idx_fall])
            fell_cause = "fell_tilt" if bool(fall_t_mask[idx_fall]) else "fell_height"
        else:
            t_fall = float("nan")
            fell_cause = ""
        t_end = t_fall if fell else float(t[-1])

        command = Command(p=profile)
        cmd = np.array([command.at(t=float(ti)) for ti in t])
        active = (t >= settle) & (t <= t_end)
        steady = active & (t >= settle + th["transient"])
        dist = compute_path_distance(pos=pos, active=active)

        return cls(
            th=th,
            settle=settle,
            yaw_hold=yaw_hold,
            pushes=pushes,
            js=js,
            js_names=list(js_names),
            drive_specs=list(drive_specs),
            cmd_rx=cmd_rx,
            cmd_timing_saved=dict(cmd_timing_saved),
            timing=timing,
            rtf_target=rtf_target,
            t=t,
            pos=pos,
            quat=quat,
            ground_z=ground_z,
            height_rel=height_rel,
            roll=roll,
            pitch=pitch,
            yaw=yaw,
            tilt=tilt,
            v_h=v_h,
            wz=wz,
            cmd=cmd,
            command=command,
            dist=dist,
            fell=fell,
            fell_cause=fell_cause,
            t_fall=t_fall,
            t_end=t_end,
            active=active,
            steady=steady,
        )

    @classmethod
    def from_trial(
        cls,
        odom: np.ndarray,
        js: list,
        cmd_rx: np.ndarray,
        profile: dict[str, Any],
        pushes: list[dict[str, Any]],
        timing: dict[str, Any],
        rtf_target: float,
        th: dict[str, Any],
        surface: TerrainSurface | None = None,
        js_names: list[str] | None = None,
        drive_specs: list[dict[str, Any]] | None = None,
    ) -> Context:
        surf = surface if surface is not None else TerrainSurface.flat()
        t = odom[:, 0]
        pos, q = odom[:, 1:4], odom[:, 4:8]
        _, _, yaw = euler(q=q)
        tilt = tilt_angle(qx=q[:, 0], qy=q[:, 1])
        ground_z = surf.heights(pos[:, 0], pos[:, 1])
        height_rel = pos[:, 2] - ground_z
        normals = surf.normals(pos[:, 0], pos[:, 1])
        roll, pitch = relative_attitude(q=q, normals=normals)

        v_world = rotate(q=q, v=odom[:, 8:11])
        c, s = np.cos(yaw), np.sin(yaw)
        v_h = np.stack([c * v_world[:, 0] + s * v_world[:, 1], -s * v_world[:, 0] + c * v_world[:, 1]], axis=1)
        wz = rotate(q=q, v=odom[:, 11:14])[:, 2]

        return cls._build(
            t=t, pos=pos, quat=q, ground_z=ground_z, height_rel=height_rel,
            roll=roll, pitch=pitch, yaw=yaw, tilt=tilt, v_h=v_h, wz=wz,
            js=js, js_names=js_names or [], drive_specs=drive_specs or [],
            cmd_rx=cmd_rx, cmd_timing_saved={}, profile=profile, pushes=pushes,
            timing=timing, rtf_target=rtf_target, th=th,
        )

    @classmethod
    def from_trace_df(
        cls,
        df: Any,
        js: list,
        js_names: list[str],
        drive_specs: list[dict[str, Any]],
        cmd_rx: np.ndarray,
        cmd_timing_saved: dict[str, Any],
        profile: dict[str, Any],
        pushes: list[dict[str, Any]],
        timing: dict[str, Any],
        rtf_target: float,
        th: dict[str, Any],
    ) -> Context:
        """
        Rebuilds a Context directly from a merged <controller>__s<seed>.csv.gz DataFrame for lossless --reanalyze.
        """
        t = df["t"].to_numpy(dtype=float)
        pos = df[["x", "y", "z"]].to_numpy(dtype=float)
        if all(c in df.columns for c in ("qx", "qy", "qz", "qw")):
            quat = df[["qx", "qy", "qz", "qw"]].to_numpy(dtype=float)
        else:
            quat = np.tile(np.array([0.0, 0.0, 0.0, 1.0]), (len(t), 1))
        ground_z = df["ground_z"].to_numpy(dtype=float)
        height_rel = df["height_rel"].to_numpy(dtype=float)
        roll = df["roll"].to_numpy(dtype=float)
        pitch = df["pitch"].to_numpy(dtype=float)
        yaw = df["yaw"].to_numpy(dtype=float)
        tilt = df["tilt"].to_numpy(dtype=float)
        v_h = df[["vx_h", "vy_h"]].to_numpy(dtype=float)
        wz = df["wz"].to_numpy(dtype=float)

        return cls._build(
            t=t, pos=pos, quat=quat, ground_z=ground_z, height_rel=height_rel,
            roll=roll, pitch=pitch, yaw=yaw, tilt=tilt, v_h=v_h, wz=wz,
            js=js, js_names=js_names, drive_specs=drive_specs,
            cmd_rx=cmd_rx, cmd_timing_saved=cmd_timing_saved, profile=profile, pushes=pushes,
            timing=timing, rtf_target=rtf_target, th=th,
        )


class Metric:
    """
    Base of the registered metric plugins.
    """

    def __init__(self, name: str, p: dict[str, Any]) -> None:
        self.name = name
        self.p = p

    def evaluate(self, ctx: Context, out: dict[str, Any]) -> None:
        raise NotImplementedError


@METRICS.register("survival")
class MetricSurvival(Metric):
    """
    Fall, cause of fall, time to fall, and active run duration.
    """

    def evaluate(self, ctx: Context, out: dict[str, Any]) -> None:
        out.update({
            "fell": ctx.fell,
            "fell_cause": ctx.fell_cause,
            "time_to_fall": ctx.t_fall - ctx.settle if ctx.fell else float("nan"),
            "duration_run": max(ctx.t_end - ctx.settle, 0.0),
        })


@METRICS.register("tracking")
class MetricTracking(Metric):
    """
    Speed ratio, gait-smoothed velocity oscillation, stall detection, heading error, lateral drift, and unified distance.
    """

    def evaluate(self, ctx: Context, out: dict[str, Any]) -> None:
        a, st = ctx.active, ctx.steady
        cfg_cmd_mag = max(abs(float(v)) for v in ctx.command.target)
        cmd_mag = max(cfg_cmd_mag, float(np.max(np.abs(ctx.cmd[a, :3]))) if a.any() else 0.0)
        category = "stance" if cmd_mag < 1.0e-6 else "locomotion"
        out["category"] = category

        # Diagnostic RMSEs
        for name, est, ref in (("vx", ctx.v_h[:, 0], ctx.cmd[:, 0]), ("vy", ctx.v_h[:, 1], ctx.cmd[:, 1]), ("wz", ctx.wz, ctx.cmd[:, 2])):
            out[f"rmse_{name}"] = root_mean_square(x=(est - ref)[a])
            out[f"rmse_ss_{name}"] = root_mean_square(x=(est - ref)[st])
        out["height_mean"] = float(np.mean(ctx.height_rel[a])) if a.any() else float("nan")
        out["height_std"] = float(np.std(ctx.height_rel[a])) if a.any() else float("nan")
        out["rmse_vel"] = float(np.sqrt(out["rmse_vx"] ** 2 + out["rmse_vy"] ** 2)) if a.any() else float("nan")

        # Unified cumulative XY path distance over the active window
        out["distance"] = float(ctx.dist[a][-1] - ctx.dist[a][0]) if a.sum() > 1 else 0.0

        # Gait-cycle smoothed forward velocity, speed_ratio, vx_osc, and sustained stall detection
        gait_win = float(ctx.th.get("gait_window", DEFAULTS["gait_window"]))
        vx_smooth = moving_average(t=ctx.t, x=ctx.v_h[:, 0], window_s=gait_win)
        err_smooth = moving_average(t=ctx.t, x=ctx.v_h[:, 0] - ctx.cmd[:, 0], window_s=gait_win)

        cmd_vx_ss = float(np.mean(ctx.cmd[st, 0])) if st.any() else 0.0
        if abs(cmd_vx_ss) >= 0.05 and st.any():
            out["speed_ratio"] = float(np.mean(ctx.v_h[st, 0]) / cmd_vx_ss)
        else:
            out["speed_ratio"] = float("nan")

        out["vx_osc"] = float(np.std(err_smooth[st])) if st.sum() > 2 else float("nan")

        # Sustained stall: smoothed vx / cmd_vx < stall_ratio continuously for >= stall_duration
        stall_ratio = float(ctx.th.get("stall_ratio", DEFAULTS["stall_ratio"]))
        stall_dur = float(ctx.th.get("stall_duration", DEFAULTS["stall_duration"]))
        stalled = False
        stall_time = float("nan")
        if abs(cmd_vx_ss) >= 0.05 and st.sum() > 2:
            dt = float(np.median(np.diff(ctx.t)))
            if math.isfinite(dt) and dt > 0.0:
                n_req = max(1, int(round(stall_dur / dt)))
                cmd_vx_arr = ctx.cmd[:, 0]
                nonzero_cmd = np.abs(cmd_vx_arr) >= 0.05
                ratio_arr = np.where(nonzero_cmd, vx_smooth / np.where(nonzero_cmd, cmd_vx_arr, 1.0), 1.0)
                low = st & nonzero_cmd & (ratio_arr < stall_ratio)
                if low.any():
                    run = np.convolve(low.astype(int), np.ones(n_req, dtype=int), mode="full")[: len(low)]
                    hits = np.where(run >= n_req)[0]
                    if len(hits):
                        stalled = True
                        start_idx = max(int(hits[0]) - n_req + 1, 0)
                        stall_time = float(ctx.t[start_idx])
        out["stalled"] = stalled
        out["stall_time"] = stall_time

        # Heading error and lateral drift from commanded line (when yaw_hold is true or straight command)
        cmd_wz_max = float(np.max(np.abs(ctx.cmd[a, 2]))) if a.any() else 0.0
        if a.sum() > 1 and (ctx.yaw_hold or cmd_wz_max < 1.0e-6):
            i0 = int(np.argmax(a))
            yaw_u = np.unwrap(ctx.yaw)
            psi0 = float(yaw_u[i0])
            out["heading_err_max"] = float(np.max(np.abs(yaw_u[a] - psi0)))

            mvx = float(np.mean(ctx.cmd[a, 0]))
            mvy = float(np.mean(ctx.cmd[a, 1]))
            theta_cmd = psi0 + (math.atan2(mvy, mvx) if math.hypot(mvx, mvy) > 1.0e-6 else 0.0)
            dx = ctx.pos[a, 0] - ctx.pos[i0, 0]
            dy = ctx.pos[a, 1] - ctx.pos[i0, 1]
            drift = -dx * math.sin(theta_cmd) + dy * math.cos(theta_cmd)
            out["drift_max"] = float(np.max(np.abs(drift)))
        else:
            out["heading_err_max"] = float("nan")
            out["drift_max"] = float("nan")


@METRICS.register("attitude")
class MetricAttitude(Metric):
    """
    Terrain-relative roll/pitch RMS, minimum height above ground, and attitude threshold exceedances.
    """

    def evaluate(self, ctx: Context, out: dict[str, Any]) -> None:
        a = ctx.active
        out["roll_rms"] = root_mean_square(x=ctx.roll[a])
        out["pitch_rms"] = root_mean_square(x=ctx.pitch[a])
        out["rp_rel_rms"] = float(math.sqrt(0.5 * (out["roll_rms"] ** 2 + out["pitch_rms"] ** 2))) if a.any() else float("nan")
        out["height_rel_min"] = float(np.min(ctx.height_rel[a])) if a.any() else float("nan")
        out["roll_max"] = float(np.max(np.abs(ctx.roll[a]))) if a.any() else float("nan")
        out["pitch_max"] = float(np.max(np.abs(ctx.pitch[a]))) if a.any() else float("nan")
        out["tilt_world_max"] = float(np.max(ctx.tilt[a])) if a.any() else float("nan")
        exceed = a & ((np.abs(ctx.roll) > ctx.th["rp_limit"]) | (np.abs(ctx.pitch) > ctx.th["rp_limit"]))
        out["rp_exceed_frac"] = float(exceed[a].mean()) if a.any() else float("nan")
        out["rp_exceed_events"] = count_episodes(mask=exceed[a]) if a.any() else 0


@METRICS.register("pushes")
class MetricPushes(Metric):
    """
    Peak deviation and recovery after each push.
    """

    def evaluate(self, ctx: Context, out: dict[str, Any]) -> None:
        peak_tilt, peak_dv, rec_times = [], [], []

        for push in ctx.pushes:
            ts = ctx.settle + push["at"]
            te = ts + push["duration"]
            window = (ctx.t >= ts) & (ctx.t <= te + ctx.th["recover_window"]) & (ctx.t <= ctx.t_end)
            if not window.any():
                continue

            err = np.hypot(ctx.v_h[:, 0] - ctx.cmd[:, 0], ctx.v_h[:, 1] - ctx.cmd[:, 1])
            peak_tilt.append(float(ctx.tilt[window].max()))
            peak_dv.append(float(err[window].max()))
            rec_times.append(self._recovery_time(ctx=ctx, err=err, ts=ts, te=te))

        out["pushes"] = len(ctx.pushes)
        out["peak_tilt_push"] = float(np.max(peak_tilt)) if peak_tilt else float("nan")
        out["peak_vel_dev_push"] = float(np.max(peak_dv)) if peak_dv else float("nan")
        all_found = bool(rec_times) and all(np.isfinite(x) for x in rec_times)
        out["recovered"] = (all_found and not ctx.fell) if ctx.pushes else True
        out["recovery_time"] = float(np.max(rec_times)) if all_found else float("nan")

    def _recovery_time(self, ctx: Context, err: np.ndarray, ts: float, te: float) -> float:
        th, t = ctx.th, ctx.t
        dt = float(np.median(np.diff(t)))
        k = max(1, int(round(th["recover_smooth"] / dt)))
        kernel = np.ones(k) / k
        err_s = np.convolve(err, kernel, mode="same")
        wz_s = np.convolve(np.abs(ctx.wz - ctx.cmd[:, 2]), kernel, mode="same")
        tilt_s = np.convolve(ctx.tilt, kernel, mode="same")

        before = (t >= ctx.settle + th["transient"]) & (t < ts)
        base_err = float(np.median(err_s[before])) if before.sum() > k else 0.0
        base_wz = float(np.median(wz_s[before])) if before.sum() > k else 0.0
        base_tilt = float(np.median(tilt_s[before])) if before.sum() > k else 0.0

        ok = (
            (tilt_s < base_tilt + th["recover_tilt"])
            & (err_s < base_err + th["recover_vel"])
            & (wz_s < base_wz + th["recover_wz"])
            & (t >= te)
        )
        n = max(1, int(round(th["recover_hold"] / dt)))
        run = np.convolve(ok.astype(float), np.ones(n), mode="full")[: len(ok)]
        hits = np.where((run >= n) & (t <= ctx.t_end + 1.0e-9))[0]
        if not len(hits):
            return float("nan")
        return max(float(t[hits[0]] - (n - 1) * dt - te), 0.0)


@METRICS.register("power")
class MetricPower(Metric):
    """
    Actuator torque utilization (peak & saturation against scene effort_limit per joint group)
    plus diagnostic peak effort and mechanical power.
    """

    def evaluate(self, ctx: Context, out: dict[str, Any]) -> None:
        out.setdefault("torque_peak_frac", float("nan"))
        out.setdefault("saturation_frac", float("nan"))
        out.setdefault("saturated_groups", "")
        if not ctx.js:
            return
        tj = np.array([row[0] for row in ctx.js], dtype=float)
        sel = (tj >= ctx.settle) & (tj <= ctx.t_end)
        if not sel.any():
            return
        try:
            dqs = np.array([np.asarray(row[-2], dtype=float) for row in ctx.js], dtype=float)[sel]
            taus = np.array([np.asarray(row[-1], dtype=float) for row in ctx.js], dtype=float)[sel]
            if taus.ndim != 2 or taus.shape[1] == 0:
                return
            abs_tau = np.abs(taus)
            out["effort_max"] = float(abs_tau.max())
            out["mech_power"] = float(np.sum(np.abs(dqs * taus), axis=1).mean())

            sat_lvl = float(ctx.th.get("saturation_level", DEFAULTS["saturation_level"]))
            if ctx.drive_specs and ctx.js_names and len(ctx.js_names) >= taus.shape[1]:
                limits, groups = match_joint_limits(ctx.js_names[: taus.shape[1]], ctx.drive_specs)
                valid_j = np.isfinite(limits) & (limits > 0.0)
                if valid_j.any():
                    frac = abs_tau[:, valid_j] / limits[valid_j][None, :]
                    out["torque_peak_frac"] = float(frac.max())
                    out["saturation_frac"] = float((frac.max(axis=1) >= sat_lvl).mean())
                    sat_groups: list[str] = []
                    for grp, idxs in groups.items():
                        g_lim = limits[idxs]
                        g_frac = abs_tau[:, idxs] / g_lim[None, :]
                        g_peak = float(g_frac.max())
                        g_sat = float((g_frac.max(axis=1) >= sat_lvl).mean())
                        out[f"torque_peak_frac_{grp}"] = g_peak
                        out[f"saturation_frac_{grp}"] = g_sat
                        if g_sat > 0.0:
                            sat_groups.append(grp)
                    out["saturated_groups"] = ",".join(sat_groups)
        except Exception:
            pass


@METRICS.register("controller")
class MetricController(Metric):
    """
    Timing of the commands of the controller (uses saved summary timing when reanalyzing merged CSVs).
    """

    def evaluate(self, ctx: Context, out: dict[str, Any]) -> None:
        if len(ctx.cmd_rx) > 0:
            out.update(controller_timing(cmd_rx=ctx.cmd_rx, settle=ctx.settle, t_end=ctx.t_end, period=ctx.th.get("cmd_period")))
        elif ctx.cmd_timing_saved:
            out.update(ctx.cmd_timing_saved)


@METRICS.register("realtime")
class MetricRealtime(Metric):
    """
    Real-time check of the simulator and the controller.
    """

    def evaluate(self, ctx: Context, out: dict[str, Any]) -> None:
        timing, th = ctx.timing, ctx.th
        for k in ("rtf", "step_ms_p50", "step_ms_p99", "step_ms_max", "overruns", "frames"):
            if k in timing:
                out[f"sim_{k}"] = timing[k]
        frames = max(float(timing.get("frames", 0)), 1.0)
        out["sim_overrun_frac"] = float(timing.get("overruns", 0)) / frames
        rtf_ok = float(timing.get("rtf", 0.0)) >= 0.97 * ctx.rtf_target
        ctl_ok = out.get("cmd_gap_max", float("inf")) < th["gap_limit"] and out.get("cmd_missed_frac", 1.0) < 0.01 and out.get("cmd_rate_ratio", 0.0) >= 0.9
        out["rt_ok"] = bool(rtf_ok and ctl_ok and out["sim_overrun_frac"] < th["overrun_frac"])
        out["health_ok"] = out["rt_ok"]


def evaluate_context(ctx: Context) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name in ORDER:
        METRICS.get(name)(name=name, p=ctx.th).evaluate(ctx=ctx, out=out)
    out["valid"] = True
    return out


def _finite(val: Any) -> float | None:
    if isinstance(val, (int, float, np.number)) and not isinstance(val, bool):
        v = float(val)
        return v if math.isfinite(v) else None
    return None


def classify_verdict(m: dict[str, Any], rule: dict[str, Any]) -> tuple[bool, str, list[str]]:
    """
    Evaluates all configured pass criteria and returns (passed, primary_failure_mode, all_failure_flags).
    Specific failure modes: stall, fell_tilt, fell_height, heading, drift, overspeed, saturation,
    attitude, recovery, realtime, vx_tracking, vy_tracking, wz_tracking.
    """
    flags: list[str] = []
    if m.get("status", "ok") != "ok":
        st = str(m["status"])
        return False, st, [st]
    if not m.get("valid", False):
        return False, "invalid", ["invalid"]
    if m.get("fell", True):
        cause = str(m.get("fell_cause") or "fell_tilt")
        return False, cause, [cause]

    if rule.get("require_realtime", 0) and not m.get("rt_ok", True):
        flags.append("realtime")

    is_loco = m.get("category", "locomotion") == "locomotion"
    sr = _finite(m.get("speed_ratio"))

    if is_loco:
        min_sr = _finite(rule.get("min_speed_ratio"))
        if bool(m.get("stalled", False)) or (min_sr is not None and sr is not None and sr < min_sr):
            flags.append("stall")
        max_sr = _finite(rule.get("max_speed_ratio"))
        if max_sr is not None and sr is not None and sr > max_sr:
            flags.append("overspeed")

    max_h = _finite(rule.get("max_heading_err"))
    herr = _finite(m.get("heading_err_max"))
    if max_h is not None and herr is not None and herr > max_h:
        flags.append("heading")

    max_d = _finite(rule.get("max_drift"))
    drift = _finite(m.get("drift_max"))
    if max_d is not None and drift is not None and drift > max_d:
        flags.append("drift")

    max_rp = _finite(rule.get("max_rp_exceed_frac"))
    rp_ex = _finite(m.get("rp_exceed_frac"))
    if max_rp is not None and (rp_ex is None or rp_ex > max_rp):
        flags.append("attitude")

    max_sat = _finite(rule.get("max_saturation_frac"))
    sat = _finite(m.get("saturation_frac"))
    if max_sat is not None and sat is not None and sat > max_sat:
        flags.append("saturation")

    if rule.get("require_recovery", 0) and not m.get("recovered", False):
        flags.append("recovery")

    # Remaining generic max_* pass keys (e.g. max_rmse_ss_vx on stance or max_rmse_ss_wz)
    handled = {
        "max_speed_ratio", "max_heading_err", "max_drift",
        "max_rp_exceed_frac", "max_saturation_frac",
    }
    rmse_names = {
        "rmse_ss_vx": "vx_tracking", "rmse_vx": "vx_tracking",
        "rmse_ss_vy": "vy_tracking", "rmse_vy": "vy_tracking",
        "rmse_ss_wz": "wz_tracking", "rmse_wz": "wz_tracking",
    }
    for key, lim_raw in rule.items():
        if not key.startswith("max_") or key in handled:
            continue
        lim = _finite(lim_raw)
        if lim is None:
            continue
        metric_key = key[4:]
        val = _finite(m.get(metric_key))
        if val is None or val > lim:
            mode = rmse_names.get(metric_key, metric_key)
            # On locomotion, stall/overspeed already explains vx_tracking
            if mode == "vx_tracking" and ("stall" in flags or "overspeed" in flags):
                continue
            if mode not in flags:
                flags.append(mode)

    passed = len(flags) == 0
    return passed, ("" if passed else flags[0]), flags


def evaluate_trial(
    odom: np.ndarray | None,
    js: list,
    cmd_rx: np.ndarray,
    profile: dict[str, Any],
    duration: float,
    pushes: list[dict[str, Any]],
    timing: dict[str, Any],
    rtf: float,
    thresholds: dict[str, Any],
    rule: dict[str, Any],
    status: str = "ok",
    frame_rate: float | None = None,
    surface: TerrainSurface | None = None,
    trace_df: Any = None,
    js_names: list[str] | None = None,
    drive_specs: list[dict[str, Any]] | None = None,
    cmd_timing_saved: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], Context | None]:
    """
    Shared trial evaluation helper used by live Session.run and offline BenchmarkRunner.reanalyze.
    Returns (metrics_dict, Context | None).
    """
    th = {**DEFAULTS, **(thresholds or {})}
    ctx: Context | None = None
    if trace_df is not None and len(trace_df) >= 10:
        ctx = Context.from_trace_df(
            df=trace_df,
            js=js,
            js_names=js_names or [],
            drive_specs=drive_specs or [],
            cmd_rx=cmd_rx,
            cmd_timing_saved=cmd_timing_saved or {},
            profile=profile,
            pushes=pushes,
            timing=timing,
            rtf_target=rtf,
            th=th,
        )
        m = evaluate_context(ctx=ctx)
    elif odom is not None and len(odom) >= 10:
        ctx = Context.from_trial(
            odom=odom,
            js=js,
            cmd_rx=cmd_rx,
            profile=profile,
            pushes=pushes,
            timing=timing,
            rtf_target=rtf,
            th=th,
            surface=surface,
            js_names=js_names,
            drive_specs=drive_specs,
        )
        m = evaluate_context(ctx=ctx)
    else:
        m = {"fell": True, "fell_cause": "no_odometry", "valid": False, "note": "no odometry", "rt_ok": False, "health_ok": False}

    m["status"] = status
    m["rtf_used"] = rtf
    if frame_rate and timing.get("step_ms_p50"):
        m["sim_rtf_max"] = 1000.0 / frame_rate / float(timing["step_ms_p50"])

    passed, primary_mode, all_flags = classify_verdict(m=m, rule=rule)
    m["pass"] = passed
    m["failure_mode"] = primary_mode
    m["failure_flags"] = ",".join(all_flags)
    m["warnings"] = ",".join(collect_warnings(m=m, th=th, rule=rule))
    return m, ctx


def collect_warnings(m: dict[str, Any], th: dict[str, Any], rule: dict[str, Any]) -> list[str]:
    """
    Collects non-fatal warnings and near-threshold flags (within 10% of any pass threshold,
    symmetric speed_ratio warning band, actuator saturation cost, and sim overrun warning band).
    """
    warns: list[str] = []
    if not m.get("valid", False) or m.get("fell", False):
        return warns

    is_loco = m.get("category", "locomotion") == "locomotion"
    sr = _finite(m.get("speed_ratio"))
    if is_loco and sr is not None:
        w_lo = _finite(th.get("warn_speed_ratio_low"))
        w_hi = _finite(th.get("warn_speed_ratio_high"))
        if w_hi is not None and sr > w_hi:
            warns.append(f"overspeed({sr:.2f})")
        elif w_lo is not None and sr < w_lo and not m.get("stalled", False):
            warns.append(f"underspeed({sr:.2f})")

    sat = _finite(m.get("saturation_frac"))
    w_sat = _finite(th.get("warn_saturation_frac"))
    if sat is not None and w_sat is not None and sat >= w_sat:
        warns.append(f"sat({100.0 * sat:.0f}%)")

    # Near-threshold warnings (within 10% below hard pass threshold, when not already failed on that check)
    for key, rkey, label in (
        ("heading_err_max", "max_heading_err", "near_heading"),
        ("drift_max", "max_drift", "near_drift"),
        ("rp_exceed_frac", "max_rp_exceed_frac", "near_attitude"),
    ):
        lim = _finite(rule.get(rkey))
        val = _finite(m.get(key))
        if lim is not None and val is not None and 0.90 * lim <= val <= lim:
            warns.append(f"{label}({val:.2f}/{lim:.2f})")

    overrun = _finite(m.get("sim_overrun_frac"))
    overrun_lim = _finite(th.get("overrun_frac"))
    warn_ratio = _finite(th.get("warn_overrun_ratio")) or 0.70
    if overrun is not None and overrun_lim is not None and overrun >= warn_ratio * overrun_lim:
        warns.append(f"sim_overrun({100.0 * overrun:.1f}%)")

    return warns
