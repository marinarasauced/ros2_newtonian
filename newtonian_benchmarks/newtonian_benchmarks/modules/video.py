
from __future__ import annotations

from typing import Any

import json
import math
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd


_TILE_W = 560
_TILE_H = 340
_DEFAULT_FPS = 20.0
_CAM_OFFSET = (-0.65, -2.05, 0.95)
_CAM_PITCH = -22.0
_CAM_YAW = 62.0


def _load_font(size: int) -> Any:
    from PIL import ImageFont

    for path in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf",
    ):
        if Path(path).is_file():
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                pass
    return ImageFont.load_default()


def _draw_hud(
    frame: np.ndarray,
    controller: str,
    t_val: float,
    cmd_vx: float,
    act_vx: float,
    passed: bool,
    failure_mode: str,
    seed: int,
    font_lg: Any,
    font_sm: Any,
) -> np.ndarray:
    """
    Draws a compact semi-transparent top HUD bar with controller, t, cmd vx, actual vx, and pass/fail badge.
    """
    from PIL import Image, ImageDraw

    img = Image.fromarray(frame, mode="RGB").convert("RGBA")
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    w, _ = img.size

    bar_h = 46
    draw.rectangle([(0, 0), (w, bar_h)], fill=(18, 22, 28, 195))

    line1 = f"{controller}  (s{seed})   t = {t_val:4.2f} s"
    line2 = f"cmd vx: {cmd_vx:+.2f} m/s   actual vx: {act_vx:+.2f} m/s"
    draw.text((10, 5), line1, fill=(245, 247, 250, 255), font=font_lg)
    draw.text((10, 25), line2, fill=(210, 218, 226, 255), font=font_sm)

    return np.asarray(Image.alpha_composite(img, overlay).convert("RGB"), dtype=np.uint8)


def _build_replay_scene(scene_cfg: Path, device: Any) -> tuple[Any, Any, int | None, dict[str, int]]:
    """
    Builds a kinematics-only Newton model (environments + robot visual geometry) from a scene YAML.
    """
    import newton
    from newtonian.modules.arrays import to_numpy
    from newtonian.modules.params import Parameters
    from newtonian.modules.paths import resolve
    from newtonian.modules.plugins.environments import ENVIRONMENTS
    from newtonian.modules.plugins.robots import ROBOTS
    from newtonian.modules.plugins.robots.base import JOINT_TYPES, apply_colors, apply_initial_joint_q, shorthand
    from newtonian.modules.transforms import convert_pose_to_transform

    p = Parameters.from_yaml(path=str(scene_cfg), node_name="newtonian")
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))

    for name, q in p.entries("environments"):
        env = ENVIRONMENTS.get(q.get(key="type"))(name, q)
        env.on_build(sim=None, builder=builder)  # type: ignore[arg-type]

    for name, q in p.entries("robots"):
        robot = ROBOTS.get(q.get(key="type"))(name, q)
        robot.load(
            builder=builder,
            path=resolve(q.get(key="file")),
            xform=convert_pose_to_transform(pose=q.get(key="pose", default=None), where="pose"),
            floating=bool(q.get_bool(key="floating", default=True)),
            args=q.subtree("loader_args").as_kwargs(),
        )
        apply_colors(builder=builder, colors=q.subtree("colors"))
        apply_initial_joint_q(builder=builder, values=q.subtree("initial_joint_q").as_kwargs(), where="initial_joint_q")

    model = builder.finalize(device=device)
    state = model.state()

    joint_type = to_numpy(arr=model.joint_type)
    joint_q_start = to_numpy(arr=model.joint_q_start)
    free_q_start: int | None = None
    joint_index: dict[str, int] = {}
    for j, label in enumerate(model.joint_label):
        if int(joint_type[j]) == int(newton.JointType.FREE):
            free_q_start = int(joint_q_start[j])
        elif int(joint_type[j]) in JOINT_TYPES:
            joint_index[shorthand(label=label)] = int(joint_q_start[j])

    return model, state, free_q_start, joint_index


def _render_controller_frames(
    df: pd.DataFrame,
    sample_t: np.ndarray,
    controller: str,
    seed: int,
    passed: bool,
    failure_mode: str,
    model: Any,
    state: Any,
    free_q_start: int | None,
    joint_index: dict[str, int],
    gl: Any,
    font_lg: Any,
    font_sm: Any,
) -> list[np.ndarray]:
    """
    Renders HUD-annotated RGB frames for one controller on 'sample_t'.
    """
    import newton
    import warp as wp
    from newtonian.modules.arrays import to_numpy

    tb = df["t"].to_numpy(dtype=float)
    bx = np.interp(sample_t, tb, df["x"].to_numpy(dtype=float))
    by = np.interp(sample_t, tb, df["y"].to_numpy(dtype=float))
    bz = np.interp(sample_t, tb, df["z"].to_numpy(dtype=float))
    vx = np.interp(sample_t, tb, df["vx_h"].to_numpy(dtype=float)) if "vx_h" in df else np.zeros_like(sample_t)
    cvx = np.interp(sample_t, tb, df["cmd_vx"].to_numpy(dtype=float)) if "cmd_vx" in df else np.zeros_like(sample_t)

    q_raw = df[["qx", "qy", "qz", "qw"]].to_numpy(dtype=float)
    for i in range(1, len(q_raw)):
        if float(np.dot(q_raw[i - 1], q_raw[i])) < 0.0:
            q_raw[i] = -q_raw[i]
    qx = np.interp(sample_t, tb, q_raw[:, 0])
    qy = np.interp(sample_t, tb, q_raw[:, 1])
    qz = np.interp(sample_t, tb, q_raw[:, 2])
    qw = np.interp(sample_t, tb, q_raw[:, 3])
    q_norm = np.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    q_norm = np.where(q_norm > 1.0e-8, q_norm, 1.0)
    qx, qy, qz, qw = qx / q_norm, qy / q_norm, qz / q_norm, qw / q_norm

    q_cols = [c for c in df.columns if c.startswith("q_") and not c.startswith("q_cmd_")]
    j_interp: dict[int, np.ndarray] = {}
    for c in q_cols:
        jname = c[2:]
        if jname in joint_index:
            j_interp[joint_index[jname]] = np.interp(sample_t, tb, df[c].to_numpy(dtype=float))

    q_buf = to_numpy(arr=model.joint_q).copy()
    frames: list[np.ndarray] = []
    for k, tk in enumerate(sample_t):
        if free_q_start is not None:
            q_buf[free_q_start : free_q_start + 3] = (bx[k], by[k], bz[k])
            q_buf[free_q_start + 3 : free_q_start + 7] = (qx[k], qy[k], qz[k], qw[k])
        for j_idx, arr in j_interp.items():
            q_buf[j_idx] = arr[k]
        state.joint_q.assign(q_buf)
        newton.eval_fk(model=model, joint_q=state.joint_q, joint_qd=state.joint_qd, state=state)

        gl.set_camera(
            pos=wp.vec3(float(bx[k] + _CAM_OFFSET[0]), float(by[k] + _CAM_OFFSET[1]), float(max(bz[k], 0.0) + _CAM_OFFSET[2])),
            pitch=_CAM_PITCH,
            yaw=_CAM_YAW,
        )
        gl.begin_frame(time=float(tk))
        gl.log_state(state=state)
        gl.end_frame()
        rgb = gl.get_frame(render_ui=False).numpy()
        frames.append(_draw_hud(
            frame=rgb,
            controller=controller,
            t_val=float(tk),
            cmd_vx=float(cvx[k]),
            act_vx=float(vx[k]),
            passed=passed,
            failure_mode=failure_mode,
            seed=seed,
            font_lg=font_lg,
            font_sm=font_sm,
        ))
    return frames


def _encode_tiled_mp4(tiles_per_ctl: list[list[np.ndarray]], out_mp4: Path, fps: float) -> Path | None:
    if not tiles_per_ctl or not tiles_per_ctl[0]:
        return None
    n_frames = min(len(seq) for seq in tiles_per_ctl)
    h, w, _ = tiles_per_ctl[0][0].shape
    divider = np.full((h, 2, 3), 26, dtype=np.uint8)
    total_w = len(tiles_per_ctl) * w + max(len(tiles_per_ctl) - 1, 0) * 2
    if total_w % 2 == 1:
        total_w += 1

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.Popen(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{total_w}x{h}", "-r", f"{fps:.3f}", "-i", "pipe:0",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "24",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            str(out_mp4),
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    assert proc.stdin is not None
    try:
        for k in range(n_frames):
            parts = []
            for idx, seq in enumerate(tiles_per_ctl):
                if idx > 0:
                    parts.append(divider)
                parts.append(seq[k])
            row = np.concatenate(parts, axis=1)
            if row.shape[1] < total_w:
                row = np.pad(row, ((0, 0), (0, total_w - row.shape[1]), (0, 0)), mode="constant")
            proc.stdin.write(np.ascontiguousarray(row).tobytes())
    finally:
        proc.stdin.close()
        stderr = proc.stderr.read().decode(errors="replace") if proc.stderr else ""
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"ffmpeg failed ({rc}) for {out_mp4}: {stderr.strip()}")
    return out_mp4


def _select_seed_jobs(df: pd.DataFrame, mode: str) -> list[tuple[str, str, int, str]]:
    """
    Returns [(suite, scenario, seed, output_filename), ...] to render as side-by-side compare MP4s.
      - mode == 'none': []
      - mode == 'all': every seed in every scenario (first seed -> compare.mp4, others -> compare_s<seed>.mp4)
      - mode == 'auto': one representative per scenario (preferring a failing seed so failures are shown)
        plus any additional seed that exhibits a different failure outcome, capped cleanly.
    """
    if mode == "none" or df.empty:
        return []
    jobs: list[tuple[str, str, int, str]] = []
    for (st, sc), grp in df.groupby(["suite", "scenario"], sort=False):
        seeds = list(dict.fromkeys(int(s) for s in grp["seed"]))
        if mode == "all":
            for s in seeds:
                jobs.append((str(st), str(sc), s, f"compare_s{s}.mp4"))
            continue

        # auto: pick failing seeds (unique by failure signature) + 1 representative
        seed_sig: dict[int, tuple[tuple[str, str], ...]] = {}
        seed_failed: dict[int, bool] = {}
        for s in seeds:
            sub = grp[grp["seed"] == s]
            sig = tuple((str(r["controller"]), str(r.get("failure_mode", "") or "")) for _, r in sub.iterrows())
            seed_sig[s] = sig
            seed_failed[s] = any(not bool(r["pass"]) for _, r in sub.iterrows())

        chosen: list[int] = []
        seen_sigs: set[tuple[tuple[str, str], ...]] = set()
        # First prefer failing seeds with distinct failure signatures
        for s in seeds:
            if seed_failed[s] and seed_sig[s] not in seen_sigs:
                chosen.append(s)
                seen_sigs.add(seed_sig[s])
        # Always include 1 passing representative if available and none chosen yet (or first seed)
        if not chosen and seeds:
            chosen.append(seeds[0])

        for s in chosen:
            jobs.append((str(st), str(sc), s, f"compare_s{s}.mp4"))
    return jobs


def render_compare_videos(
    out: Path,
    mode: str = "auto",
    scenarios: list[str] | None = None,
    fps: float = _DEFAULT_FPS,
    tile_width: int = _TILE_W,
    tile_height: int = _TILE_H,
    overwrite: bool = False,
) -> list[Path]:
    """
    Renders side-by-side tiled compare.mp4 videos with HUD overlays (t, cmd vx, actual vx, pass/fail).
    Groups jobs by scene YAML so each scene mesh and headless ViewerGL is constructed only once.
    """
    if mode == "none":
        return []
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg not found in PATH; cannot render videos")

    out = Path(out)
    trials_csv = out / "trials.csv"
    if not trials_csv.is_file():
        return []

    df = pd.read_csv(trials_csv)
    if df.empty:
        return []

    jobs = _select_seed_jobs(df=df, mode=mode)
    if scenarios:
        wanted = set(scenarios)
        jobs = [j for j in jobs if j[1] in wanted or f"{j[0]}__{j[1]}" in wanted]
    if not jobs:
        return []

    # Map each job to its scene_cfg and controller trace specs
    scene_groups: dict[Path, list[dict[str, Any]]] = {}
    for st, sc, seed, fname in jobs:
        scen_key = f"{st}__{sc}"
        out_mp4 = out / "scenarios" / scen_key / fname
        if not overwrite and out_mp4.is_file():
            continue

        sub = df[(df["suite"].astype(str) == st) & (df["scenario"].astype(str) == sc) & (df["seed"].astype(int) == seed)]
        ctl_entries: list[dict[str, Any]] = []
        scene_path: Path | None = None
        for _, r in sub.iterrows():
            ctl = str(r["controller"])
            trace_rel = str(r.get("trace_file") or f"scenarios/{scen_key}/{ctl}__s{seed}.csv.gz")
            trace_p = out / trace_rel
            if not trace_p.is_file():
                continue
            meta_p = out / "meta" / "trials" / f"{scen_key}__{ctl}__s{seed}.json"
            if scene_path is None and meta_p.is_file():
                meta = json.loads(meta_p.read_text())
                s_rel = meta.get("scene_cfg")
                if s_rel:
                    cand = Path(s_rel) if Path(s_rel).is_absolute() else out / s_rel
                    if cand.is_file():
                        scene_path = cand
            ctl_entries.append({
                "controller": ctl,
                "trace_path": trace_p,
                "passed": bool(r.get("pass", False)),
                "failure_mode": str(r.get("failure_mode", "") or "") if pd.notna(r.get("failure_mode")) else "",
            })

        if scene_path is not None and ctl_entries:
            scene_groups.setdefault(scene_path, []).append({
                "out_mp4": out_mp4,
                "seed": seed,
                "entries": ctl_entries,
            })

    if not scene_groups:
        return []

    import newton.viewer
    import warp as wp
    from newtonian.modules.physics.viewer import _SKY_LOWER, _SKY_UPPER

    device = wp.get_device()
    font_lg = _load_font(14)
    font_sm = _load_font(12)
    written: list[Path] = []

    for scene_path, job_list in scene_groups.items():
        with wp.ScopedDevice(device=device):
            model, state, free_q_start, joint_index = _build_replay_scene(scene_cfg=scene_path, device=device)
            gl = newton.viewer.ViewerGL(headless=True, width=tile_width, height=tile_height)
            gl.renderer.sky_upper = _SKY_UPPER
            gl.renderer.sky_lower = _SKY_LOWER
            gl.wind = None
            gl.set_model(model=model)
            try:
                for job in job_list:
                    dfs = []
                    t_min, t_max = float("inf"), 0.0
                    for entry in job["entries"]:
                        tdf = pd.read_csv(entry["trace_path"])
                        if len(tdf) < 2 or not all(c in tdf.columns for c in ("t", "x", "y", "z", "qx", "qy", "qz", "qw")):
                            continue
                        tb = tdf["t"].to_numpy(dtype=float)
                        t_min = min(t_min, float(tb[0]))
                        t_max = max(t_max, float(tb[-1]))
                        dfs.append((entry, tdf))
                    if not dfs or not math.isfinite(t_min) or t_max <= t_min:
                        continue

                    sample_t = np.arange(t_min, t_max + 1.0e-9, 1.0 / fps)
                    tiles_per_ctl = [
                        _render_controller_frames(
                            df=tdf,
                            sample_t=sample_t,
                            controller=entry["controller"],
                            seed=int(job["seed"]),
                            passed=entry["passed"],
                            failure_mode=entry["failure_mode"],
                            model=model,
                            state=state,
                            free_q_start=free_q_start,
                            joint_index=joint_index,
                            gl=gl,
                            font_lg=font_lg,
                            font_sm=font_sm,
                        )
                        for entry, tdf in dfs
                    ]
                    mp4 = _encode_tiled_mp4(tiles_per_ctl=tiles_per_ctl, out_mp4=job["out_mp4"], fps=fps)
                    if mp4 is not None:
                        written.append(mp4)
            finally:
                gl.close()

    return written
