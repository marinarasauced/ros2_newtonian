
from __future__ import annotations

from typing import Any

import argparse
import collections
import json
import math
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator

from newtonian_benchmarks.modules.traces import read_trial_trace


ALL_KINDS = ("overview", "survival", "envelope", "compare", "health")

# Colorblind-safe Okabe-Ito-inspired palette
COLORS = ("#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#8C564B", "#555555")
MODE_COLORS = {
    "pass": "#2E8B57",
    "stall": "#C94A4A",
    "fell_tilt": "#8E2424",
    "fell_height": "#A8325A",
    "overspeed": "#D97706",
    "heading": "#7C3AED",
    "drift": "#2563EB",
    "saturation": "#B45309",
    "attitude": "#DB2777",
    "recovery": "#0D9488",
    "realtime": "#4B5563",
    "vx_tracking": "#DC2626",
    "vy_tracking": "#EA580C",
    "wz_tracking": "#9333EA",
}
FALLBACK_MODE_COLORS = ("#C44E52", "#E69F00", "#8172B3", "#0072B2", "#009E73", "#8C564B", "#666666")

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.5,
    "axes.edgecolor": "#444444",
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "grid.linewidth": 0.6,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
})


def _slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9.+_-]+", "_", text).strip("_")[:90]


def _resolve_run_dir(path: Path) -> Path:
    p = Path(path)
    if (p / "trials.csv").is_file() or (p / "meta" / "run.json").is_file():
        return p.resolve()
    latest = p / "latest"
    if latest.is_dir():
        return latest.resolve()
    return p


def _moving_average(t: np.ndarray, x: np.ndarray, window_s: float) -> np.ndarray:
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


def _load_runs(dirs: list[Path]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, tuple[Path, str]], dict[str, Any]]:
    """
    Loads trials.csv, summary.csv, meta/health.csv, and meta/run.json from one or more run folders.
    """
    t_frames: list[pd.DataFrame] = []
    s_frames: list[pd.DataFrame] = []
    h_frames: list[pd.DataFrame] = []
    sources: dict[str, tuple[Path, str]] = {}
    ctx: dict[str, Any] = {
        "thresholds": {
            "fall_height": 0.10, "rp_limit": 0.35, "fall_tilt": 1.0, "transient": 1.0,
            "gait_window": 0.45, "saturation_level": 0.98,
            "warn_speed_ratio_low": 0.90, "warn_speed_ratio_high": 1.15,
            "warn_saturation_frac": 0.10, "overrun_frac": 0.10, "warn_overrun_ratio": 0.70,
        },
        "pass": {},
        "settle": 1.0,
        "constant_params": {},
    }

    for idx, raw_d in enumerate(dirs):
        d = _resolve_run_dir(raw_d)
        trials_path = d / "trials.csv"
        if not trials_path.is_file():
            raise FileNotFoundError(f"missing {trials_path}")

        run_json = d / "meta" / "run.json"
        if not run_json.is_file():
            run_json = d / "run.json"
        saved: dict[str, Any] = {}
        if run_json.is_file():
            try:
                saved = json.loads(run_json.read_text())
            except Exception:
                saved = {}

        if idx == 0 and saved:
            suite_blk = saved.get("suite", {})
            ctx["thresholds"].update(suite_blk.get("thresholds", {}))
            ctx["pass"].update(suite_blk.get("pass", {}))
            ctx["settle"] = float(suite_blk.get("trial", {}).get("settle", 1.0))
            ctx["constant_params"] = dict(saved.get("constant_params", {}))

        tdf = pd.read_csv(trials_path)
        sdf = pd.read_csv(d / "summary.csv") if (d / "summary.csv").is_file() else pd.DataFrame()
        hdf = pd.read_csv(d / "meta" / "health.csv") if (d / "meta" / "health.csv").is_file() else pd.DataFrame()

        rename_map: dict[str, str] = {}
        for raw_name in dict.fromkeys(tdf["controller"].astype(str)):
            label = raw_name if raw_name not in sources else f"{raw_name} ({d.name})"
            rename_map[raw_name] = label
            sources[label] = (d, raw_name)

        tdf["controller"] = tdf["controller"].astype(str).map(rename_map)
        t_frames.append(tdf)
        if not sdf.empty:
            sdf["controller"] = sdf["controller"].astype(str).map(lambda x: rename_map.get(str(x), str(x)))
            s_frames.append(sdf)
        if not hdf.empty:
            hdf["controller"] = hdf["controller"].astype(str).map(lambda x: rename_map.get(str(x), str(x)))
            h_frames.append(hdf)

    if not t_frames:
        raise ValueError("no trials found in the given folders")
    trials_df = pd.concat(t_frames, ignore_index=True)
    summary_df = pd.concat(s_frames, ignore_index=True) if s_frames else pd.DataFrame()
    health_df = pd.concat(h_frames, ignore_index=True) if h_frames else pd.DataFrame()
    return trials_df, summary_df, health_df, sources, ctx


def _controller_colors(df: pd.DataFrame) -> tuple[list[str], dict[str, str]]:
    controllers = list(dict.fromkeys(df["controller"].astype(str)))
    return controllers, {c: COLORS[i % len(COLORS)] for i, c in enumerate(controllers)}


def _mode_color(mode: str, idx: int) -> str:
    return MODE_COLORS.get(mode, FALLBACK_MODE_COLORS[idx % len(FALLBACK_MODE_COLORS)])


def _varied_axes(df: pd.DataFrame) -> list[str]:
    """
    Returns scenario-level varied param_* columns suitable for envelope_<axis>.png.
    """
    cols = [c for c in df.columns if c.startswith("param_") and c != "param_terrain_seed" and df[c].nunique(dropna=True) > 1]
    if "param_terrain" in cols:
        for sub in ("param_terrain_kind", "param_terrain_preset"):
            if sub in cols:
                cols.remove(sub)
    return cols


def _save(fig: Figure, path: Path, fmt: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    target = path.parent / f"{path.name}.{fmt}"
    fig.savefig(target, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return target


def _try_load_terrain_grid(scene_path: Path) -> tuple[np.ndarray, float, float] | None:
    """
    Optionally computes the 2D terrain heightfield (h, hx, hy) from a saved scene YAML.
    Falls back cleanly to None when newtonian is unavailable (pure ROS-free mode).
    """
    if not scene_path.is_file():
        return None
    try:
        from newtonian_benchmarks.modules.scene import TerrainSurface

        surf = TerrainSurface.from_scene(scene_path)
        if surf.h is not None:
            return surf.h, surf.hx, surf.hy
    except Exception:
        return None
    return None


# ---------------------------------------------------------------------------
# 1. overview.png : Messages 1-3 + Trust footer in ONE figure (no pooled medians)
# ---------------------------------------------------------------------------

def plot_overview(
    trials_df: pd.DataFrame,
    summary_df: pd.DataFrame,
    health_df: pd.DataFrame,
    ctx: dict[str, Any],
    out_root: Path,
    fmt: str,
) -> list[Path]:
    """
    Left: scenario x controller verdict matrix (color = verdict, text = speed ratio + failure mode / key flags).
    Right: k/n passed per controller, split by specific failure mode.
    Footer: single-line trust summary (n trials, seeds, terrains, RT health status).
    """
    controllers = list(dict.fromkeys(trials_df["controller"].astype(str)))
    multi_suite = trials_df["suite"].nunique(dropna=True) > 1 if "suite" in trials_df else False
    scen_keys = list(dict.fromkeys(zip(trials_df["suite"].astype(str), trials_df["scenario"].astype(str))))

    fig_h = max(4.2, 0.95 * len(scen_keys) + 2.3)
    fig_w = max(11.2, 2.3 * len(controllers) + 5.8)
    fig = plt.figure(figsize=(fig_w, fig_h))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.45, 1.0], wspace=0.28)
    ax_mat = fig.add_subplot(gs[0, 0])
    ax_bar = fig.add_subplot(gs[0, 1])

    # ---- Left: scenario x controller matrix ----
    nrows, ncols = len(scen_keys), len(controllers)
    rgb = np.ones((nrows, ncols, 3), dtype=float)
    row_labels: list[str] = []

    pass_rules = ctx.get("pass", {})
    max_h_lim = pass_rules.get("max_heading_err")

    for r_idx, (st, sc) in enumerate(scen_keys):
        sub_sc = trials_df[(trials_df["suite"].astype(str) == st) & (trials_df["scenario"].astype(str) == sc)]
        is_stance = bool((sub_sc["category"].astype(str) == "stance").all()) if "category" in sub_sc and len(sub_sc) else False
        lbl = f"{st}: {sc}" if multi_suite else sc
        if is_stance:
            lbl += "\n(stance)"
        row_labels.append(lbl)

        for c_idx, ctl in enumerate(controllers):
            sub = sub_sc[sub_sc["controller"].astype(str) == ctl]
            if sub.empty:
                rgb[r_idx, c_idx] = (0.93, 0.93, 0.93)
                ax_mat.text(c_idx, r_idx, "-", ha="center", va="center", fontsize=9, color="#666")
                continue

            n_tot = len(sub)
            k_pass = int(sub["pass"].astype(bool).sum())
            rate = k_pass / n_tot

            sr_s = pd.to_numeric(sub["speed_ratio"], errors="coerce").dropna() if "speed_ratio" in sub else pd.Series(dtype=float)
            herr_s = pd.to_numeric(sub["heading_err_max"], errors="coerce").dropna() if "heading_err_max" in sub else pd.Series(dtype=float)
            sat_cf_s = pd.to_numeric(sub["saturation_frac_calf"], errors="coerce").dropna() if "saturation_frac_calf" in sub else pd.Series(dtype=float)
            sat_ht_s = pd.to_numeric(sub["saturation_frac_hip_thigh"], errors="coerce").dropna() if "saturation_frac_hip_thigh" in sub else pd.Series(dtype=float)
            sat_any_s = pd.to_numeric(sub["saturation_frac"], errors="coerce").dropna() if "saturation_frac" in sub else pd.Series(dtype=float)

            sr_mean = float(sr_s.mean()) if len(sr_s) else float("nan")
            herr_max = float(herr_s.max()) if len(herr_s) else float("nan")
            sat_calf = float(sat_cf_s.mean()) if len(sat_cf_s) else 0.0
            sat_ht = float(sat_ht_s.mean()) if len(sat_ht_s) else 0.0
            sat_any = float(sat_any_s.mean()) if len(sat_any_s) else 0.0

            failed_modes = [str(m) for m in sub.loc[~sub["pass"].astype(bool), "failure_mode"].fillna("").astype(str) if m]
            top_mode = collections.Counter(failed_modes).most_common(1)[0][0] if failed_modes else ""

            # Build concise, information-dense cell summary showing ALL active modes & warnings
            verdict_word = "PASS" if k_pass == n_tot else ("PARTIAL" if k_pass > 0 else "FAIL")
            lines = [f"{k_pass}/{n_tot} {verdict_word}"]

            th = ctx.get("thresholds", {})
            w_sr_hi = float(th.get("warn_speed_ratio_high", 1.15))
            w_sr_lo = float(th.get("warn_speed_ratio_low", 0.90))
            w_sat = float(th.get("warn_saturation_frac", 0.10))

            if not is_stance and math.isfinite(sr_mean):
                if top_mode == "stall":
                    sr_note = " (stall)"
                elif sr_mean > w_sr_hi:
                    sr_note = " (overspeed)"
                elif sr_mean < w_sr_lo:
                    sr_note = " (slow)"
                else:
                    sr_note = ""
                lines.append(f"sr {sr_mean:.2f}{sr_note}")
            elif is_stance:
                lines.append("stance")

            # Collect ALL distinct failure modes across seeds in this cell (not just top 1)
            all_modes: list[str] = []
            for raw_f in sub.loc[~sub["pass"].astype(bool), "failure_flags"].fillna("").astype(str) if "failure_flags" in sub else []:
                for tok in raw_f.split(","):
                    tok = tok.strip()
                    if tok and tok not in all_modes:
                        all_modes.append(tok)
            if not all_modes and top_mode:
                all_modes.append(top_mode)

            mode_txts: list[str] = []
            for m in all_modes:
                if m == "heading" and math.isfinite(herr_max):
                    mode_txts.append(f"heading {herr_max:.2f} rad")
                elif m == "stall":
                    mode_txts.append("stall")
                else:
                    mode_txts.append(m)
            if mode_txts:
                shown = mode_txts[:2] + ([f"+{len(mode_txts) - 2}"] if len(mode_txts) > 2 else [])
                lines.append(", ".join(shown))
            elif not is_stance and max_h_lim is not None and math.isfinite(herr_max) and herr_max >= 0.85 * float(max_h_lim):
                lines.append(f"near heading ({herr_max:.2f}/{float(max_h_lim):.2f})")

            sat_parts = []
            if sat_ht > 0.0:
                sat_parts.append(f"hip/th {100.0 * sat_ht:.0f}%" if sat_ht >= 0.01 else f"hip/th {100.0 * sat_ht:.1f}%")
            if sat_calf > 0.0:
                sat_parts.append(f"calf {100.0 * sat_calf:.0f}%" if sat_calf >= 0.01 else f"calf {100.0 * sat_calf:.1f}%")
            if sat_parts:
                lines.append("sat: " + ", ".join(sat_parts))
            elif sat_any > 0.0:
                lines.append(f"sat: {100.0 * sat_any:.1f}%")

            # Color cell by verdict (amber if passed with saturation/overspeed/underspeed warning or partial)
            has_warning = (
                (sat_any >= w_sat)
                or (not is_stance and math.isfinite(sr_mean) and (sr_mean > w_sr_hi or sr_mean < w_sr_lo))
            )
            if rate == 1.0 and not has_warning:
                rgb[r_idx, c_idx] = (0.19, 0.58, 0.36)   # crisp green
                txt_col = "white"
            elif rate == 1.0 and has_warning:
                rgb[r_idx, c_idx] = (0.86, 0.68, 0.20)   # amber: passed with warning
                txt_col = "#1a1a1a"
            elif rate > 0.0:
                rgb[r_idx, c_idx] = (0.91, 0.60, 0.24)   # orange: partial pass
                txt_col = "#1a1a1a"
            else:
                rgb[r_idx, c_idx] = (0.78, 0.27, 0.27)   # red: failed
                txt_col = "white"

            ax_mat.text(c_idx, r_idx, "\n".join(lines), ha="center", va="center", fontsize=8.0, fontweight="bold", color=txt_col, linespacing=1.25)

    ax_mat.imshow(rgb, aspect="auto")
    ax_mat.grid(False)
    for sp in ax_mat.spines.values():
        sp.set_visible(True)
        sp.set_color("#cccccc")
    for x_sep in np.arange(-0.5, ncols, 1.0):
        ax_mat.axvline(x_sep, color="white", lw=2.0)
    for y_sep in np.arange(-0.5, nrows, 1.0):
        ax_mat.axhline(y_sep, color="white", lw=2.0)
    ax_mat.set_xticks(range(ncols))
    ax_mat.set_xticklabels(controllers, fontsize=9.5, fontweight="bold")
    ax_mat.set_yticks(range(nrows))
    ax_mat.set_yticklabels(row_labels, fontsize=8.8)
    ax_mat.set_title("Per-Condition Verdict & Key Behavior")

    # ---- Right: k/n passed per controller for LOCOMOTION trials ONLY (stance excluded per spec) ----
    cx = np.arange(ncols)
    has_cat = "category" in trials_df
    loco_df = trials_df[trials_df["category"].astype(str) != "stance"] if has_cat else trials_df
    stance_df = trials_df[trials_df["category"].astype(str) == "stance"] if has_cat else trials_df.iloc[0:0]
    bar_df = loco_df if not loco_df.empty else trials_df

    modes_present: list[str] = ["pass"]
    for m in bar_df.loc[~bar_df["pass"].astype(bool), "failure_mode"].fillna("other").astype(str):
        m_clean = m or "other"
        if m_clean not in modes_present:
            modes_present.append(m_clean)

    bottom = np.zeros(ncols, dtype=float)
    totals = np.array([int((bar_df["controller"] == c).sum()) for c in controllers], dtype=float)
    passed_counts = np.array([int(bar_df.loc[bar_df["controller"] == c, "pass"].astype(bool).sum()) for c in controllers], dtype=int)

    for j, mode in enumerate(modes_present):
        if mode == "pass":
            vals = passed_counts.astype(float)
        else:
            vals = np.array([
                int(((bar_df["controller"] == c) & (~bar_df["pass"].astype(bool)) & (bar_df["failure_mode"].fillna("other").astype(str) == mode)).sum())
                for c in controllers
            ], dtype=float)
        ax_bar.bar(cx, vals, bottom=bottom, width=0.54, color=_mode_color(mode, j), edgecolor="white", linewidth=0.8, label=mode)
        bottom += vals

    ymax = max(float(totals.max()), 1.0)
    for i, (kp, tot) in enumerate(zip(passed_counts, totals)):
        ax_bar.text(i, tot + 0.04 * ymax, f"{kp}/{int(tot)} passed", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    ax_bar.set_xticks(cx)
    ax_bar.set_xticklabels(controllers, fontsize=9.5, fontweight="bold")
    ax_bar.set_ylim(0, ymax * 1.48)
    ax_bar.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax_bar.set_ylabel("Locomotion trials" if not loco_df.empty else "Trials")
    stance_note = ""
    if not stance_df.empty and not loco_df.empty:
        st_ok = int(stance_df["pass"].astype(bool).sum())
        stance_note = f"  (stance: {st_ok}/{len(stance_df)} ok, excluded)"
    ax_bar.set_title(f"Locomotion Verdict Breakdown{stance_note}", fontsize=9.4)
    ax_bar.legend(frameon=False, loc="upper center", ncol=min(len(modes_present), 2), fontsize=8)

    # ---- Footer trust line (Message 5) with sim_overrun_frac warning band ----
    n_total = len(trials_df)
    seeds = sorted({int(s) for s in trials_df["seed"].dropna()}) if "seed" in trials_df else []
    n_terrains = int(summary_df["n_terrains"].max()) if not summary_df.empty and "n_terrains" in summary_df else 1
    max_overrun = 0.0
    if not health_df.empty and "rt_ok" in health_df:
        rt_ok_n = int(health_df["rt_ok"].astype(bool).sum())
        rt_tot = len(health_df)
        health_ok = rt_ok_n == rt_tot
        if "sim_overrun_frac" in health_df:
            ov = pd.to_numeric(health_df["sim_overrun_frac"], errors="coerce").dropna()
            if len(ov):
                max_overrun = float(ov.max())
    elif "health_ok" in trials_df:
        rt_ok_n = int(trials_df["health_ok"].astype(bool).sum())
        rt_tot = len(trials_df)
        health_ok = rt_ok_n == rt_tot
    else:
        rt_ok_n, rt_tot, health_ok = n_total, n_total, True

    ov_lim = float(ctx.get("thresholds", {}).get("overrun_frac", 0.10))
    ov_warn = float(ctx.get("thresholds", {}).get("warn_overrun_ratio", 0.70)) * ov_lim
    health_warn = health_ok and max_overrun >= ov_warn

    seed_txt = ",".join(str(s) for s in seeds[:6]) + ("..." if len(seeds) > 6 else "")
    if not health_ok:
        health_txt = f"RT health: FAILED ({rt_ok_n}/{rt_tot} ok — see figures/health.{fmt} & meta/health.csv)"
        trust_color = "#B91C1C"
    elif health_warn:
        health_txt = f"RT health: WARN ({rt_ok_n}/{rt_tot} ok, max sim overrun {100.0 * max_overrun:.1f}% near {100.0 * ov_lim:.0f}% limit — see meta/health.csv)"
        trust_color = "#B45309"
    else:
        health_txt = f"RT health: OK ({rt_ok_n}/{rt_tot})"
        trust_color = "#333333"
    trust_line = f"Trust: n={n_total} trials | {len(seeds)} seed(s) [{seed_txt}] | {n_terrains} terrain(s) / scenario | {health_txt}"
    fig.text(
        0.5, 0.01, trust_line, ha="center", va="bottom", fontsize=8.4,
        fontweight="bold" if (not health_ok or health_warn) else "normal",
        color=trust_color,
    )
    fig.suptitle("Benchmark Overview", fontsize=12, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0.05, 1, 0.94])
    return [_save(fig, out_root / "overview", fmt)]


# ---------------------------------------------------------------------------
# 2. figures/survival.png : Per-condition survival rate & 3-tier outcome split
# ---------------------------------------------------------------------------

def plot_survival(
    trials_df: pd.DataFrame,
    color_map: dict[str, str],
    fig_dir: Path,
    fmt: str,
) -> list[Path]:
    """
    Left: survival rate (% not fell) per scenario for each controller (never pooled across conditions).
    Right: 3-tier outcome counts per controller: Passed | Survived (degraded) | Fell.
    """
    controllers = list(color_map)
    multi_suite = trials_df["suite"].nunique(dropna=True) > 1 if "suite" in trials_df else False
    scen_keys = list(dict.fromkeys(zip(trials_df["suite"].astype(str), trials_df["scenario"].astype(str))))

    fig_w = max(10.6, 1.8 * len(scen_keys) + 5.6)
    fig, (ax_sc, ax_tier) = plt.subplots(1, 2, figsize=(fig_w, 4.4), gridspec_kw={"width_ratios": [1.35, 1.0]})

    # ---- Left: per-scenario survival rate ----
    x = np.arange(len(scen_keys))
    w = min(0.72 / max(len(controllers), 1), 0.28)
    scen_labels: list[str] = []
    for st, sc in scen_keys:
        sub_sc = trials_df[(trials_df["suite"].astype(str) == st) & (trials_df["scenario"].astype(str) == sc)]
        is_stance = bool((sub_sc["category"].astype(str) == "stance").all()) if "category" in sub_sc and len(sub_sc) else False
        lbl = f"{st}: {sc}" if multi_suite else sc
        if is_stance:
            lbl += "\n(stance)"
        scen_labels.append(lbl)

    for i, ctl in enumerate(controllers):
        rates, notes = [], []
        for st, sc in scen_keys:
            sub = trials_df[
                (trials_df["suite"].astype(str) == st)
                & (trials_df["scenario"].astype(str) == sc)
                & (trials_df["controller"].astype(str) == ctl)
            ]
            if sub.empty:
                rates.append(0.0)
                notes.append("-")
                continue
            surv = (~sub["fell"].astype(bool)) & (sub["status"].astype(str) == "ok")
            k_s, n_s = int(surv.sum()), len(sub)
            rates.append(100.0 * k_s / n_s)
            notes.append(f"{k_s}/{n_s}")
        offset = (i - 0.5 * (len(controllers) - 1)) * w
        bars = ax_sc.bar(x + offset, rates, width=w, color=color_map[ctl], edgecolor="white", linewidth=0.7, label=ctl)
        for b, txt in zip(bars, notes):
            ax_sc.text(b.get_x() + b.get_width() / 2, b.get_height() + 2.2, txt, ha="center", va="bottom", fontsize=8.0, fontweight="bold")

    ax_sc.set_xticks(x)
    ax_sc.set_xticklabels(scen_labels, rotation=15 if len(scen_keys) > 4 else 0, fontsize=8.5)
    ax_sc.set_ylim(0, 126)
    ax_sc.axhline(100.0, color="#888", ls=":", lw=0.8, alpha=0.6)
    ax_sc.set_ylabel("Survived (%)")
    ax_sc.set_title("Survival Rate per Scenario (did not fall)")
    ax_sc.legend(frameon=False, loc="upper center", ncol=min(len(controllers), 4), fontsize=8)

    # ---- Right: 3-tier outcome split per controller (Passed / Survived degraded / Fell) ----
    cx = np.arange(len(controllers))
    n_pass, n_surv_deg, n_fell = [], [], []
    totals = []
    for ctl in controllers:
        sub = trials_df[trials_df["controller"].astype(str) == ctl]
        p_mask = sub["pass"].astype(bool)
        f_mask = sub["fell"].astype(bool) | (sub["status"].astype(str) != "ok")
        deg_mask = (~p_mask) & (~f_mask)
        n_pass.append(int(p_mask.sum()))
        n_surv_deg.append(int(deg_mask.sum()))
        n_fell.append(int(f_mask.sum()))
        totals.append(len(sub))

    p_arr = np.array(n_pass, dtype=float)
    d_arr = np.array(n_surv_deg, dtype=float)
    f_arr = np.array(n_fell, dtype=float)
    ymax = max(float(max(totals, default=1)), 1.0)

    ax_tier.bar(cx, p_arr, width=0.52, color="#2E8B57", edgecolor="white", linewidth=0.8, label="passed")
    ax_tier.bar(cx, d_arr, bottom=p_arr, width=0.52, color="#6B7280", edgecolor="white", linewidth=0.8, label="survived (failed threshold)")
    ax_tier.bar(cx, f_arr, bottom=p_arr + d_arr, width=0.52, color="#C94A4A", edgecolor="white", linewidth=0.8, label="fell / crashed")

    for i, (kp, kd, tot) in enumerate(zip(n_pass, n_surv_deg, totals)):
        ks = kp + kd
        pct = 100.0 * ks / max(tot, 1)
        ax_tier.text(i, tot + 0.04 * ymax, f"{ks}/{tot} survived ({pct:.0f}%)", ha="center", va="bottom", fontsize=8.2, fontweight="bold")

    ax_tier.set_xticks(cx)
    ax_tier.set_xticklabels(controllers, fontsize=9.2, fontweight="bold")
    ax_tier.set_ylim(0, ymax * 1.44)
    ax_tier.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax_tier.set_ylabel("Trials")
    ax_tier.set_title("Survival vs Pass Outcome")
    ax_tier.legend(frameon=False, loc="upper center", ncol=1, fontsize=7.8)

    fig.suptitle("Survival Summary", fontsize=11.5, fontweight="bold")
    fig.tight_layout()
    return [_save(fig, fig_dir / "survival", fmt)]


# ---------------------------------------------------------------------------
# 3. figures/envelope_<axis>.png : Limit / operating envelope per varied axis
# ---------------------------------------------------------------------------

def plot_envelopes(
    trials_df: pd.DataFrame,
    ctx: dict[str, Any],
    color_map: dict[str, str],
    fig_dir: Path,
    fmt: str,
) -> list[Path]:
    """
    One figure per varied axis: k/n passed and speed_ratio vs axis value.
    Style rule: show points as points; join with a line ONLY if there are 4 or more axis values.
    """
    written: list[Path] = []
    controllers = list(color_map)
    axes_cols = _varied_axes(trials_df)
    pass_rules = ctx.get("pass", {})
    min_sr = pass_rules.get("min_speed_ratio")
    max_sr = pass_rules.get("max_speed_ratio")

    for col in axes_cols:
        name = col.removeprefix("param_")
        raw_vals = list(dict.fromkeys(trials_df[col].dropna()))
        numeric = all(isinstance(v, (int, float, np.number)) and not isinstance(v, bool) for v in raw_vals)
        vals = sorted(raw_vals) if numeric else raw_vals
        xs = np.array(vals, dtype=float) if numeric else np.arange(len(vals), dtype=float)
        connect = len(vals) >= 4
        span = float(xs[-1] - xs[0]) if len(xs) > 1 else 1.0
        jitter_step = 0.015 * span if not connect and len(controllers) > 1 else 0.0

        fig, (ax_p, ax_sr) = plt.subplots(2, 1, sharex=True, figsize=(7.6, 5.8))

        for i, ctl in enumerate(controllers):
            color = color_map[ctl]
            sub = trials_df[trials_df["controller"] == ctl]
            x_off = (i - 0.5 * (len(controllers) - 1)) * jitter_step

            pr_y, pr_labels = [], []
            sr_x, sr_mean, sr_lo, sr_hi = [], [], [], []
            for xi, v in zip(xs, vals):
                g = sub[sub[col] == v]
                k_ok = int(g["pass"].astype(bool).sum())
                n_g = len(g)
                pr_y.append(100.0 * k_ok / n_g if n_g else float("nan"))
                pr_labels.append(f"{k_ok}/{n_g}" if n_g else "")

                sr = pd.to_numeric(g["speed_ratio"], errors="coerce").dropna() if "speed_ratio" in g else pd.Series(dtype=float)
                if len(sr):
                    m = float(sr.mean())
                    sr_x.append(float(xi + x_off))
                    sr_mean.append(m)
                    sr_lo.append(max(0.0, m - float(sr.min())))
                    sr_hi.append(max(0.0, float(sr.max()) - m))

            ls = "-" if connect else "none"
            ax_p.plot(xs + x_off, pr_y, linestyle=ls, marker="o", ms=7.0, lw=2.0, color=color, label=ctl)
            for xp, yp, txt in zip(xs + x_off, pr_y, pr_labels):
                if math.isfinite(yp) and txt:
                    dx = -12.0 if i % 2 == 0 else 12.0
                    dy = 8.0 if yp < 90 else -12.0
                    ax_p.annotate(txt, (xp, yp), xytext=(dx, dy), textcoords="offset points", ha="center", va="center", fontsize=7.6, color=color, fontweight="bold")

            if sr_x:
                ax_sr.errorbar(
                    sr_x, sr_mean, yerr=[sr_lo, sr_hi],
                    fmt="-o" if connect else "o", ms=7.0, lw=2.0, capsize=3.5,
                    color=color, label=ctl,
                )

        # Pass threshold lines (dashed) and symmetric warning band
        w_lo = ctx.get("thresholds", {}).get("warn_speed_ratio_low")
        w_hi = ctx.get("thresholds", {}).get("warn_speed_ratio_high")
        ax_sr.axhline(1.0, color="#666666", ls=":", lw=1.0, label="target (1.0)")
        if w_lo is not None and w_hi is not None:
            ax_sr.axhspan(float(w_lo), float(w_hi), color="#2E8B57", alpha=0.07, zorder=0)
        if min_sr is not None:
            ax_sr.axhline(float(min_sr), color="#C94A4A", ls="--", lw=1.2, label=f"pass threshold ({min_sr})")
            ax_sr.axhspan(0.0, float(min_sr), color="#C94A4A", alpha=0.06, zorder=0)
        if max_sr is not None:
            ax_sr.axhline(float(max_sr), color="#C94A4A", ls="--", lw=1.2)

        ax_p.set_ylim(-10, 118)
        ax_p.set_ylabel("Passed (%)")
        ax_p.set_title(f"Operating Envelope vs {name}")

        ax_sr.set_ylabel("Speed ratio (mean, min–max)")
        ax_sr.set_ylim(bottom=0.0)
        ax_sr.set_xlabel(name)
        ax_sr.set_xticks(xs)
        if not numeric:
            ax_sr.set_xticklabels([str(v) for v in vals], rotation=15 if len(vals) > 4 else 0)

        handles = [Line2D([], [], color=color_map[c], marker="o", ls="-" if connect else "none", ms=6.5, lw=2.0, label=c) for c in controllers]
        handles.append(Line2D([], [], color="#666666", ls=":", lw=1.0, label="target (1.0)"))
        if min_sr is not None or max_sr is not None:
            th_parts = []
            if min_sr is not None:
                th_parts.append(f"min {min_sr}")
            if max_sr is not None:
                th_parts.append(f"max {max_sr}")
            handles.append(Line2D([], [], color="#C94A4A", ls="--", lw=1.2, label=f"pass threshold ({', '.join(th_parts)})"))
        fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.99), ncol=min(len(handles), 5), frameon=False)
        fig.tight_layout(rect=[0, 0, 1, 0.93])
        written.append(_save(fig, fig_dir / f"envelope_{_slug(name)}", fmt))

    return written


# ---------------------------------------------------------------------------
# 3. figures/failure_modes.png : Specific failure mode counts, integer ticks
# ---------------------------------------------------------------------------

def plot_failure_modes(trials_df: pd.DataFrame, fig_dir: Path, fmt: str) -> list[Path]:
    controllers = list(dict.fromkeys(trials_df["controller"].astype(str)))
    failed = trials_df[~trials_df["pass"].astype(bool)].copy()

    fig, ax = plt.subplots(figsize=(max(6.0, 1.9 * len(controllers) + 2.2), 4.0))
    cx = np.arange(len(controllers))

    if failed.empty:
        ax.bar(cx, np.zeros(len(controllers)), width=0.5, color="#2E8B57")
        ax.set_xticks(cx)
        ax.set_xticklabels(controllers, fontsize=9.5, fontweight="bold")
        ax.set_ylim(0, 1)
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_ylabel("Failed trials")
        ax.set_title("Failure Modes by Controller")
        ax.text(0.5, 0.52, f"0 failures across {len(trials_df)} trials", transform=ax.transAxes, ha="center", va="center", fontsize=10.5, fontweight="bold", color="#2E8B57")
        fig.tight_layout()
        return [_save(fig, fig_dir / "failure_modes", fmt)]

    modes = list(dict.fromkeys(m or "other" for m in failed["failure_mode"].fillna("other").astype(str)))
    w = min(0.72 / max(len(modes), 1), 0.26)
    ymax = 1.0
    for j, mode in enumerate(modes):
        counts = np.array([
            int(((failed["controller"] == c) & (failed["failure_mode"].fillna("other").astype(str) == mode)).sum())
            for c in controllers
        ], dtype=float)
        offset = (j - 0.5 * (len(modes) - 1)) * w
        bars = ax.bar(cx + offset, counts, width=w, color=_mode_color(mode, j), edgecolor="white", linewidth=0.7, label=mode)
        ymax = max(ymax, float(counts.max()))
        for b, val in zip(bars, counts):
            if val > 0:
                ax.text(b.get_x() + b.get_width() / 2, val + 0.05 * ymax, f"{int(val)}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    ax.set_xticks(cx)
    ax.set_xticklabels(controllers, fontsize=9.5, fontweight="bold")
    ax.set_ylim(0, ymax * 1.25)
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_ylabel("Failed trials")
    ax.set_title("Failure Modes by Controller")
    ax.legend(frameon=False, loc="upper right", ncol=min(len(modes), 3))
    fig.tight_layout()
    return [_save(fig, fig_dir / "failure_modes", fmt)]


# ---------------------------------------------------------------------------
# 4. figures/health.png : Emitted ONLY if any real-time health check fails
# ---------------------------------------------------------------------------

def plot_health_if_failed(health_df: pd.DataFrame, color_map: dict[str, str], fig_dir: Path, fmt: str) -> list[Path]:
    if health_df.empty or "rt_ok" not in health_df:
        return []
    if bool(health_df["rt_ok"].astype(bool).all()):
        return []

    controllers = list(color_map)
    cx = np.arange(len(controllers))
    fig, axes_arr = plt.subplots(1, 4, figsize=(13.6, 3.8))
    ax_r, ax_g, ax_s, ax_o = axes_arr

    for ax, col, scale, title, ylabel, thresh, take_max in (
        (ax_r, "cmd_rate_ratio", 100.0, "Command Rate Ratio (worst)", "% of expected", 90.0, False),
        (ax_g, "cmd_gap_max", 1000.0, "Max Command Gap (worst)", "ms", 100.0, True),
        (ax_s, "sim_rtf", 1.0, "Achieved Sim RTF (worst)", "× real-time", 0.97, False),
        (ax_o, "sim_overrun_frac", 100.0, "Sim Frame Overruns (worst)", "% of frames", 10.0, True),
    ):
        vals = []
        for c in controllers:
            s = pd.to_numeric(health_df.loc[health_df["controller"] == c, col], errors="coerce").dropna() * scale if col in health_df else pd.Series(dtype=float)
            vals.append(float(s.max() if take_max else s.min()) if len(s) else 0.0)
        bars = ax.bar(cx, vals, width=0.52, color=[color_map[c] for c in controllers], edgecolor="white")
        top = max(vals + [thresh * 1.15, 1.0])
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.03 * top, f"{v:.1f}", ha="center", va="bottom", fontsize=8)
        ax.axhline(thresh, color="#C94A4A", ls="--", lw=1.1, label="health threshold")
        ax.set_ylim(0, top * 1.24)
        ax.set_xticks(cx)
        ax.set_xticklabels(controllers, rotation=15 if len(controllers) > 3 else 0)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.legend(frameon=False, fontsize=7.5)

    fig.suptitle("Real-Time Health Warning (see meta/health.csv)", fontsize=11, fontweight="bold", color="#B91C1C")
    fig.tight_layout()
    return [_save(fig, fig_dir / "health", fmt)]


# ---------------------------------------------------------------------------
# 5. scenarios/<suite>__<scenario>/compare.png : 5-panel scenario comparison
# ---------------------------------------------------------------------------

def _mean_curve(xs_list: list[np.ndarray], ys_list: list[np.ndarray], n_grid: int = 300) -> tuple[np.ndarray, np.ndarray] | None:
    valid = [(x, y) for x, y in zip(xs_list, ys_list) if len(x) >= 2 and x[-1] > x[0]]
    if not valid:
        return None
    lo = max(float(x[0]) for x, _ in valid)
    hi = min(float(x[-1]) for x, _ in valid)
    if hi <= lo:
        return None
    grid = np.linspace(lo, hi, n_grid)
    ys = np.vstack([np.interp(grid, x, y) for x, y in valid])
    return grid, np.mean(ys, axis=0)


def _group_torque_fraction(df: pd.DataFrame, patterns: list[str], limit: float) -> np.ndarray | None:
    import fnmatch

    tau_cols = [c for c in df.columns if c.startswith("tau_")]
    matched = [c for c in tau_cols if any(fnmatch.fnmatch(c.removeprefix("tau_"), pat) for pat in patterns)]
    if not matched or limit <= 0:
        return None
    arr = np.abs(df[matched].to_numpy(dtype=float)) / float(limit)
    return arr.max(axis=1)


def _plot_stance_compare(
    suite: str,
    scenario: str,
    by_ctl: dict[str, list[dict[str, Any]]],
    drive_specs: list[dict[str, Any]],
    ctx: dict[str, Any],
    color_map: dict[str, str],
    settle: float,
    out_path: Path,
    fmt: str,
) -> Path:
    """
    Dedicated 4-panel stance comparison (no wasted distance/speed panels):
      1. Base XY drift (cm) from settled start position.
      2. Height above ground (m) vs time, with cmd_height and fall threshold.
      3. Attitude: terrain-relative roll and pitch (rad) vs time.
      4. Torque as a share of the actuator limit per joint group.
    """
    th = ctx.get("thresholds", {})
    fall_h = float(th.get("fall_height", 0.10))
    rp_lim = float(th.get("rp_limit", 0.35))
    sat_lvl = float(th.get("saturation_level", 0.98))
    sample_df = next(iter(by_ctl.values()))[0]["df"]
    has_torque = any(c.startswith("tau_") for c in sample_df.columns)

    nrows = 4 if has_torque else 3
    fig = plt.figure(figsize=(10.6, 2.55 * nrows + 1.2))
    gs = fig.add_gridspec(nrows, 2, height_ratios=[1.25] + [1.0] * (nrows - 1), hspace=0.42, wspace=0.26)

    ax_xy = fig.add_subplot(gs[0, 0])
    ax_h = fig.add_subplot(gs[0, 1])
    ax_roll = fig.add_subplot(gs[1, 0])
    ax_pitch = fig.add_subplot(gs[1, 1])
    ax_drf_t = fig.add_subplot(gs[2, :])
    ax_tq: list[Axes] = []
    if has_torque:
        n_grp = min(len(drive_specs), 2)
        ax_tq = [fig.add_subplot(gs[3, :])] if n_grp == 1 else [fig.add_subplot(gs[3, 0]), fig.add_subplot(gs[3, 1])]

    for ax in (ax_h, ax_roll, ax_pitch, ax_drf_t):
        ax.axvspan(0.0, settle, color="#888888", alpha=0.10, linewidth=0, zorder=0)

    cmd_h_drawn = False
    max_drift_cm: dict[str, float] = {}
    for ctl, recs in by_ctl.items():
        col = color_map[ctl]
        ts_h, hs, ts_r, rs, ts_p, ps, ts_d, ds = [], [], [], [], [], [], [], []
        for rec in recs:
            df = rec["df"]
            t = df["t"].to_numpy(dtype=float)
            a = t >= settle
            i0 = int(np.argmax(a)) if a.any() else 0
            dx_cm = 100.0 * (df["x"].to_numpy(dtype=float) - float(df["x"].iloc[i0]))
            dy_cm = 100.0 * (df["y"].to_numpy(dtype=float) - float(df["y"].iloc[i0]))
            radial_cm = np.hypot(dx_cm, dy_cm)
            max_drift_cm[ctl] = max(max_drift_cm.get(ctl, 0.0), float(radial_cm[a].max()) if a.any() else 0.0)

            ax_xy.plot(dx_cm[a], dy_cm[a], color=col, lw=1.2, alpha=0.65, zorder=3)
            ax_xy.scatter([dx_cm[-1]], [dy_cm[-1]], s=26, color=col, edgecolors="white", linewidths=0.5, zorder=5)

            hr = df["height_rel"].to_numpy(dtype=float)
            rl = df["roll"].to_numpy(dtype=float)
            pt = df["pitch"].to_numpy(dtype=float)
            ax_h.plot(t, hr, color=col, lw=1.0, alpha=0.38, zorder=3)
            ax_roll.plot(t, rl, color=col, lw=1.0, alpha=0.38, zorder=3)
            ax_pitch.plot(t, pt, color=col, lw=1.0, alpha=0.38, zorder=3)
            ax_drf_t.plot(t, radial_cm, color=col, lw=1.0, alpha=0.38, zorder=3)
            if not cmd_h_drawn and "cmd_height" in df:
                ax_h.plot(t, df["cmd_height"].to_numpy(dtype=float), "--", color="#222222", lw=1.2, zorder=5)
                cmd_h_drawn = True

            ts_h.append(t)
            hs.append(hr)
            ts_r.append(t)
            rs.append(rl)
            ts_p.append(t)
            ps.append(pt)
            ts_d.append(t)
            ds.append(radial_cm)

        for ax, tl, yl in ((ax_h, ts_h, hs), (ax_roll, ts_r, rs), (ax_pitch, ts_p, ps), (ax_drf_t, ts_d, ds)):
            mc = _mean_curve(tl, yl)
            if mc is not None:
                ax.plot(mc[0], mc[1], color=col, lw=2.1, zorder=4)

    ax_xy.scatter([0.0], [0.0], s=55, marker="*", color="#111111", zorder=6)
    ax_xy.set_aspect("equal", adjustable="datalim")
    ax_xy.set_xlabel("Δx (cm)")
    ax_xy.set_ylabel("Δy (cm)")
    ax_xy.set_title("1a. Stance XY Drift (cm)")

    ax_h.axhline(fall_h, color="#C94A4A", ls="--", lw=1.1)
    ax_h.set_xlabel("time (s)")
    ax_h.set_ylabel("height_rel (m)")
    ax_h.set_title("1b. Height Above Ground")

    for ax, title, ylabel in ((ax_roll, "2a. Terrain-Relative Roll", "roll (rad)"), (ax_pitch, "2b. Terrain-Relative Pitch", "pitch (rad)")):
        ax.axhline(rp_lim, color="#C94A4A", ls="--", lw=1.1)
        ax.axhline(-rp_lim, color="#C94A4A", ls="--", lw=1.1)
        ax.set_xlabel("time (s)")
        ax.set_ylabel(ylabel)
        ax.set_title(title)

    ax_drf_t.set_ylim(bottom=0.0)
    ax_drf_t.set_xlabel("time (s)")
    ax_drf_t.set_ylabel("radial drift (cm)")
    ax_drf_t.set_title("3. Radial Drift from Start vs Time")

    if has_torque and ax_tq:
        for g_idx, (ax, spec) in enumerate(zip(ax_tq, drive_specs[: len(ax_tq)])):
            grp = str(spec["group"])
            lim = float(spec["effort_limit"])
            pats = list(spec["patterns"])
            ax.axvspan(0.0, settle, color="#888888", alpha=0.10, linewidth=0, zorder=0)
            sat_notes: list[str] = []
            for ctl, recs in by_ctl.items():
                col = color_map[ctl]
                tt_list, tf_list, sat_pcts = [], [], []
                for rec in recs:
                    df = rec["df"]
                    t = df["t"].to_numpy(dtype=float)
                    frac = _group_torque_fraction(df=df, patterns=pats, limit=lim)
                    if frac is None:
                        continue
                    ax.plot(t, frac, color=col, lw=0.9, alpha=0.35, zorder=3)
                    tt_list.append(t)
                    tf_list.append(frac)
                    a = t >= settle
                    if a.any():
                        sat_pcts.append(100.0 * float((frac[a] >= sat_lvl).mean()))
                mf = _mean_curve(tt_list, tf_list)
                if mf is not None:
                    ax.plot(mf[0], mf[1], color=col, lw=2.0, zorder=4)
                if sat_pcts:
                    sat_notes.append(f"{ctl}: {np.mean(sat_pcts):.1f}% at limit")
            ax.axhline(1.0, color="#B91C1C", ls="-", lw=1.5, zorder=5)
            ax.set_ylim(0.0, 1.26)
            ax.set_xlabel("time (s)")
            ax.set_ylabel("|tau| / limit")
            nice_grp = "Hip / Thigh" if grp == "hip_thigh" else grp.replace("_", " ").title()
            ax.set_title(f"4{'ab'[g_idx] if len(ax_tq) > 1 else ''}. {nice_grp} Torque (limit {lim:g} N·m)")
            if sat_notes:
                ax.text(
                    0.02, 0.96, " | ".join(sat_notes), transform=ax.transAxes,
                    ha="left", va="top", fontsize=7.6,
                    bbox={"facecolor": "white", "alpha": 0.9, "edgecolor": "#dddddd", "pad": 2.5},
                )

    handles = [Line2D([], [], color=color_map[c], lw=2.2, label=f"{c} (max drift {max_drift_cm.get(c, 0.0):.1f} cm)") for c in by_ctl]
    handles += [
        Line2D([], [], color="#555", lw=1.0, alpha=0.5, label="thin: per seed / thick: mean"),
        Line2D([], [], color="#222", ls="--", lw=1.2, label="cmd height"),
        Line2D([], [], color="#C94A4A", ls="--", lw=1.2, label="pass threshold"),
        Line2D([], [], color="#B91C1C", ls="-", lw=1.5, label="actuator limit"),
    ]
    seeds_all = sorted({int(r["seed"]) for recs in by_ctl.values() for r in recs})
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.985), ncol=min(len(handles), 3), frameon=False, fontsize=8.0)
    fig.suptitle(f"Stance Compare : {suite} / {scenario}  (seeds: {', '.join(str(s) for s in seeds_all)})", fontsize=11.5, fontweight="bold", y=1.015)
    fig.subplots_adjust(top=0.905)
    return _save(fig, out_path, fmt)


def plot_scenario_compare(
    suite: str,
    scenario: str,
    sub_df: pd.DataFrame,
    sources: dict[str, tuple[Path, str]],
    ctx: dict[str, Any],
    color_map: dict[str, str],
    out_path: Path,
    fmt: str,
) -> Path | None:
    """
    5-panel scenario comparison across all controllers and all seeds (thin line per seed, thick line for mean):
      1. Top-down path on the terrain height map, with stop / fall markers.
      2. Ground height and base height against distance travelled.
      3. Forward speed smoothed over a gait cycle, against the command.
      4. Heading error and lateral drift.
      5. Torque as a share of the actuator limit per joint group, with time at the limit.
    """
    scen_key = f"{suite}__{scenario}"
    gait_win = float(ctx.get("thresholds", {}).get("gait_window", 0.45))
    settle = float(ctx.get("settle", 1.0))
    transient = float(ctx.get("thresholds", {}).get("transient", 1.0))
    sat_lvl = float(ctx.get("thresholds", {}).get("saturation_level", 0.98))
    pass_rules = ctx.get("pass", {})

    # Load all traces grouped by controller -> list of seed records
    by_ctl: dict[str, list[dict[str, Any]]] = {}
    scene_paths: list[tuple[int, Path]] = []
    drive_specs: list[dict[str, Any]] = []

    for _, row in sub_df.iterrows():
        ctl = str(row["controller"])
        if ctl not in sources:
            continue
        folder, raw_ctl = sources[ctl]
        seed = int(row["seed"])
        trace_rel = str(row.get("trace_file") or f"scenarios/{scen_key}/{raw_ctl}__s{seed}.csv.gz")
        trace_p = folder / trace_rel
        if not trace_p.is_file():
            continue
        meta_p = folder / "meta" / "trials" / f"{scen_key}__{raw_ctl}__s{seed}.json"
        tr = read_trial_trace(trace_path=trace_p, meta_path=meta_p)
        if tr["df"].empty:
            continue
        meta = tr["meta"]
        if not drive_specs and meta.get("drive_specs"):
            drive_specs = list(meta["drive_specs"])
        if meta.get("scene_cfg"):
            sp = Path(meta["scene_cfg"]) if Path(meta["scene_cfg"]).is_absolute() else folder / meta["scene_cfg"]
            if sp.is_file() and all(sp != p for _, p in scene_paths):
                scene_paths.append((seed, sp))
        if meta.get("profile", {}).get("settle") is not None:
            settle = float(meta["profile"]["settle"])

        by_ctl.setdefault(ctl, []).append({
            "seed": seed,
            "row": row,
            "df": tr["df"],
            "events": tr["events"],
            "meta": meta,
        })

    if not by_ctl:
        return None

    # Default Go2 drive specs fallback if meta lacked drive_specs
    if not drive_specs:
        drive_specs = [
            {"group": "hip_thigh", "patterns": ["*_hip_joint", "*_thigh_joint"], "effort_limit": 23.7},
            {"group": "calf", "patterns": ["*_calf_joint"], "effort_limit": 45.43},
        ]

    # Determine whether row 4 (heading/drift) and row 5 (torque) have non-constant/available data
    sample_df = next(iter(by_ctl.values()))[0]["df"]
    has_heading = "yaw" in sample_df.columns
    has_torque = any(c.startswith("tau_") for c in sample_df.columns)
    is_stance = bool((sub_df["category"].astype(str) == "stance").all()) if "category" in sub_df else False
    if is_stance:
        return _plot_stance_compare(
            suite=suite, scenario=scenario, by_ctl=by_ctl, drive_specs=drive_specs,
            ctx=ctx, color_map=color_map, settle=settle, out_path=out_path, fmt=fmt,
        )

    row_specs = ["path", "elev", "speed"]
    if has_heading:
        row_specs.append("heading_drift")
    if has_torque:
        row_specs.append("torque")

    height_ratios = [1.55 if r == "path" else 1.0 for r in row_specs]
    fig = plt.figure(figsize=(10.8, 2.55 * len(row_specs) + 1.4))
    gs = fig.add_gridspec(len(row_specs), 2, height_ratios=height_ratios, hspace=0.40, wspace=0.26)

    gs_path = gs[0, :].subgridspec(1, 2, width_ratios=[42, 1], wspace=0.025)
    ax_path = fig.add_subplot(gs_path[0, 0])
    ax_cbar = fig.add_subplot(gs_path[0, 1])
    ax_cbar.set_visible(False)
    ax_elev = fig.add_subplot(gs[1, :])
    ax_spd = fig.add_subplot(gs[2, :])
    next_row = 3
    ax_hdg = ax_drf = None
    if has_heading:
        ax_hdg = fig.add_subplot(gs[next_row, 0])
        ax_drf = fig.add_subplot(gs[next_row, 1])
        next_row += 1
    ax_tq: list[Axes] = []
    if has_torque:
        n_grp = min(len(drive_specs), 2)
        if n_grp == 1:
            ax_tq = [fig.add_subplot(gs[next_row, :])]
        else:
            ax_tq = [fig.add_subplot(gs[next_row, 0]), fig.add_subplot(gs[next_row, 1])]

    # ------------------------------------------------------------------
    # Panel 1: Top-down path on terrain height map, with stop / fall markers
    # When seeds use different terrain heightfields, show ONLY the representative seed on its matching map
    # (never plot a trajectory on another seed's terrain). Panels 2-5 still aggregate all seeds.
    # ------------------------------------------------------------------
    multi_terrain = len(scene_paths) > 1
    rep_seed = scene_paths[0][0] if scene_paths else None
    path_recs_by_ctl: dict[str, list[dict[str, Any]]] = {
        ctl: ([r for r in recs if r["seed"] == rep_seed] if multi_terrain and rep_seed is not None else recs)
        for ctl, recs in by_ctl.items()
    }
    if not any(path_recs_by_ctl.values()):
        path_recs_by_ctl = by_ctl

    all_x = np.concatenate([rec["df"]["x"].to_numpy(dtype=float) for recs in path_recs_by_ctl.values() for rec in recs])
    all_y = np.concatenate([rec["df"]["y"].to_numpy(dtype=float) for recs in path_recs_by_ctl.values() for rec in recs])
    x_lo, x_hi = float(np.min(all_x)) - 0.45, float(np.max(all_x)) + 0.55
    y_lo, y_hi = float(np.min(all_y)) - 0.55, float(np.max(all_y)) + 0.55
    if (y_hi - y_lo) < 1.2:
        ym = 0.5 * (y_lo + y_hi)
        y_lo, y_hi = ym - 0.65, ym + 0.65

    terrain_bg_note = ""
    if scene_paths:
        bg_seed, bg_scene = scene_paths[0]
        tgrid = _try_load_terrain_grid(bg_scene)
        if tgrid is not None:
            h_grid, hx, hy = tgrid
            xs_g = np.linspace(-hx, hx, h_grid.shape[1])
            ys_g = np.linspace(-hy, hy, h_grid.shape[0])
            pad_x = max(1.5, 0.35 * (x_hi - x_lo))
            pad_y = max(1.0, 0.35 * (y_hi - y_lo))
            ix0 = max(int(np.searchsorted(xs_g, x_lo - pad_x)) - 1, 0)
            ix1 = min(int(np.searchsorted(xs_g, x_hi + pad_x)) + 1, len(xs_g))
            iy0 = max(int(np.searchsorted(ys_g, y_lo - pad_y)) - 1, 0)
            iy1 = min(int(np.searchsorted(ys_g, y_hi + pad_y)) + 1, len(ys_g))
            sub_h = h_grid[iy0:iy1, ix0:ix1]
            if sub_h.size > 4 and float(np.ptp(sub_h)) > 1.0e-4:
                im = ax_path.imshow(
                    sub_h,
                    origin="lower",
                    extent=[xs_g[ix0], xs_g[ix1 - 1], ys_g[iy0], ys_g[iy1 - 1]],
                    cmap="terrain",
                    alpha=0.42,
                    aspect="equal",
                    zorder=0,
                )
                ax_path.contour(
                    xs_g[ix0:ix1], ys_g[iy0:iy1], sub_h,
                    levels=8, colors="#444444", linewidths=0.5, alpha=0.45, zorder=1,
                )
                ax_cbar.set_visible(True)
                cbar = fig.colorbar(im, cax=ax_cbar)
                cbar.set_label("ground z (m)", fontsize=7.5)
                if multi_terrain:
                    terrain_bg_note = f" (seed {bg_seed} only; {len(scene_paths)} terrains in panels 2–5)"

    has_stop_marker = False
    has_fall_marker = False
    dist_by_ctl: dict[str, list[float]] = {}
    for ctl, recs in by_ctl.items():
        for rec in recs:
            d_val = pd.to_numeric(rec["row"].get("distance", np.nan), errors="coerce")
            if np.isfinite(d_val):
                dist_by_ctl.setdefault(ctl, []).append(float(d_val))

    for ctl, recs in path_recs_by_ctl.items():
        col = color_map[ctl]
        xs_c, ys_c = [], []
        single_path = len(recs) == 1
        for rec in recs:
            df = rec["df"]
            row = rec["row"]
            x = df["x"].to_numpy(dtype=float)
            y = df["y"].to_numpy(dtype=float)
            t = df["t"].to_numpy(dtype=float)
            ax_path.plot(x, y, color=col, lw=2.3 if single_path else 1.0, alpha=1.0 if single_path else 0.45, zorder=4 if single_path else 3)
            ax_path.scatter([x[0]], [y[0]], s=55, marker="*", color="#111111", zorder=6)

            # Stop / stall marker
            st_t = pd.to_numeric(row.get("stall_time", np.nan), errors="coerce")
            mode = str(row.get("failure_mode", "") or "")
            if mode == "stall" or np.isfinite(st_t):
                has_stop_marker = True
                si = int(np.argmin(np.abs(t - float(st_t)))) if np.isfinite(st_t) else (len(x) - 1)
                ax_path.scatter([x[si]], [y[si]], s=52, marker="s", color=col, edgecolors="#111", linewidths=0.9, zorder=7)
            else:
                ax_path.scatter([x[-1]], [y[-1]], s=28, color=col, edgecolors="white", linewidths=0.6, zorder=5)

            # Fall marker
            if bool(row.get("fell", False)):
                has_fall_marker = True
                ax_path.scatter([x[-1]], [y[-1]], s=70, marker="X", color="#C94A4A", edgecolors="white", linewidths=0.7, zorder=8)

            xs_c.append((t, x))
            ys_c.append((t, y))

        if not single_path:
            mx = _mean_curve([p[0] for p in xs_c], [p[1] for p in xs_c])
            my = _mean_curve([p[0] for p in ys_c], [p[1] for p in ys_c])
            if mx is not None and my is not None:
                ax_path.plot(mx[1], my[1], color=col, lw=2.3, zorder=4)

    ax_path.set_xlim(x_lo, x_hi)
    ax_path.set_ylim(y_lo, y_hi)
    ax_path.set_aspect("equal", adjustable="datalim")
    ax_path.set_xlabel("x (m)")
    ax_path.set_ylabel("y (m)")
    ax_path.set_title(f"1. Top-Down Path on Terrain Height Map{terrain_bg_note}")

    # ------------------------------------------------------------------
    # Panel 2: Ground height and base height against distance travelled
    # ------------------------------------------------------------------
    for ctl, recs in by_ctl.items():
        col = color_map[ctl]
        ds_list, zs_list, gz_list = [], [], []
        for rec in recs:
            df = rec["df"]
            t = df["t"].to_numpy(dtype=float)
            a = t >= settle
            if not a.any():
                continue
            d = df["dist"].to_numpy(dtype=float)[a] if "dist" in df else np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(df["x"].to_numpy()[a]), np.diff(df["y"].to_numpy()[a])))])
            z = df["z"].to_numpy(dtype=float)[a]
            gz = df["ground_z"].to_numpy(dtype=float)[a]
            ax_elev.plot(d, z, color=col, lw=1.0, alpha=0.38, zorder=3)
            ax_elev.plot(d, gz, color=col, ls="--", lw=0.9, alpha=0.35, zorder=2)
            ds_list.append(d)
            zs_list.append(z)
            gz_list.append(gz)
        mz = _mean_curve(ds_list, zs_list)
        mg = _mean_curve(ds_list, gz_list)
        if mz is not None:
            ax_elev.plot(mz[0], mz[1], color=col, lw=2.2, zorder=4)
        if mg is not None:
            ax_elev.plot(mg[0], mg[1], color=col, ls="--", lw=1.5, alpha=0.85, zorder=3)

    ax_elev.set_xlabel("distance travelled (m)")
    ax_elev.set_ylabel("elevation (m)")
    ax_elev.set_title("2. Base Height (solid) & Ground Height (dashed) vs Distance Travelled")

    # ------------------------------------------------------------------
    # Panel 3: Forward speed smoothed over a gait cycle vs command
    # ------------------------------------------------------------------
    ax_spd.axvspan(0.0, settle + transient, color="#888888", alpha=0.10, linewidth=0, zorder=0)
    cmd_plotted = False
    cmd_vx_ss = 0.0
    for ctl, recs in by_ctl.items():
        col = color_map[ctl]
        ts_list, vs_list = [], []
        for rec in recs:
            df = rec["df"]
            t = df["t"].to_numpy(dtype=float)
            vx_s = _moving_average(t=t, x=df["vx_h"].to_numpy(dtype=float), window_s=gait_win)
            ax_spd.plot(t, vx_s, color=col, lw=1.0, alpha=0.38, zorder=3)
            ts_list.append(t)
            vs_list.append(vx_s)
            if not cmd_plotted and "cmd_vx" in df:
                cvx = df["cmd_vx"].to_numpy(dtype=float)
                ax_spd.plot(t, cvx, "--", color="#222222", lw=1.3, zorder=5, label="cmd vx")
                st_m = t >= settle + transient
                if st_m.any():
                    cmd_vx_ss = float(np.mean(cvx[st_m]))
                cmd_plotted = True
        mv = _mean_curve(ts_list, vs_list)
        if mv is not None:
            ax_spd.plot(mv[0], mv[1], color=col, lw=2.2, zorder=4)

    if not is_stance and abs(cmd_vx_ss) >= 0.05:
        min_sr = pass_rules.get("min_speed_ratio")
        max_sr = pass_rules.get("max_speed_ratio")
        if min_sr is not None:
            th_lo = float(min_sr) * cmd_vx_ss
            ax_spd.axhline(th_lo, color="#C94A4A", ls="--", lw=1.1, label="pass threshold")
        if max_sr is not None:
            th_hi = float(max_sr) * cmd_vx_ss
            ax_spd.axhline(th_hi, color="#C94A4A", ls="--", lw=1.1)
    ax_spd.set_xlabel("time (s)")
    ax_spd.set_ylabel("vx smooth (m/s)")
    ax_spd.set_title(f"3. Forward Speed (smoothed {gait_win:.2f} s gait window) vs Command")

    # ------------------------------------------------------------------
    # Panel 4: Heading error and lateral drift
    # ------------------------------------------------------------------
    if has_heading and ax_hdg is not None and ax_drf is not None:
        for ax in (ax_hdg, ax_drf):
            ax.axvspan(0.0, settle, color="#888888", alpha=0.10, linewidth=0, zorder=0)
        for ctl, recs in by_ctl.items():
            col = color_map[ctl]
            th_list, he_list, dr_list = [], [], []
            for rec in recs:
                df = rec["df"]
                t = df["t"].to_numpy(dtype=float)
                a = t >= settle
                if not a.any():
                    continue
                i0 = int(np.argmax(a))
                yaw_u = np.unwrap(df["yaw"].to_numpy(dtype=float))
                psi0 = float(yaw_u[i0])
                herr = yaw_u - psi0

                mvx = float(np.mean(df["cmd_vx"].to_numpy(dtype=float)[a])) if "cmd_vx" in df else 0.0
                mvy = float(np.mean(df["cmd_vy"].to_numpy(dtype=float)[a])) if "cmd_vy" in df else 0.0
                theta_cmd = psi0 + (math.atan2(mvy, mvx) if math.hypot(mvx, mvy) > 1.0e-6 else 0.0)
                dx = df["x"].to_numpy(dtype=float) - float(df["x"].iloc[i0])
                dy = df["y"].to_numpy(dtype=float) - float(df["y"].iloc[i0])
                drift = -dx * math.sin(theta_cmd) + dy * math.cos(theta_cmd)

                ax_hdg.plot(t, herr, color=col, lw=1.0, alpha=0.38, zorder=3)
                ax_drf.plot(t, drift, color=col, lw=1.0, alpha=0.38, zorder=3)
                th_list.append(t)
                he_list.append(herr)
                dr_list.append(drift)
            mh = _mean_curve(th_list, he_list)
            md = _mean_curve(th_list, dr_list)
            if mh is not None:
                ax_hdg.plot(mh[0], mh[1], color=col, lw=2.1, zorder=4)
            if md is not None:
                ax_drf.plot(md[0], md[1], color=col, lw=2.1, zorder=4)

        max_h = pass_rules.get("max_heading_err")
        if max_h is not None:
            ax_hdg.axhline(float(max_h), color="#C94A4A", ls="--", lw=1.1)
            ax_hdg.axhline(-float(max_h), color="#C94A4A", ls="--", lw=1.1)
        max_d = pass_rules.get("max_drift")
        if max_d is not None:
            ax_drf.axhline(float(max_d), color="#C94A4A", ls="--", lw=1.1)
            ax_drf.axhline(-float(max_d), color="#C94A4A", ls="--", lw=1.1)

        ax_hdg.set_xlabel("time (s)")
        ax_hdg.set_ylabel("heading error (rad)")
        ax_hdg.set_title("4a. Heading Error")
        ax_drf.set_xlabel("time (s)")
        ax_drf.set_ylabel("lateral drift (m)")
        ax_drf.set_title("4b. Lateral Drift from Commanded Line")

    # ------------------------------------------------------------------
    # Panel 5: Torque as share of actuator limit per joint group + time at limit
    # ------------------------------------------------------------------
    if has_torque and ax_tq:
        for g_idx, (ax, spec) in enumerate(zip(ax_tq, drive_specs[: len(ax_tq)])):
            grp = str(spec["group"])
            lim = float(spec["effort_limit"])
            pats = list(spec["patterns"])
            ax.axvspan(0.0, settle, color="#888888", alpha=0.10, linewidth=0, zorder=0)

            sat_notes: list[str] = []
            for ctl, recs in by_ctl.items():
                col = color_map[ctl]
                tt_list, tf_list, sat_pcts = [], [], []
                for rec in recs:
                    df = rec["df"]
                    t = df["t"].to_numpy(dtype=float)
                    frac = _group_torque_fraction(df=df, patterns=pats, limit=lim)
                    if frac is None:
                        continue
                    ax.plot(t, frac, color=col, lw=0.9, alpha=0.35, zorder=3)
                    tt_list.append(t)
                    tf_list.append(frac)
                    a = t >= settle
                    if a.any():
                        sat_pcts.append(100.0 * float((frac[a] >= sat_lvl).mean()))
                mf = _mean_curve(tt_list, tf_list)
                if mf is not None:
                    ax.plot(mf[0], mf[1], color=col, lw=2.0, zorder=4)
                if sat_pcts:
                    sat_notes.append(f"{ctl}: {np.mean(sat_pcts):.1f}% at limit")

            # SOLID line for actuator limit (distinct from dashed pass threshold!)
            ax.axhline(1.0, color="#B91C1C", ls="-", lw=1.5, zorder=5)
            ax.set_ylim(0.0, 1.26)
            ax.set_xlabel("time (s)")
            ax.set_ylabel("|tau| / limit")
            nice_grp = "Hip / Thigh" if grp == "hip_thigh" else grp.replace("_", " ").title()
            ax.set_title(f"5{'ab'[g_idx] if len(ax_tq) > 1 else ''}. {nice_grp} Torque (limit {lim:g} N·m)")
            if sat_notes:
                ax.text(
                    0.02, 0.96, " | ".join(sat_notes), transform=ax.transAxes,
                    ha="left", va="top", fontsize=7.6,
                    bbox={"facecolor": "white", "alpha": 0.9, "edgecolor": "#dddddd", "pad": 2.5},
                )

    # ---- Top shared legend ----
    handles: list[Any] = []
    for ctl in by_ctl:
        d_vals = dist_by_ctl.get(ctl, [])
        d_txt = f" (mean {np.mean(d_vals):.2f} m)" if d_vals else ""
        handles.append(Line2D([], [], color=color_map[ctl], lw=2.2, label=f"{ctl}{d_txt}"))
    handles += [
        Line2D([], [], color="#555", lw=1.0, alpha=0.5, label="thin: per seed / thick: mean"),
        Line2D([], [], color="#222", ls="--", lw=1.3, label="cmd vx"),
        Line2D([], [], color="#C94A4A", ls="--", lw=1.2, label="pass threshold"),
        Line2D([], [], color="#B91C1C", ls="-", lw=1.5, label="actuator limit"),
    ]
    if has_stop_marker:
        handles.append(Line2D([], [], marker="s", color="w", markerfacecolor="#555", markeredgecolor="#111", ms=6, label="stall / stop"))
    if has_fall_marker:
        handles.append(Line2D([], [], marker="X", color="w", markerfacecolor="#C94A4A", ms=7, label="fall"))

    seeds_all = sorted({int(r["seed"]) for recs in by_ctl.values() for r in recs})
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.985), ncol=min(len(handles), 4), frameon=False, fontsize=8.0)
    fig.suptitle(f"Scenario Compare : {suite} / {scenario}  (seeds: {', '.join(str(s) for s in seeds_all)})", fontsize=11.5, fontweight="bold", y=1.015)
    fig.subplots_adjust(top=0.915)
    return _save(fig, out_path, fmt)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def generate_plots(
    dirs: list[Path],
    out_root: Path | None = None,
    kinds: list[str] | None = None,
    scenario: str | None = None,
    seed: int | None = None,
    controller: str | None = None,
    fmt: str = "png",
) -> list[Path]:
    """
    Generates run-level and per-scenario plots.
    When --scenario is provided, renders an on-request filtered compare plot without rewriting run-level figures.
    """
    resolved_dirs = [_resolve_run_dir(d) for d in dirs]
    trials_df, summary_df, health_df, sources, ctx = _load_runs(dirs=resolved_dirs)
    _, color_map = _controller_colors(trials_df)
    root = out_root if out_root is not None else resolved_dirs[0]

    # On-request filtered scenario / seed / controller plot
    if scenario is not None:
        sub = trials_df[
            (trials_df["scenario"].astype(str) == scenario)
            | ((trials_df["suite"].astype(str) + "__" + trials_df["scenario"].astype(str)) == scenario)
        ].copy()
        if seed is not None:
            sub = sub[sub["seed"].astype(int) == int(seed)]
        if controller is not None:
            sub = sub[sub["controller"].astype(str) == controller]
        if sub.empty:
            raise ValueError(f"no trials matched scenario={scenario!r}, seed={seed!r}, controller={controller!r}")
        st = str(sub["suite"].iloc[0])
        sc = str(sub["scenario"].iloc[0])
        suffix = ""
        if seed is not None:
            suffix += f"_s{int(seed)}"
        if controller is not None:
            suffix += f"_{_slug(controller)}"
        out_p = root / "scenarios" / f"{st}__{sc}" / f"compare{suffix}"
        p = plot_scenario_compare(
            suite=st, scenario=sc, sub_df=sub, sources=sources, ctx=ctx,
            color_map=color_map, out_path=out_p, fmt=fmt,
        )
        return [p] if p is not None else []

    fig_dir = root / "figures"
    selected = list(kinds) if kinds else list(ALL_KINDS)
    written: list[Path] = []

    for kind in selected:
        if kind == "overview":
            written += plot_overview(trials_df=trials_df, summary_df=summary_df, health_df=health_df, ctx=ctx, out_root=root, fmt=fmt)
        elif kind == "survival":
            written += plot_survival(trials_df=trials_df, color_map=color_map, fig_dir=fig_dir, fmt=fmt)
        elif kind == "envelope":
            written += plot_envelopes(trials_df=trials_df, ctx=ctx, color_map=color_map, fig_dir=fig_dir, fmt=fmt)
        elif kind == "failures":
            written += plot_failure_modes(trials_df=trials_df, fig_dir=fig_dir, fmt=fmt)
        elif kind == "health":
            written += plot_health_if_failed(health_df=health_df, color_map=color_map, fig_dir=fig_dir, fmt=fmt)
        elif kind in ("compare", "scenario"):
            scen_keys = list(dict.fromkeys(zip(trials_df["suite"].astype(str), trials_df["scenario"].astype(str))))
            for st, sc in scen_keys:
                sub = trials_df[(trials_df["suite"].astype(str) == st) & (trials_df["scenario"].astype(str) == sc)]
                out_p = root / "scenarios" / f"{st}__{sc}" / "compare"
                p = plot_scenario_compare(
                    suite=st, scenario=sc, sub_df=sub, sources=sources, ctx=ctx,
                    color_map=color_map, out_path=out_p, fmt=fmt,
                )
                if p is not None:
                    written.append(p)
        elif kind == "video":
            from newtonian_benchmarks.modules.video import render_compare_videos

            for d in resolved_dirs:
                written += render_compare_videos(out=d, mode="auto", overwrite=True)
        else:
            raise ValueError(f"unknown plot kind {kind!r}; expected subset of {ALL_KINDS + ('video',)}")

    return written


def parse_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Offline plotting suite for newtonian_benchmarks (no ROS required)")
    ap.add_argument("dirs", nargs="+", help="one or more benchmark results folders (default 'results' resolves results/latest)")
    ap.add_argument("--out", default=None, help="output root folder (default: <first_dir>)")
    ap.add_argument("--kinds", default=",".join(ALL_KINDS), help=f"comma-separated plot kinds (default: {','.join(ALL_KINDS)})")
    ap.add_argument("--scenario", default=None, help="render on-request compare plot for one scenario (name or suite__scenario)")
    ap.add_argument("--seed", type=int, default=None, help="optional seed filter (used with --scenario)")
    ap.add_argument("--controller", default=None, help="optional controller filter (used with --scenario)")
    ap.add_argument("--format", dest="fmt", choices=("png", "pdf", "svg"), default="png", help="output image format")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_arguments(argv)
    dirs = [Path(d) for d in args.dirs]
    out_root = Path(args.out) if args.out else None
    kinds = [k.strip() for k in args.kinds.split(",") if k.strip()]

    written = generate_plots(
        dirs=dirs,
        out_root=out_root,
        kinds=kinds,
        scenario=args.scenario,
        seed=args.seed,
        controller=args.controller,
        fmt=args.fmt,
    )
    target_root = out_root if out_root is not None else _resolve_run_dir(dirs[0])
    print(f"wrote {len(written)} output(s) under {target_root}")
    for p in written:
        print(f"  {p}")


if __name__ == "__main__":
    main()
