
from __future__ import annotations

from typing import TYPE_CHECKING, Any

import json
import time
from pathlib import Path

import numpy as np
import yaml

from newtonian_benchmarks.modules import metrics
from newtonian_benchmarks.modules.config import scene_params
from newtonian_benchmarks.modules.runner.processes import Process, expand_environment
from newtonian_benchmarks.modules.scene import TerrainSurface, extract_effort_limits, find_pushes, resolve_parameters, to_request
from newtonian_benchmarks.modules.sweep import COMMAND_KEYS
from newtonian_benchmarks.modules.traces import dump_json, write_trial_trace


def _with_namespace(cmd: list[str], namespace: str) -> list[str]:
    """
    Appends ROS 2 namespace remapping ('__ns:=/<namespace>') to 'cmd' when 'namespace' is non-empty and not already set.
    """
    ns = namespace.strip("/")
    if not ns or any("__ns:=" in arg for arg in cmd):
        return list(cmd)
    if "--ros-args" in cmd:
        return [*cmd, "-r", f"__ns:=/{ns}"]
    return [*cmd, "--ros-args", "-r", f"__ns:=/{ns}"]

if TYPE_CHECKING:
    from newtonian_benchmarks.node import BenchmarkNode


class Session:
    """
    Simulator, auxiliary stack nodes (e.g. estimators), and controller of one scene.
    """

    def __init__(self, suite: dict[str, Any], scene_cfg: Path, out: Path, env: dict[str, str], node: BenchmarkNode, tag: str) -> None:
        """
        Starts the simulator and loads the scene's TerrainSurface.
        """
        self.suite = suite
        self.scene_cfg = Path(scene_cfg)
        self.namespace = str(suite["robot_profile"].get("namespace", "")).strip("/")
        self.ctl: dict[str, Any] = {}
        self.rtf_used = 1.0 if suite.get("rtf", 1.0) == "auto" else float(suite.get("rtf", 1.0))
        self.out = out
        self.env = env
        self.node = node
        self.tag = tag
        self.ctl_proc: Process | None = None
        self.aux_procs: dict[str, tuple[dict[str, Any], Process]] = {}
        self.calibration: list[dict[str, Any]] = []

        # precompute terrain surface and drive effort limits once per scene
        self.surface = TerrainSurface.from_scene(self.scene_cfg)
        self.drive_specs = extract_effort_limits(self.scene_cfg)
        self.node.set_terrain(self.surface)

        # simulator : its process, and the sensors that may get latency (not the ground truth)
        cmd = _with_namespace(["ros2", "run", "newtonian", "sim", "--ros-args", "--params-file", str(scene_cfg)], self.namespace)
        self.sim = Process(cmd, out / "meta" / "logs" / f"{tag}_sim.log", env)
        params = scene_params(yaml.safe_load(scene_cfg.read_text()))
        truth = suite["robot_profile"]["topics"]["ground_truth"]
        self.sensors = [name for name, sensor in params.get("sensors", {}).items() if sensor.get("topic", name) != truth]

        t0 = time.monotonic()
        while not node.configure_cli.service_is_ready():
            if not self.sim.is_alive():
                raise RuntimeError(f"simulator exited, see {self.sim.log}")
            if time.monotonic() - t0 > 90.0:
                raise TimeoutError(f"service {node.configure_cli.srv_name} not available, see {self.sim.log}")
            time.sleep(0.2)

        info = node.configure({"query": "info"}, timeout=90.0)
        self.frame_rate = float(info["frame_rate"])
        self.mass = float(info["mass"])
        self.gravity = float(info["gravity"])
        self.height = float(suite["trial"]["height"])

    def start(self, ctl: dict[str, Any]) -> None:
        """
        Starts the controller stack 'ctl' and calibrates the real-time factor when 'rtf' is 'auto'.
        """
        self.ctl = ctl
        self.node.set_command_topic(topic=ctl["command"]["topic"])
        self._start_stack(seed=int(self.suite.get("seeds", [42])[0]))

        if self.suite.get("rtf", 1.0) == "auto":
            self.rtf_used = self._calibrate(candidates=self.suite.get("rtf_candidates", [1.0, 1.25, 1.5, 2.0, 3.0, 4.0]))
            self.node.get_logger().info(f"[{self.tag}] {ctl['name']} : real-time factor {self.rtf_used} ; probes {json.dumps(self.calibration)}")
            dump_json(self.out / "meta" / "logs" / f"calibration_{self.tag}_{ctl['name']}.json", {"rtf": self.rtf_used, "probes": self.calibration})
        else:
            self.rtf_used = float(self.suite.get("rtf", 1.0))

    def run(self, t: dict[str, Any]) -> dict[str, Any]:
        """
        Runs one trial and returns its metrics.
        """
        node = self.node
        cfg = t.get("cfg", self.suite)
        params = resolve_parameters(params={**cfg.get("trial", {}), **t["params"]}, mass=self.mass, height=self.height, gravity=self.gravity)
        settle = float(params.get("settle", 1.0))
        duration = float(params.get("duration", 8.0))
        rtf = float(params.get("rtf", self.rtf_used))
        seed = int(t["seed"])

        # restart controller and/or auxiliary nodes configured with reset='restart'
        self._reset_stack_processes(seed=seed)

        # scene : reset, physics, pushes, latency, seed ; timing starts again
        latency_mode = str(cfg.get("latency_mode", self.suite.get("latency_mode", "add")))
        req = to_request(params=params, sensors=self.sensors, latency_mode=latency_mode)
        req["seed"] = seed
        req["timing"] = True
        req.setdefault("rtf", rtf)
        node.configure(req)

        # wait for simulator warm-up, ensure clock restarted on the new trial timeline, reset estimators, and discard warm-up timing
        self._wait_warmup()
        self._wait_post_warmup_clock()
        self._call_reset_services()
        node.configure({"timing": True})

        # command profile and recording with per-trial thresholds
        thresholds = {**cfg.get("thresholds", {}), "cmd_period": 1.0 / float(self.ctl["rate_hz"]) if self.ctl.get("rate_hz") else None}
        profile = {k: params[k] for k in COMMAND_KEYS if k in params}
        profile["settle"] = settle
        profile.setdefault("height", self.height)
        node.start(
            profile=profile,
            duration=duration,
            fall_tilt=float(thresholds.get("fall_tilt", metrics.DEFAULTS["fall_tilt"])),
            fall_height=float(thresholds.get("fall_height", metrics.DEFAULTS["fall_height"])),
        )

        wall0 = time.monotonic()
        limit = duration / rtf * 3.0 + 30.0
        status = "ok"
        while not node.done:
            time.sleep(0.02)

            if time.monotonic() - wall0 > limit:
                status = "timeout"
                break
            if not self.sim.is_alive():
                status = "sim_died"
                break
            if self.ctl_proc is not None and not self.ctl_proc.is_alive():
                status = "controller_died"
                break
            dead_aux = next((name for name, (_, proc) in self.aux_procs.items() if not proc.is_alive()), None)
            if dead_aux is not None:
                status = f"node_died:{dead_aux}"
                break
        node.stop()

        # records, timing, and unified metric evaluation
        timing = node.configure({"timing": True}).get("timing", {}) if status == "ok" else {}
        odom = np.array(node.odom, dtype=float).reshape(-1, 14)
        cmd_rx = np.array(node.cmd_rx, dtype=float).reshape(-1, 2)
        pushes = [{"at": float(p.get("at", 3.0)), "duration": float(p.get("duration", 0.2)), "dir": str(p.get("dir", ""))} for p in find_pushes(params=params)]

        m, ctx = metrics.evaluate_trial(
            odom=odom,
            js=node.js,
            cmd_rx=cmd_rx,
            profile=profile,
            duration=duration,
            pushes=pushes,
            timing=timing,
            rtf=rtf,
            thresholds=thresholds,
            rule=cfg.get("pass", {}),
            status=status,
            frame_rate=self.frame_rate,
            surface=self.surface,
            js_names=node.js_names,
            drive_specs=self.drive_specs,
        )
        m["wall_s"] = time.monotonic() - wall0
        m["clock_jumps"] = node.clock_jumped_back

        # One merged time-series CSV.gz per trial under scenarios/<suite>__<scenario>/<controller>__s<seed>.csv.gz
        ctl_name = str(self.ctl["name"])
        scen_key = str(t.get("scenario_key") or f"{t.get('suite', 'suite')}__{t.get('scenario', t['name'])}")
        trace_rel = f"{t['dir']}/{ctl_name}__s{seed}.csv.gz"
        meta_rel = f"meta/trials/{scen_key}__{ctl_name}__s{seed}.json"
        rel_scene = str(self.scene_cfg.relative_to(self.out)) if self.scene_cfg.is_relative_to(self.out) else str(self.scene_cfg)
        cmd_timing_keys = ("cmd_rate_hz", "cmd_gap_max", "cmd_gap_p99", "cmd_age_p50", "cmd_age_p99", "cmd_missed", "cmd_missed_frac", "cmd_rate_ratio")
        cmd_timing_saved = {k: m[k] for k in cmd_timing_keys if k in m}

        write_trial_trace(
            trace_path=self.out / trace_rel,
            meta_path=self.out / meta_rel,
            ctx=ctx,
            js=node.js,
            js_names=node.js_names,
            cmd_u=node.cmd_u,
            cmd_names=node.cmd_names,
            cmd_timing=cmd_timing_saved,
            pushes=pushes,
            timing=timing,
            rtf=rtf,
            duration=duration,
            frame_rate=self.frame_rate,
            profile=profile,
            scene_cfg=rel_scene,
            drive_specs=self.drive_specs,
        )
        m["trace_file"] = trace_rel
        m["meta_file"] = meta_rel

        return m

    def close(self) -> None:
        """
        Stops the controller, auxiliary nodes, and the simulator.
        """
        self._stop_stack()
        self.sim.stop()

    def _stand(self) -> dict[str, Any]:
        """
        Returns the command profile of a robot that stands.
        """
        return {"vx": 0.0, "height": self.height, "settle": 1.0e9}

    def _wait_warmup(self, timeout: float = 120.0) -> None:
        """
        Waits until the warm-up of the simulator ends.
        """
        t0 = time.monotonic()
        while self.node.configure({"query": "info"})["warming"]:
            if time.monotonic() - t0 > timeout:
                raise TimeoutError("warm-up did not end")
            time.sleep(0.02)

    def _wait_post_warmup_clock(self, timeout: float = 5.0) -> None:
        """
        Waits until the simulator publishes at least one post-warmup /clock tick on the restarted timeline.
        """
        t0 = time.monotonic()
        while not (0.0 < self.node.clock < 0.5):
            if time.monotonic() - t0 > timeout:
                raise TimeoutError("post-warmup clock did not reset")
            time.sleep(0.002)

    def _call_reset_services(self) -> None:
        """
        Calls any optional reset trigger services configured on the controller stack.
        """
        for srv in self.ctl.get("reset_services", []):
            self.node.call_trigger(service=str(srv))

    def _proc_env(self, seed: int) -> dict[str, str]:
        """
        Returns the process environment with SEED, OUT, and NAMESPACE populated for command expansion.
        """
        return {**self.env, "SEED": str(seed), "OUT": str(self.out), "NAMESPACE": self.namespace}

    def _expand_cmd(self, raw_cmd: list[str], env: dict[str, str]) -> list[str]:
        """
        Expands environment variables (including ${SEED}, ${OUT}, ${NAMESPACE}) and applies robot namespace remapping.
        """
        return _with_namespace([expand_environment(text=str(c), env=env) for c in raw_cmd], self.namespace)

    def _stop_stack(self) -> None:
        """
        Stops the controller and all auxiliary stack processes.
        """
        if self.ctl_proc is not None:
            self.ctl_proc.stop()
            self.ctl_proc = None
        for _, proc in self.aux_procs.values():
            proc.stop()
        self.aux_procs.clear()

    def _start_stack(self, seed: int) -> None:
        """
        Starts any auxiliary stack nodes and the main controller, then waits for first commands.
        """
        self._stop_stack()
        env = self._proc_env(seed=seed)

        for spec in self.ctl.get("nodes", []):
            name = str(spec["name"])
            cmd = self._expand_cmd(raw_cmd=spec["cmd"], env=env)
            self.aux_procs[name] = (spec, Process(cmd, self.out / "meta" / "logs" / f"{self.tag}_{self.ctl['name']}_{name}.log", env))

        cmd = self._expand_cmd(raw_cmd=self.ctl["launch"]["cmd"], env=env)
        self.ctl_proc = Process(cmd, self.out / "meta" / "logs" / f"{self.tag}_{self.ctl['name']}.log", env)
        self._wait_for_commands()

    def _reset_stack_processes(self, seed: int) -> None:
        """
        Restarts only the processes configured with reset='restart' (passing updated SEED).
        """
        default_reset = str(self.ctl.get("reset", "none"))
        ctl_restart = default_reset == "restart"
        aux_restarts = [name for name, (spec, _) in self.aux_procs.items() if str(spec.get("reset", default_reset)) == "restart"]
        if not ctl_restart and not aux_restarts:
            return

        env = self._proc_env(seed=seed)
        for name in aux_restarts:
            spec, proc = self.aux_procs[name]
            proc.stop()
            cmd = self._expand_cmd(raw_cmd=spec["cmd"], env=env)
            self.aux_procs[name] = (spec, Process(cmd, self.out / "meta" / "logs" / f"{self.tag}_{self.ctl['name']}_{name}.log", env))

        if ctl_restart:
            if self.ctl_proc is not None:
                self.ctl_proc.stop()
            cmd = self._expand_cmd(raw_cmd=self.ctl["launch"]["cmd"], env=env)
            self.ctl_proc = Process(cmd, self.out / "meta" / "logs" / f"{self.tag}_{self.ctl['name']}.log", env)
            self._wait_for_commands()

    def _wait_for_commands(self) -> None:
        """
        Stands the robot while waiting for the controller stack to publish its initial commands.
        """
        node = self.node
        node.configure({"reset": True, "defaults": True})
        self._wait_warmup()
        self._wait_post_warmup_clock()
        self._call_reset_services()
        node.start(profile=self._stand(), duration=1.0e12)

        t0 = time.monotonic()
        while not (len(node.cmd_rx) >= 50 and node.clock >= 0.5):
            if self.ctl_proc is not None and not self.ctl_proc.is_alive():
                raise RuntimeError(f"controller exited, see {self.ctl_proc.log}")
            dead_aux = next(((name, proc.log) for name, (_, proc) in self.aux_procs.items() if not proc.is_alive()), None)
            if dead_aux is not None:
                raise RuntimeError(f"stack node {dead_aux[0]!r} exited, see {dead_aux[1]}")
            if time.monotonic() - t0 > float(self.ctl.get("startup_timeout", 90.0)):
                raise TimeoutError(f"controller published no commands, see {self.ctl_proc.log if self.ctl_proc else 'logs'}")
            time.sleep(0.05)
        node.stop()

    def _calibrate(self, candidates: list[float], probe: float = 3.0) -> float:
        """
        Returns the highest real-time factor at which both sides keep up.
        """
        node = self.node
        period = 1.0 / float(self.ctl["rate_hz"]) if self.ctl.get("rate_hz") else None
        best = 1.0
        self.calibration = []

        for k in candidates:
            node.configure({"reset": True, "defaults": True, "rtf": k})
            self._wait_warmup()
            self._wait_post_warmup_clock()
            self._call_reset_services()
            node.configure({"timing": True})
            node.start(profile=self._stand(), duration=1.0e12)

            start = node.clock
            t1 = time.monotonic()
            while node.clock - start < probe and time.monotonic() - t1 < probe / k * 3.0 + 10.0:
                time.sleep(0.02)
            node.stop()

            timing = node.configure({"timing": True}).get("timing", {})
            frames = max(float(timing.get("frames", 0)), 1.0)
            overrun_frac = timing.get("overruns", 0) / frames

            cmd_rx = np.array(node.cmd_rx, dtype=float).reshape(-1, 2)
            ctl_stats = metrics.controller_timing(cmd_rx=cmd_rx, settle=0.0, t_end=float("inf"), period=period)
            missed = float(ctl_stats.get("cmd_missed_frac", 1.0))
            ratio = float(ctl_stats.get("cmd_rate_ratio", 0.0))

            ok = (
                timing.get("rtf", 0.0) >= 0.97 * k
                and overrun_frac < 0.4 * metrics.DEFAULTS["overrun_frac"]
                and missed < 0.01
                and ratio >= 0.9
            )
            self.calibration.append({"rtf": k, "ok": bool(ok), "sim_rtf": timing.get("rtf"), "overrun_frac": overrun_frac, "cmd_missed_frac": missed, "cmd_rate_ratio": ratio})

            if not ok:
                break
            best = k

        node.configure({"rtf": best})

        return best
