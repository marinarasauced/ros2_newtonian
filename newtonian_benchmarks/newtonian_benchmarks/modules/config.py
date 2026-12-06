
from __future__ import annotations

from typing import Any

import hashlib
import json
import re
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import yaml

from newtonian.modules.paths import resolve
from newtonian_benchmarks.modules.runner.processes import expand_environment


# root of the package : the folder that holds 'config/'
ROOT = Path(__file__).resolve().parents[2]


def deep_merge(base: dict[str, Any], over: dict[str, Any]) -> dict[str, Any]:
    """
    Returns a deep copy of 'base' with dict keys from 'over' merged recursively.
    """
    out = json.loads(json.dumps(base))
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(base=out[k], over=v)
        else:
            out[k] = json.loads(json.dumps(v))
    return out


def config_roots() -> list[Path]:
    """
    Returns the folders that can hold the benchmark config files.
    """
    roots = []
    try:
        from ament_index_python.packages import get_package_share_directory
        roots.append(Path(get_package_share_directory("newtonian_benchmarks")) / "config")
    except Exception:
        pass
    roots.append(ROOT / "config")
    return roots


def find_config(name: str) -> Path:
    """
    Returns the path of the config file 'name' (supports package:// URIs, paths, or names in config/).
    """
    if name.startswith("package://"):
        path = Path(resolve(uri=name))
        if path.is_file():
            return path
        raise FileNotFoundError(f"config URI not found: {name} -> {path}")

    path = Path(name).expanduser()
    if path.is_file():
        return path
    for root in config_roots():
        candidate = root / (name if name.endswith((".yaml", ".yml")) else f"{name}.yaml")
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"no config file '{name}' in {[str(r) for r in config_roots()]}")


def _unwrap_ros_params(data: dict[str, Any]) -> dict[str, Any]:
    """
    Unwraps a single top-level '<node>: ros__parameters:' YAML mapping when present.
    """
    for value in data.values():
        if isinstance(value, dict) and "ros__parameters" in value:
            return value["ros__parameters"]
    return data


def load_yaml(path_or_name: str) -> dict[str, Any]:
    """
    Returns the content of the config file 'path_or_name'.
    """
    path = find_config(name=path_or_name)
    data = _unwrap_ros_params(yaml.safe_load(path.read_text()))
    data["_path"] = str(path)

    return data


def load_terrain_preset(name: str) -> dict[str, Any]:
    """
    Loads a terrain preset YAML from newtonian/config/terrains/<name>.yaml (or an explicit path/URI).
    Returns its unwrapped ros__parameters dict.
    """
    candidates: list[Path] = []
    if name.startswith("package://"):
        candidates.append(Path(resolve(uri=name)))
    else:
        p = Path(name).expanduser()
        if p.is_file():
            candidates.append(p)
        fname = name if name.endswith((".yaml", ".yml")) else f"{name}.yaml"
        try:
            candidates.append(Path(resolve(uri=f"package://newtonian/config/terrains/{fname}")))
        except Exception:
            pass
        # fallback to sibling source tree when running without ament index
        candidates.append(ROOT.parent / "newtonian" / "config" / "terrains" / fname)

    for candidate in candidates:
        if candidate.is_file():
            return _unwrap_ros_params(yaml.safe_load(candidate.read_text()))
    raise FileNotFoundError(f"terrain preset {name!r} not found in {[str(c) for c in candidates]}")


def apply_robot(run: dict[str, Any], profile: dict[str, Any]) -> dict[str, Any]:
    """
    Returns 'run' with the defaults of the robot block under it.
    """
    out = json.loads(json.dumps(run))

    out["robot"] = profile["name"]
    out["trial"] = {"height": profile["height"], **out.get("trial", {})}
    for key in ("thresholds", "pass"):
        out[key] = {**profile.get("defaults", {}).get(key, {}), **out.get(key, {})}
    out["robot_profile"] = profile

    return out


def scene_params(tree: dict[str, Any]) -> dict[str, Any]:
    """
    Returns the 'ros__parameters' dict of a newtonian scene YAML tree (supporting '/**/newtonian' or 'newtonian').
    """
    for key in ("/**/newtonian", "newtonian", "/newtonian", "/**"):
        if key in tree and isinstance(tree[key], dict) and "ros__parameters" in tree[key]:
            return tree[key]["ros__parameters"]
    return _unwrap_ros_params(tree)


def _resolve_scene_uri(uri: str) -> Path:
    """
    Resolves a newtonian scene file path or package:// URI, falling back to sibling source tree when needed.
    """
    path = Path(resolve(uri=uri))
    if not path.is_file() and uri.startswith("package://newtonian/"):
        fallback = ROOT.parent / "newtonian" / uri[len("package://newtonian/"):]
        if fallback.is_file():
            path = fallback
    if not path.is_file():
        raise FileNotFoundError(f"scene file not found: {uri} -> {path}")
    return path


def resolve_scene_path(profile: dict[str, Any]) -> Path | None:
    """
    Returns the resolved base scene YAML path of 'profile' if file-backed, else None.
    """
    value = profile.get("scene")
    if isinstance(value, str):
        return _resolve_scene_uri(uri=value)
    if isinstance(value, dict) and "base" in value:
        return _resolve_scene_uri(uri=str(value["base"]))
    return None


def _load_scene_file(uri: str) -> dict[str, Any]:
    """
    Loads a newtonian parameter file from a path or package:// URI and returns its '/**/newtonian.ros__parameters' tree.
    """
    path = _resolve_scene_uri(uri=uri)
    raw = yaml.safe_load(path.read_text())
    return {"/**/newtonian": {"ros__parameters": json.loads(json.dumps(scene_params(raw)))}}


def scene(profile: dict[str, Any]) -> dict[str, Any]:
    """
    Returns the simulator parameters of the robot block as a parameter file tree.
    Supports a file path / package:// URI, a {'base': <uri>, 'overrides': {...}} overlay, or an inline dict.
    """
    value = profile["scene"]
    if isinstance(value, str):
        return _load_scene_file(uri=value)

    if isinstance(value, dict) and "base" in value:
        base = _load_scene_file(uri=str(value["base"]))
        overrides = value.get("overrides", {})
        if overrides:
            base["/**/newtonian"]["ros__parameters"] = deep_merge(base=base["/**/newtonian"]["ros__parameters"], over=overrides)
        return base

    return {"/**/newtonian": {"ros__parameters": json.loads(json.dumps(value))}}


def defaults(run: dict[str, Any]) -> dict[str, Any]:
    """
    Returns the keys of 'run' that are not suites.
    """
    skip = ("suites", "_path") + (("axes",) if "suites" in run else ())

    return {k: v for k, v in run.items() if k not in skip}


def _safe_name(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", text).strip("_") or "item"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _resolve_token_path(token: str) -> Path | None:
    """
    Resolves a CLI token to an existing file path (supporting package:// URIs and ~).
    """
    if not token or "$" in token:
        return None
    if token.startswith("package://"):
        try:
            p = Path(resolve(uri=token))
            return p if p.is_file() else None
        except Exception:
            return None
    p = Path(token).expanduser()
    return p if p.is_file() else None


def _extract_param_files(cmd: list[str], env: dict[str, str] | None = None) -> list[Path]:
    """
    Extracts existing config file paths referenced via '--params-file' (or YAML values in '-p key:=path') from 'cmd'.
    """
    expanded = [expand_environment(text=str(tok), env=env) for tok in cmd]
    found: list[Path] = []
    seen: set[Path] = set()

    def add(p: Path | None) -> None:
        if p is None:
            return
        rp = p.resolve()
        if rp not in seen:
            seen.add(rp)
            found.append(rp)

    i = 0
    while i < len(expanded):
        tok = expanded[i]
        if tok == "--params-file" and i + 1 < len(expanded):
            add(_resolve_token_path(expanded[i + 1]))
            i += 2
            continue
        if tok.startswith("--params-file="):
            add(_resolve_token_path(tok.split("=", 1)[1]))
        elif tok in ("-p", "--param") and i + 1 < len(expanded) and ":=" in expanded[i + 1]:
            val = expanded[i + 1].split(":=", 1)[1]
            if val.endswith((".yaml", ".yml", ".json")):
                add(_resolve_token_path(val))
            i += 2
            continue
        i += 1

    return found


def resolved_controller_cmds(controllers: list[dict[str, Any]], env: dict[str, str] | None = None) -> dict[str, Any]:
    """
    Returns each controller's launch and auxiliary node commands with environment variables expanded.
    """
    out: dict[str, Any] = {}
    for ctl in controllers:
        name = str(ctl["name"])
        launch_cmd = [expand_environment(text=str(t), env=env) for t in ctl.get("launch", {}).get("cmd", [])]
        nodes_map: dict[str, list[str]] = {}
        for idx, n in enumerate(ctl.get("nodes", [])):
            n_name = str(n.get("name", f"node{idx}"))
            nodes_map[n_name] = [expand_environment(text=str(t), env=env) for t in n.get("cmd", [])]
        out[name] = {"launch": launch_cmd, "nodes": nodes_map}
    return out


def collect_config_files(
    config_path: str | Path | None,
    profile: dict[str, Any],
    controllers: list[dict[str, Any]],
    env: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    """
    Collects all YAML/config files used by a benchmark run (benchmarks YAML, base scene YAML,
    and controller/helper '--params-file' configs) with deterministic snapshot paths and SHA-256 hashes.
    """
    entries: list[dict[str, Any]] = []
    used_snaps: set[str] = set()

    def register(role: str, src: Path, snap_rel: str) -> None:
        if not src.is_file():
            return
        candidate = snap_rel
        if candidate in used_snaps:
            p = Path(snap_rel)
            k = 2
            while f"{p.parent}/{p.stem}_{k}{p.suffix}" in used_snaps:
                k += 1
            candidate = f"{p.parent}/{p.stem}_{k}{p.suffix}"
        used_snaps.add(candidate)
        rp = src.resolve()
        entries.append({
            "role": role,
            "source": str(rp),
            "snapshot": candidate,
            "sha256": _sha256_file(rp),
        })

    if config_path:
        p = Path(config_path)
        if p.is_file():
            register("benchmarks", p, f"meta/config/benchmarks{p.suffix or '.yaml'}")

    scene_base = resolve_scene_path(profile=profile)
    if scene_base is not None:
        register("scene_base", scene_base, f"meta/config/scene_base_{_safe_name(scene_base.name)}")

    for ctl in controllers:
        ctl_name = _safe_name(str(ctl["name"]))
        for p in _extract_param_files(ctl.get("launch", {}).get("cmd", []), env=env):
            register(f"controller:{ctl['name']}:launch", p, f"meta/config/controllers/{ctl_name}/{_safe_name(p.name)}")
        for idx, n in enumerate(ctl.get("nodes", [])):
            n_name = str(n.get("name", f"node{idx}"))
            for p in _extract_param_files(n.get("cmd", []), env=env):
                register(
                    f"controller:{ctl['name']}:{n_name}",
                    p,
                    f"meta/config/controllers/{ctl_name}/{_safe_name(n_name)}_{_safe_name(p.name)}",
                )

    return entries


def _read_git_head_hash(start: Path) -> str | None:
    """
    Pure-Python git HEAD commit reader (reads .git/HEAD without invoking git CLI).
    """
    cur = start.resolve()
    for parent in (cur, *cur.parents):
        git_dir = parent / ".git"
        if git_dir.is_file():
            txt = git_dir.read_text(errors="ignore").strip()
            if txt.startswith("gitdir:"):
                rel = txt.split(":", 1)[1].strip()
                git_dir = (parent / rel).resolve()
        if git_dir.is_dir() and (git_dir / "HEAD").is_file():
            head = (git_dir / "HEAD").read_text(errors="ignore").strip()
            if head.startswith("ref:"):
                ref = head.split(":", 1)[1].strip()
                ref_file = git_dir / ref
                if ref_file.is_file():
                    return ref_file.read_text(errors="ignore").strip()[:12]
                packed = git_dir / "packed-refs"
                if packed.is_file():
                    for line in packed.read_text(errors="ignore").splitlines():
                        if not line.startswith("#") and line.endswith(ref):
                            return line.split()[0][:12]
            elif len(head) >= 7:
                return head[:12]
            return None
    return None


def collect_binaries(controllers: list[dict[str, Any]], env: dict[str, str] | None = None) -> list[dict[str, Any]]:
    """
    Collects resolved paths and SHA-256 hashes of every controller/estimator executable
    ('ros2 run <pkg> <exe>') and any model binary passed via '-p key:=<path>' (e.g. hts.model).
    """
    entries: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    try:
        from ament_index_python.packages import get_package_prefix
    except Exception:
        get_package_prefix = None  # type: ignore[assignment]

    def add(role: str, path: Path) -> None:
        if not path.is_file():
            return
        rp = str(path.resolve())
        if (role, rp) in seen:
            return
        seen.add((role, rp))
        entries.append({"role": role, "path": rp, "sha256": _sha256_file(path)})

    def scan_cmd(role_prefix: str, cmd: list[str]) -> None:
        expanded = [expand_environment(text=str(t), env=env) for t in cmd]
        if len(expanded) >= 4 and expanded[0] == "ros2" and expanded[1] == "run" and get_package_prefix is not None:
            pkg, exe = expanded[2], expanded[3]
            try:
                prefix = Path(get_package_prefix(pkg))
                add(f"{role_prefix}:exe", prefix / "lib" / pkg / exe)
            except Exception:
                pass
        i = 0
        while i < len(expanded):
            if expanded[i] in ("-p", "--param") and i + 1 < len(expanded) and ":=" in expanded[i + 1]:
                key, val = expanded[i + 1].split(":=", 1)
                if val and "$" not in val and not val.endswith((".yaml", ".yml", ".json")):
                    p = _resolve_token_path(val)
                    if p is not None:
                        add(f"{role_prefix}:{key}", p)
                i += 2
                continue
            i += 1

    for ctl in controllers:
        cname = str(ctl["name"])
        scan_cmd(f"controller:{cname}:launch", ctl.get("launch", {}).get("cmd", []))
        for idx, n in enumerate(ctl.get("nodes", [])):
            nname = str(n.get("name", f"node{idx}"))
            scan_cmd(f"controller:{cname}:{nname}", n.get("cmd", []))

    return entries


def collect_workspace_packages(controllers: list[dict[str, Any]]) -> dict[str, Any]:
    """
    Records resolved workspace root, package share dirs, package.xml versions, and git commit hashes (if present)
    for newtonian, newtonian_benchmarks, demo, and any ROS 2 packages invoked by controllers.
    """
    pkg_names: list[str] = ["newtonian", "newtonian_benchmarks", "demo"]
    for ctl in controllers:
        cmds = [ctl.get("launch", {}).get("cmd", [])] + [n.get("cmd", []) for n in ctl.get("nodes", [])]
        for cmd in cmds:
            if len(cmd) >= 3 and str(cmd[0]) == "ros2" and str(cmd[1]) == "run":
                pkg = str(cmd[2])
                if pkg not in pkg_names:
                    pkg_names.append(pkg)

    packages: dict[str, Any] = {}
    workspaces: set[str] = set()
    try:
        from ament_index_python.packages import get_package_share_directory
    except Exception:
        get_package_share_directory = None  # type: ignore[assignment]

    for pkg in pkg_names:
        share_str: str | None = None
        if get_package_share_directory is not None:
            try:
                share_str = get_package_share_directory(pkg)
            except Exception:
                share_str = None
        if not share_str:
            continue
        share = Path(share_str).resolve()
        # Infer workspace root from '<ws>/install/<pkg>/share/<pkg>'
        ws_root: Path | None = None
        parts = share.parts
        if "install" in parts:
            idx = parts.index("install")
            ws_root = Path(*parts[:idx])
            workspaces.add(str(ws_root))
        version = None
        pkg_xml = share / "package.xml"
        if pkg_xml.is_file():
            try:
                version = ET.parse(pkg_xml).getroot().findtext("version")
            except Exception:
                pass
        # Check source tree under <ws>/src for git hash if available
        git_hash = _read_git_head_hash(ws_root / "src") if ws_root is not None and (ws_root / "src").is_dir() else None
        if git_hash is None:
            git_hash = _read_git_head_hash(share)
        packages[pkg] = {
            "share": str(share),
            "version": version,
            "git_hash": git_hash,
        }

    return {
        "workspaces": sorted(workspaces),
        "single_workspace": len(workspaces) <= 1,
        "packages": packages,
    }


def snapshot_configs(entries: list[dict[str, Any]], out: Path) -> None:
    """
    Copies each collected config file into '<out>/<snapshot>' so the run directory is self-contained.
    """
    for item in entries:
        src = Path(item["source"])
        dst = out / item["snapshot"]
        if src.is_file():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
