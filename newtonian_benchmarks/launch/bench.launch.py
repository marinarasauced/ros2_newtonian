
from launch import LaunchContext, LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, OpaqueFunction
from launch.substitutions import LaunchConfiguration


def _flag(context: LaunchContext, name: str) -> bool:
    """
    Returns True if the launch argument `name` is truthy.
    """
    return LaunchConfiguration(name).perform(context=context).strip().lower() in ("true", "1", "yes", "on")


def _process(context: LaunchContext) -> list:
    """
    Builds the `ros2 run newtonian_benchmarks bench ...` command from launch arguments.
    """
    cmd: list[str] = ["ros2", "run", "newtonian_benchmarks", "bench"]

    out = LaunchConfiguration("out").perform(context=context).strip()
    if out:
        cmd += ["--out", out]

    if _flag(context, "reanalyze"):
        cmd.append("--reanalyze")
        return [ExecuteProcess(cmd=cmd, output="screen")]

    for arg, flag in (
        ("config", "--config"),
        ("only", "--only"),
        ("only_controller", "--only-controller"),
        ("seeds", "--seeds"),
        ("terrain", "--terrain"),
        ("rtf", "--rtf"),
        ("limit", "--limit"),
        ("domain", "--domain"),
    ):
        val = LaunchConfiguration(arg).perform(context=context).strip()
        if val:
            cmd += [flag, val]

    if _flag(context, "resume"):
        cmd.append("--resume")

    vmode = LaunchConfiguration("video_mode").perform(context=context).strip()
    if vmode:
        cmd += ["--video-mode", vmode]
    else:
        cmd.append("--video" if _flag(context, "video") else "--no-video")
    cmd.append("--plot" if _flag(context, "plot") else "--no-plot")

    return [ExecuteProcess(cmd=cmd, output="screen")]


def generate_launch_description():
    """
    Launch description for running `newtonian_benchmarks` suites with configurable video and plot saving.
    """
    return LaunchDescription(
        [
            DeclareLaunchArgument(
                name="config",
                default_value="benchmarks",
                description="benchmark config name in newtonian_benchmarks/config, package:// URI, or YAML path",
            ),
            DeclareLaunchArgument(
                name="out",
                default_value="results",
                description="results root folder (fresh runs create <out>/YYYY-MM-DD_HH-MM-SS/ and update <out>/latest)",
            ),
            DeclareLaunchArgument(
                name="only",
                default_value="",
                description="optional comma-separated suite names to run (e.g. smoke)",
            ),
            DeclareLaunchArgument(
                name="only_controller",
                default_value="",
                description="optional comma-separated controller names to run",
            ),
            DeclareLaunchArgument(
                name="seeds",
                default_value="",
                description="optional comma-separated integer seeds overriding config seeds",
            ),
            DeclareLaunchArgument(
                name="terrain",
                default_value="",
                description="optional comma-separated terrain presets (flat,smooth,slope,stairs) overriding the terrain axis",
            ),
            DeclareLaunchArgument(
                name="rtf",
                default_value="",
                description="optional real-time factor override (number or 'auto')",
            ),
            DeclareLaunchArgument(
                name="limit",
                default_value="",
                description="optional maximum number of trials to run",
            ),
            DeclareLaunchArgument(
                name="domain",
                default_value="60",
                description="ROS_DOMAIN_ID used for the isolated benchmark run",
            ),
            DeclareLaunchArgument(
                name="video",
                default_value="true",
                description="enable or disable compare.mp4 rendering (true -> auto, false -> none)",
            ),
            DeclareLaunchArgument(
                name="video_mode",
                default_value="",
                description="optional explicit video policy override: auto (failures + 1 rep), all, or none",
            ),
            DeclareLaunchArgument(
                name="plot",
                default_value="true",
                description="generate run-level and per-trial plots after the run completes",
            ),
            DeclareLaunchArgument(
                name="resume",
                default_value="false",
                description="resume an interrupted run in 'out' (verifies config_hash and skips completed ok trials)",
            ),
            DeclareLaunchArgument(
                name="reanalyze",
                default_value="false",
                description="recompute metrics, trials.csv, and summary.csv from saved CSVs in 'out' without running simulation",
            ),
            OpaqueFunction(function=_process),
        ]
    )
