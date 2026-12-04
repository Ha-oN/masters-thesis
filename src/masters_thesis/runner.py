import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path
from masters_thesis.config import settings

PROJECT_ROOT = settings.paths.root


def run_script(name: str, script_path: str, args: list[str] | None = None) -> None:
    """
    Runs a Python script via `uv run` with PROJECT_ROOT on PYTHONPATH.
    Args:
        name (str): The name of the script for logging purposes.
        script_path (str): The relative path to the script to run.
        args (list[str] | None): Additional arguments to pass to the script.
    """
    path = PROJECT_ROOT / script_path
    if not path.is_file():
        raise FileNotFoundError(f"Script {name} not found at {script_path}")

    env = os.environ.copy()
    existing_pythonpath = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{PROJECT_ROOT}{os.pathsep}{existing_pythonpath}".rstrip(os.pathsep)

    uv_bin = shutil.which("uv")
    runner = [uv_bin, "run", "python"] if uv_bin else [sys.executable]
    cmd = [*runner, str(path), *(args or [])]

    print(f"\n{'=' * 50}\nRunning [{name}]: {' '.join(cmd)}\n{'=' * 50}")
    subprocess.run(cmd, check=True, cwd=str(PROJECT_ROOT), env=env)
    print(f"\n{'=' * 50}\nFinished running [{name}]\n{'=' * 50}")


def run_pipeline_cli(scripts: dict[str, str], description: str = "Run project scripts.") -> None:
    """Parses CLI targets ('all' or specific script keys) and executes them in order."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "targets",
        nargs="*",
        default=["all"],
        help=f"Script names to run in order ({', '.join(scripts.keys())}), or 'all'",
    )
    args, extra_args = parser.parse_known_args()

    to_run = list(scripts.keys()) if "all" in args.targets else args.targets
    for name in to_run:
        if name not in scripts:
            parser.error(f"Unknown script '{name}'. Valid names: {', '.join(scripts.keys())}, all")

    for name in to_run:
        forwarded = extra_args if len(to_run) == 1 else []
        run_script(name, scripts[name], forwarded)