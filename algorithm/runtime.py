"""Launch archived runners with their original algorithm implementation."""
import os
from pathlib import Path
import subprocess
import sys


REPO = Path(__file__).resolve().parents[1]
ALGORITHM = REPO / "algorithm"


def profile_paths(profile):
    """Resolve the GP and search variants used by an experiment."""
    if profile in ("synthetic", "cost_grid"):
        return [ALGORITHM / "profiles" / "synthetic", ALGORITHM]
    if profile == "traffic":
        return [ALGORITHM / "profiles" / "traffic", ALGORITHM]
    if profile == "traffic_lp":
        return [ALGORITHM / "profiles" / "traffic_lp", ALGORITHM / "profiles" / "traffic", ALGORITHM]
    raise ValueError(f"Unknown algorithm profile: {profile}")


def source_files(folder, profile):
    """Map original source names to their current locations for protocol hashes."""
    variants = profile_paths(profile)
    names = ("gp.py", "matern_gp.py", "solver_utils.py", "turbo_lf_core.py")
    files = {path.name: path for path in folder.glob("*.py")}
    for name in names:
        files[name] = next(path / name for path in variants if (path / name).is_file())
    files["turbo_lf_efficient.py"] = ALGORITHM / "bbot.py"
    if profile == "synthetic":
        files["turbo_lf_fullcov_update.py"] = ALGORITHM / "turbo_lf_fullcov_update.py"
    return files


def run_script(relative_path, arguments, profile=None):
    """Run each experiment in an isolated Python process."""
    env = None
    if profile is not None:
        env = os.environ.copy()
        paths = [str(path) for path in profile_paths(profile)]
        if env.get("PYTHONPATH"):
            paths.append(env["PYTHONPATH"])
        env["PYTHONPATH"] = os.pathsep.join(paths)
    command = [sys.executable, str(REPO / relative_path), *arguments]
    return subprocess.call(command, env=env)
