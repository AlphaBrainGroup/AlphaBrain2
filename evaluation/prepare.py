"""Prepare AlphaBrain launchers and manifests for RoboScope Kit 0.15.0."""

import argparse
import json
from pathlib import Path

from evaluation import robotwin_runtime


def write_script(target, source, changes):
    for before, after in changes.items():
        if source.count(before) != 1:
            raise ValueError(f"Expected RoboScope Kit 0.15.0 source for {target.name}")
        source = source.replace(before, after)
    compile(source, str(target), "exec")
    target.write_text(source)


def prepare(root: Path, envs_per_worker=2):
    root = root.resolve()
    manifest = json.loads((root / "benchmark-manifest.json").read_text())
    (name,) = manifest["supported_benchmarks"]
    runtime = manifest["runtime"]
    defaults = manifest["defaults"]

    paths = []

    def save(label):
        path = root / f"alphabrain-{label}.json"
        path.write_text(json.dumps(manifest, indent=2) + "\n")
        paths.append(path)

    if name == "robotwin":
        launcher = root / runtime["launcher_path"]
        target = launcher.with_name("alphabrain_robotwin_launcher.py")
        write_script(target, launcher.read_text(), robotwin_runtime.CHANGES)
        runtime["launcher_path"] = str(target.relative_to(root))
        defaults.update(render_mode="central", render_services_per_gpu=1)
        save("robotwin-clean")
        defaults["render_mode"] = "native"
    elif name == "libero":
        defaults.update(seed=0, settle_steps=10)
    elif name == "robodojo":
        defaults.update(
            fast_envs_per_worker=envs_per_worker,
            fast_reset=False,
            fast_render_warmup_frames=-1,
            fast_rigid_physics=False,
        )
    elif name == "robocasa365":
        from evaluation import robocasa_runtime

        target = root / "alphabrain_robocasa365_worker.py"
        write_script(target, *robocasa_runtime.worker_source())
        launcher = root / "alphabrain_robocasa365_python"
        launcher.write_text(robocasa_runtime.launcher(runtime["python"], target.name))
        launcher.chmod(0o755)
        runtime["python"] = launcher.name
    else:
        raise ValueError(f"Unknown benchmark {name!r}")
    save(name)
    return paths


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runtimes", nargs="+", type=Path)
    for root in parser.parse_args().runtimes:
        for path in prepare(root):
            print(path)
