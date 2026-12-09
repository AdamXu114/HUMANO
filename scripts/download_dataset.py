"""Download the selected HUMANO task archives and extract them into data/."""

import argparse
import json
import shutil
import subprocess
from pathlib import Path
from zipfile import BadZipFile, ZipFile

SUITES = ("basic", "advanced", "spatial", "long", "goal", "condition", "object", "movement")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=("all", *SUITES), default="all")
    parser.add_argument("--source", choices=("huggingface", "modelscope"), default="huggingface")
    args = parser.parse_args()
    suites = SUITES if args.suite == "all" else (args.suite,)
    names = [
        f"data/{suite}/{task}.zip"
        for suite in suites
        for task in json.loads(Path(f"configs/suites/{suite}.json").read_text())["tasks"]
    ]
    if args.source == "huggingface":
        command = [
            "hf",
            "download",
            "Symbiosis-Robotics/HUMANO",
            *names,
            "--repo-type",
            "dataset",
            "--local-dir",
            "downloads",
        ]
        package = "huggingface_hub"
    else:
        command = [
            "modelscope",
            "download",
            "--dataset",
            "SymbiosisRobotics/HUMANO",
            "--local_dir",
            "downloads",
            "--include",
            *names,
        ]
        package = "modelscope"
    if shutil.which(command[0]) is None:
        parser.exit(
            1,
            f"Missing {command[0]} CLI. Activate the download environment described in data/README.md "
            f"(pip install -U {package} in that separate environment).\n",
        )
    print(f"Downloading {len(names)} task archives from {args.source}...", flush=True)
    try:
        subprocess.run(command, check=True)
    except subprocess.CalledProcessError as error:
        parser.exit(1, f"Download failed (exit {error.returncode}); fix the error and rerun.\n")
    archives = [Path("downloads") / name for name in names]
    missing = [str(path) for path in archives if not path.is_file()]
    if missing:
        parser.exit(1, "Missing task archives:\n" + "\n".join(missing) + "\n")
    for archive in archives:
        try:
            with ZipFile(archive) as package:
                package.extractall("data")
        except (BadZipFile, OSError) as error:
            parser.exit(1, f"Failed to extract {archive}: {error}\n")
    print(f"Extracted {len(archives)} task archives into data/. Simulation resources are separate.")


if __name__ == "__main__":
    main()
