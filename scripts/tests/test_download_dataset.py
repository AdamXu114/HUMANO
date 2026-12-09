"""Offline command tests: python3 -m unittest discover -s scripts/tests."""

import json
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FAKE_CLI = """#!/usr/bin/env python3
import argparse
import json
import os
from pathlib import Path
import sys
from zipfile import ZipFile
args = sys.argv[1:]
Path("called.json").write_text(json.dumps([Path(sys.argv[0]).name, *args]))
if os.environ.get("DOWNLOAD_FAIL"):
    sys.exit(7)
flag = "--local-dir" if "--local-dir" in args else "--local_dir"
output = Path(args[args.index(flag) + 1])
if Path(sys.argv[0]).name == "hf":
    parser = argparse.ArgumentParser()
    parser.add_argument("command")
    parser.add_argument("repo_id")
    parser.add_argument("filenames", nargs="*")
    parser.add_argument("--repo-type")
    parser.add_argument("--local-dir")
    parsed = parser.parse_args(args)
    archives = parsed.filenames
else:
    archives = args[args.index("--include") + 1:]
for name in archives:
    if os.environ.get("MISSING_ARCHIVE") and name == archives[-1]:
        continue
    archive = output / name
    archive.parent.mkdir(parents=True, exist_ok=True)
    if os.environ.get("CORRUPT_ARCHIVE"):
        archive.write_bytes(b"not a zip")
        continue
    suite, task = Path(name).parts[1], Path(name).stem
    with ZipFile(archive, "w") as package:
        package.writestr(f"train/{suite}/{task}/meta/info.json", "{}")
"""


class DownloadDatasetTests(unittest.TestCase):
    def setUp(self):
        scratch = ROOT / "tmp/homepage_p0p1"
        scratch.mkdir(parents=True, exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=scratch)
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / "scripts").mkdir()
        for name in ("download_dataset.sh", "download_dataset.py"):
            shutil.copyfile(ROOT / "scripts" / name, self.root / "scripts" / name)
        shutil.copytree(ROOT / "configs/suites", self.root / "configs/suites")
        (self.root / "bin").mkdir()
        for name in ("hf", "modelscope"):
            executable = self.root / "bin" / name
            executable.write_text(FAKE_CLI)
            executable.chmod(0o755)
        self.env = {**os.environ, "PATH": f"{self.root / 'bin'}:{os.environ['PATH']}"}

    def run_download(self, *args, **env):
        return subprocess.run(
            ["bash", str(self.root / "scripts/download_dataset.sh"), *args],
            cwd=ROOT,
            env={**self.env, **env},
            text=True,
            capture_output=True,
        )

    def test_default_downloads_and_extracts_all_manifest_tasks(self):
        result = self.run_download()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(len(list((self.root / "data/train").glob("*/*/meta/info.json"))), 100)
        args = json.loads((self.root / "called.json").read_text())
        self.assertEqual(args[0], "hf")
        self.assertNotIn("resources", " ".join(args))

    def test_basic_download_uses_only_ten_manifest_paths(self):
        result = self.run_download("--suite", "basic")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(len(list((self.root / "data/train/basic").glob("*/meta/info.json"))), 10)
        args = json.loads((self.root / "called.json").read_text())
        tasks = json.loads((self.root / "configs/suites/basic.json").read_text())["tasks"]
        self.assertEqual(args[3:13], [f"data/basic/{task}.zip" for task in tasks])
        self.assertNotIn("--include", args)

    def test_modelscope_source(self):
        result = self.run_download("--suite", "basic", "--source", "modelscope")
        self.assertEqual(result.returncode, 0, result.stderr)
        args = json.loads((self.root / "called.json").read_text())
        self.assertEqual(
            args[:4], ["modelscope", "download", "--dataset", "SymbiosisRobotics/HUMANO"]
        )
        self.assertEqual(len(list((self.root / "data/train/basic").glob("*/meta/info.json"))), 10)

    def test_invalid_scope_or_source_does_not_download(self):
        for args in (("--suite", "unknown"), ("--source", "unknown")):
            with self.subTest(args=args):
                self.assertNotEqual(self.run_download(*args).returncode, 0)
                self.assertFalse((self.root / "called.json").exists())

    def test_missing_archive_stops_before_extraction(self):
        result = self.run_download("--suite", "basic", MISSING_ARCHIVE="1")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Missing task archives", result.stderr)
        self.assertFalse((self.root / "data").exists())

    def test_download_failure_stops_before_extraction(self):
        result = self.run_download("--suite", "basic", DOWNLOAD_FAIL="1")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Download failed", result.stderr)
        self.assertFalse((self.root / "data").exists())

    def test_corrupt_archive_fails_with_its_path(self):
        result = self.run_download("--suite", "basic", CORRUPT_ARCHIVE="1")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Failed to extract downloads/data/basic/", result.stderr)

    def test_missing_cli_shows_install_command(self):
        (self.root / "bin/hf").unlink()
        result = self.run_download("--suite", "basic", PATH="/usr/bin:/bin")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("pip install -U huggingface_hub", result.stderr)

    def test_help_does_not_download(self):
        result = self.run_download("--help")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--source", result.stdout)
        self.assertFalse((self.root / "called.json").exists())


if __name__ == "__main__":
    unittest.main()
