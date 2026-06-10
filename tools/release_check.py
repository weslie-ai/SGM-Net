"""Release hygiene checks for the SGM-Net repository."""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

REQUIRED_FILES = (
    "README.md",
    "LICENSE",
    "NOTICE",
    "requirements.txt",
    "environment.yml",
    "pyproject.toml",
    "train.py",
    "val.py",
    "predict.py",
    "docs/DATA.md",
    "docs/REPRODUCIBILITY.md",
    "docs/VISUALIZATION.md",
    "docs/CITATION.md",
    "examples/python_api.py",
    "examples/predict_image.py",
    "tests/test_public_runtime.py",
)

GENERATED_DIRS = {"runs", ".sgmnet", ".pytest_cache", ".pytest_tmp", "__pycache__"}
GENERATED_SUFFIXES = {".pyc", ".pyo", ".cache", ".tmp", ".log"}
TEXT_SUFFIXES = {".py", ".md", ".txt", ".toml", ".yaml", ".yml", ".in", ".cfg"}


def _bad_text_patterns():
    old_runtime_name = "".join(("Y", "O", "L", "O"))
    old_from = "from ultralytics import " + old_runtime_name
    old_call = old_runtime_name + "("
    old_sfm_name = "".join(("C", "3", "k", "2", "_", "Faster"))
    old_attention_name = "".join(("C", "2", "P", "S", "A", "_", "GAMSA"))
    mojibake = (chr(0x9241), chr(0x923F), chr(0x9242), chr(0x9983), chr(0x6B8C))
    return (
        ("development marker", "TO" + "DO"),
        ("development marker", "FIX" + "ME"),
        ("old module name", "extra" + "_modules"),
        ("old module name", "ours" + "_modules"),
        ("old class name", old_sfm_name),
        ("old class name", old_attention_name),
        ("old public import", old_from),
        ("old wrapper call", old_call),
        *(("mojibake", item) for item in mojibake),
    )


def _iter_files():
    for path in ROOT.rglob("*"):
        if ".git" in path.parts:
            continue
        if path.is_file():
            yield path


def _rel(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def _failures_static():
    failures = []

    for item in REQUIRED_FILES:
        if not (ROOT / item).exists():
            failures.append(f"missing required file: {item}")

    for path in ROOT.rglob("*"):
        if ".git" in path.parts:
            continue
        if path.is_dir() and path.name in GENERATED_DIRS:
            failures.append(f"generated directory present: {_rel(path)}")

    for path in _iter_files():
        rel = _rel(path)
        if path.suffix in GENERATED_SUFFIXES:
            failures.append(f"generated file present: {rel}")
        if path.suffix == ".pt":
            failures.append(f"unexpected checkpoint file: {rel}")

    for path in _iter_files():
        if path.suffix.lower() not in TEXT_SUFFIXES:
            continue
        rel = _rel(path)
        text = path.read_text(encoding="utf-8", errors="ignore")
        if re.search(r"(?<![A-Za-z])[A-Za-z]:[\\/]", text):
            failures.append(f"possible local absolute path in {rel}")
        for label, needle in _bad_text_patterns():
            if needle in text:
                failures.append(f"{label} '{needle}' in {rel}")

    return failures


def _cleanup_generated():
    for path in sorted(ROOT.rglob("*"), reverse=True):
        if ".git" in path.parts:
            continue
        if path.is_dir() and path.name in GENERATED_DIRS:
            shutil.rmtree(path, ignore_errors=True)
        elif path.is_file() and path.suffix in GENERATED_SUFFIXES:
            path.unlink(missing_ok=True)


def _run(command):
    print("+", " ".join(command))
    subprocess.run(command, cwd=ROOT, check=True)


def _run_tests():
    python = sys.executable
    _run([python, "-m", "compileall", "-q", "sgmnet", "third_party/ultralytics", "train.py", "val.py", "predict.py", "examples", "tests"])
    _run([python, "-m", "pytest"])
    _run([python, "train.py", "--help"])
    _run([python, "val.py", "--help"])
    _run([python, "predict.py", "--help"])
    _run([python, "-m", "sgmnet.cli", "--help"])


def main(argv=None):
    parser = argparse.ArgumentParser(description="Check SGM-Net release hygiene.")
    parser.add_argument("--run-tests", action="store_true", help="Run compile, pytest, and CLI smoke checks.")
    args = parser.parse_args(argv)

    failures = _failures_static()
    if failures:
        print("Release check failed:")
        for failure in failures:
            print(f" - {failure}")
        return 1

    if args.run_tests:
        try:
            _run_tests()
        finally:
            _cleanup_generated()
        failures = _failures_static()
        if failures:
            print("Release check failed after tests:")
            for failure in failures:
                print(f" - {failure}")
            return 1

    print("Release check passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
