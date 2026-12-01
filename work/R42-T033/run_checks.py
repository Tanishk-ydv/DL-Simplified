"""Verification runner for R42-T033: saves inputs, expected vs actual, mutation check, and versions."""
from __future__ import annotations

import json
import platform
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
LAB_DIR = REPO_ROOT / "course-labs" / "r42-t033"
WORK_DIR = Path(__file__).resolve().parent


def main() -> int:
    sys.path.insert(0, str(LAB_DIR))
    import pipeline

    fixture = pipeline.load_fixture()
    splits = pipeline.split_fixture_records(fixture)
    (WORK_DIR / "input_fixture.json").write_text(
        (LAB_DIR / "fixture.json").read_text(encoding="utf-8"),
        encoding="utf-8",
    )

    test_proc = subprocess.run(
        [sys.executable, "-B", "-m", "unittest", "discover", "-s", str(LAB_DIR), "-p", "test_*.py", "-v"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    (WORK_DIR / "test_output.txt").write_text(
        f"$ python3 -m unittest discover -s course-labs/r42-t033 -p \"test_*.py\"\n"
        f"exit_code={test_proc.returncode}\n"
        f"{test_proc.stdout}{test_proc.stderr}",
        encoding="utf-8",
    )

    baseline = pipeline.MajorityClassBaseline(seed=42).fit(splits["train"])
    val_eval = baseline.evaluate(splits["validation"])
    test_eval = baseline.evaluate(splits["test"])
    expected_vs_actual = {
        "task": "R42-T033",
        "synthetic_fixture_notice": "Pipeline verification only; not real Fashion-MNIST performance.",
        "expected": {
            "majority_class": 0,
            "validation_accuracy": 0.0,
            "test_accuracy": 0.5,
            "test_predictions": [0, 0],
        },
        "actual": {
            "validation": val_eval,
            "test": test_eval,
        },
    }
    (WORK_DIR / "expected_vs_actual.json").write_text(
        json.dumps(expected_vs_actual, indent=2) + "\n",
        encoding="utf-8",
    )

    with tempfile.TemporaryDirectory() as tmp:
        tmp_lab = Path(tmp) / "r42-t033"
        shutil.copytree(LAB_DIR, tmp_lab)
        test_file = tmp_lab / "test_pipeline.py"
        mutated = test_file.read_text(encoding="utf-8").replace(
            'self.assertAlmostEqual(test_metrics["accuracy"], 0.5)',
            'self.assertAlmostEqual(test_metrics["accuracy"], 0.99)',
        )
        test_file.write_text(mutated, encoding="utf-8")
        mut_proc = subprocess.run(
            [sys.executable, "-B", "-m", "unittest", "discover", "-s", str(tmp_lab), "-p", "test_*.py"],
            cwd=str(tmp),
            capture_output=True,
            text=True,
            check=False,
        )

    (WORK_DIR / "mutation_check.txt").write_text(
        f"Deliberate assertion mutation (test accuracy==0.99) exited with code {mut_proc.returncode} (non-zero expected).\n"
        f"{mut_proc.stdout}{mut_proc.stderr}",
        encoding="utf-8",
    )
    (WORK_DIR / "versions.txt").write_text(
        f"Python: {platform.python_version()}\n"
        f"Platform: {platform.platform()}\n"
        f"Dependencies: Python standard library only (no external packages)\n",
        encoding="utf-8",
    )

    if test_proc.returncode != 0 or mut_proc.returncode == 0:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
