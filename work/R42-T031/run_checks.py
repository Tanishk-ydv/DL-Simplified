"""Verification runner for R42-T031: saves inputs, expected vs actual, mutation check, and versions."""
from __future__ import annotations

import json
import platform
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
LAB_DIR = REPO_ROOT / "course-labs" / "r42-t031"
WORK_DIR = Path(__file__).resolve().parent


def main() -> int:
    sys.path.insert(0, str(LAB_DIR))
    import pipeline

    fixture = pipeline.load_fixture()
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
        f"$ python3 -m unittest discover -s course-labs/r42-t031 -p \"test_*.py\"\n"
        f"exit_code={test_proc.returncode}\n"
        f"{test_proc.stdout}{test_proc.stderr}",
        encoding="utf-8",
    )

    valid_summary = pipeline.summarize_validation(fixture["records"])
    bad_batch = [
        {"group_id": "g0", "pixels": [[0] * 4 for _ in range(4)], "label": 0},
        {"record_id": "bad_x", "group_id": "g1", "pixels": [[0, 300]], "label": "bad"},
        fixture["records"][0],
        fixture["records"][0],
    ]
    bad_summary = pipeline.summarize_validation(bad_batch)

    expected_vs_actual = {
        "task": "R42-T031",
        "synthetic_fixture_notice": "Pipeline verification only; not real Kuzushiji-MNIST performance.",
        "valid_fixture": {
            "expected": {"is_valid": True, "failure_count": 0, "total_records_inspected": 6},
            "actual": {
                "is_valid": valid_summary["is_valid"],
                "failure_count": valid_summary["failure_count"],
                "total_records_inspected": valid_summary["total_records_inspected"],
            },
        },
        "invalid_batch": {
            "expected": {"is_valid": False, "min_failure_count": 4, "total_records_inspected": 4},
            "actual": bad_summary,
        },
    }
    (WORK_DIR / "expected_vs_actual.json").write_text(
        json.dumps(expected_vs_actual, indent=2) + "\n",
        encoding="utf-8",
    )

    with tempfile.TemporaryDirectory() as tmp:
        tmp_lab = Path(tmp) / "r42-t031"
        shutil.copytree(LAB_DIR, tmp_lab)
        test_file = tmp_lab / "test_pipeline.py"
        mutated = test_file.read_text(encoding="utf-8").replace(
            "self.assertEqual(len(self.records), 6)",
            "self.assertEqual(len(self.records), 999)",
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
        f"Deliberate assertion mutation (len(records)==999) exited with code {mut_proc.returncode} (non-zero expected).\n"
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
