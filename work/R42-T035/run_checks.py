"""Verification runner for R42-T035: saves inputs, expected vs actual, mutation check, and versions."""
from __future__ import annotations

import json
import platform
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
LAB_DIR = REPO_ROOT / "course-labs" / "r42-t035"
WORK_DIR = Path(__file__).resolve().parent


def main() -> int:
    sys.path.insert(0, str(LAB_DIR))
    import pipeline

    fixture = pipeline.load_fixture()
    splits = pipeline.split_text_fixture(fixture)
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
        f"$ python3 -m unittest discover -s course-labs/r42-t035 -p \"test_*.py\"\n"
        f"exit_code={test_proc.returncode}\n"
        f"{test_proc.stdout}{test_proc.stderr}",
        encoding="utf-8",
    )

    proc = pipeline.TextSequencePreprocessor(seed=42)
    x_train, y_train = proc.fit_transform(splits["train"])
    x_val, y_val = proc.transform(splits["validation"])
    x_test, y_test = proc.transform(splits["test"])

    expected_vs_actual = {
        "task": "R42-T035",
        "synthetic_fixture_notice": "Pipeline verification only; not real SMS spam performance.",
        "expected": {
            "train": {"X": [[6, 2], [5, 2], [3, 7], [4, 7]], "y": [1, 1, 0, 0], "shape": [4, 2], "dtype": "int64"},
            "validation": {"X": [[6, 1]], "y": [1], "shape": [1, 2], "dtype": "int64"},
            "test": {"X": [[3, 1]], "y": [0], "shape": [1, 2], "dtype": "int64"},
        },
        "actual": {
            "vocab": dict(proc.vocab),
            "train": {"X": x_train.tolist(), "y": y_train.tolist(), "shape": list(x_train.shape), "dtype": x_train.dtype},
            "validation": {"X": x_val.tolist(), "y": y_val.tolist(), "shape": list(x_val.shape), "dtype": x_val.dtype},
            "test": {"X": x_test.tolist(), "y": y_test.tolist(), "shape": list(x_test.shape), "dtype": x_test.dtype},
        },
    }
    (WORK_DIR / "expected_vs_actual.json").write_text(
        json.dumps(expected_vs_actual, indent=2) + "\n",
        encoding="utf-8",
    )

    with tempfile.TemporaryDirectory() as tmp:
        tmp_lab = Path(tmp) / "r42-t035"
        shutil.copytree(LAB_DIR, tmp_lab)
        test_file = tmp_lab / "test_pipeline.py"
        mutated = test_file.read_text(encoding="utf-8").replace(
            'self.assertEqual(x_test.tolist(), [[3, 1]])',
            'self.assertEqual(x_test.tolist(), [[9, 9]])',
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
        f"Deliberate assertion mutation (x_test==[[9,9]]) exited with code {mut_proc.returncode} (non-zero expected).\n"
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
