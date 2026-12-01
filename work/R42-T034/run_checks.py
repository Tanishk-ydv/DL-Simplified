"""Verification runner for R42-T034: saves inputs, expected vs actual, mutation check, and versions."""
from __future__ import annotations

import json
import platform
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
LAB_DIR = REPO_ROOT / "course-labs" / "r42-t034"
WORK_DIR = Path(__file__).resolve().parent


def main() -> int:
    sys.path.insert(0, str(LAB_DIR))
    import pipeline

    fixture = pipeline.load_fixture()
    splits = pipeline.split_audio_fixture(fixture)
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
        f"$ python3 -m unittest discover -s course-labs/r42-t034 -p \"test_*.py\"\n"
        f"exit_code={test_proc.returncode}\n"
        f"{test_proc.stdout}{test_proc.stderr}",
        encoding="utf-8",
    )

    ref_truth = [1, 1, 0, 0]
    ref_pred = [1, 0, 1, 0]
    ref_primary = pipeline.compute_classification_metrics(ref_truth, ref_pred, average="binary")
    ref_cross = pipeline.cross_check_metrics_independent(ref_truth, ref_pred, average="binary")
    test_preds = pipeline.predict_energy_smoke_rule(splits["test"])
    test_truth = [r["label"] for r in splits["test"]]
    test_metrics = pipeline.compute_classification_metrics(test_truth, test_preds, average="binary")

    expected_vs_actual = {
        "task": "R42-T034",
        "synthetic_fixture_notice": "Pipeline verification only; not real Speech Commands performance.",
        "reference_metric_example": {
            "truth": ref_truth,
            "prediction": ref_pred,
            "expected": {"precision": 0.5, "recall": 0.5, "f1": 0.5, "accuracy": 0.5},
            "actual_primary": ref_primary,
            "actual_independent_cross_check": ref_cross,
        },
        "heldout_test_smoke": test_metrics,
    }
    (WORK_DIR / "expected_vs_actual.json").write_text(
        json.dumps(expected_vs_actual, indent=2) + "\n",
        encoding="utf-8",
    )

    with tempfile.TemporaryDirectory() as tmp:
        tmp_lab = Path(tmp) / "r42-t034"
        shutil.copytree(LAB_DIR, tmp_lab)
        test_file = tmp_lab / "test_pipeline.py"
        mutated = test_file.read_text(encoding="utf-8").replace(
            'self.assertAlmostEqual(primary["precision"], 0.5, places=12)',
            'self.assertAlmostEqual(primary["precision"], 0.9, places=12)',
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
        f"Deliberate assertion mutation (precision==0.9) exited with code {mut_proc.returncode} (non-zero expected).\n"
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
