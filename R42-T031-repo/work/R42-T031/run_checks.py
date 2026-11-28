#!/usr/bin/env python3
"""R42-T031 checks. Run from repo root. Exits non-zero if any check fails.
1) unittest discover must pass and report a NONZERO test count.
2) expected-vs-actual comparison saved to expected_vs_actual.json.
3) mutation check: deliberately change an expected result in a temp copy;
   the suite MUST then fail (non-zero exit).
Offline, CPU-only, bounded by a 60 s timeout per subprocess.
"""
import json, platform, re, shutil, subprocess, sys, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT / "course-labs" / "r42-t031"
OUT = Path(__file__).resolve().parent
CMD = [sys.executable, "-m", "unittest", "discover", "-s", "{d}", "-p", "test_*.py", "-v"]

def run(d):
    return subprocess.run([c.format(d=d) for c in CMD], capture_output=True, text=True, timeout=60, cwd=ROOT)

problems = []
(OUT / "inputs").mkdir(exist_ok=True)
for f in ("fixture.json", "expected_results.json"):
    shutil.copy(LAB / f, OUT / "inputs" / f)

# 1) real run
r = run(LAB)
text = r.stdout + r.stderr
(OUT / "test_output.txt").write_text(text, encoding="utf-8")
m = re.search(r"Ran (\d+) tests?", text)
count = int(m.group(1)) if m else 0
if r.returncode != 0: problems.append("unittest failed")
if count == 0: problems.append("zero tests ran")

# 2) expected vs actual
sys.path.insert(0, str(LAB))
import pipeline as pl
exp = json.loads((LAB / "expected_results.json").read_text())
fx = pl.load_fixture()
rep_valid = pl.validate_records(fx["records"])
rep_bad = pl.validate_records(exp["bad_batch"]["records"])
cmp = {
  "label": "SYNTHETIC fixture; pipeline verification only, not real-world or Kuzushiji-MNIST performance",
  "valid_fixture": {"expected": {"n_records": exp["valid_fixture"]["n_records"], "n_failures": exp["valid_fixture"]["n_failures"]},
                    "actual": {"n_records": rep_valid.n_records, "n_failures": len(rep_valid.failures)}},
  "bad_batch": {"expected": exp["bad_batch"]["failures"], "actual": [list(f.as_tuple()) for f in rep_bad.failures]},
}
cmp["match"] = (cmp["valid_fixture"]["expected"] == cmp["valid_fixture"]["actual"]
                and cmp["bad_batch"]["expected"] == cmp["bad_batch"]["actual"])
(OUT / "expected_vs_actual.json").write_text(json.dumps(cmp, indent=1))
if not cmp["match"]: problems.append("expected != actual")

# 3) mutation check
tmp = Path(tempfile.mkdtemp())
try:
    shutil.copytree(LAB, tmp / "lab", ignore=shutil.ignore_patterns("__pycache__"))
    p = tmp / "lab" / "expected_results.json"
    d = json.loads(p.read_text()); d["bad_batch"]["failures"][0][2] = "DELIBERATELY WRONG"
    p.write_text(json.dumps(d))
    mr = run(tmp / "lab")
    mutated_failed = mr.returncode != 0
    (OUT / "mutation_output.txt").write_text(mr.stdout + mr.stderr)
finally:
    shutil.rmtree(tmp, ignore_errors=True)
if not mutated_failed: problems.append("mutation was NOT detected")

(OUT / "versions.txt").write_text(
    f"python {platform.python_version()}\nplatform {platform.platform()}\n"
    "third-party packages: none (standard library only)\n"
    f"unittest tests run: {count}\n")
summary = {"tests_run": count, "unittest_exit": r.returncode, "expected_matches_actual": cmp["match"],
           "mutation_detected": mutated_failed, "problems": problems}
(OUT / "summary.json").write_text(json.dumps(summary, indent=1))
print(json.dumps(summary, indent=1))
sys.exit(1 if problems else 0)
