"""Evidence + checks for R42-T035. Exits non-zero if any check fails.
Run from anywhere:  python3 work/R42-T035/run_checks.py
Offline, CPU-only, bounded. SYNTHETIC fixture: pipeline verification only."""
import json, os, platform, re, shutil, subprocess, sys, tempfile
from pathlib import Path

WORK = Path(__file__).resolve().parent
ROOT = WORK.parents[1]
LAB = ROOT / "course-labs" / "r42-t035"
CMD = [sys.executable, "-m", "unittest", "discover", "-s", "course-labs/r42-t035", "-p", "test_*.py"]
ENV = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
failures = []


def run_unittest(cwd, cmd):
    r = subprocess.run(cmd, cwd=cwd, env=ENV, capture_output=True, text=True, timeout=120)
    m = re.search(r"Ran (\d+) tests?", r.stderr)
    return r.returncode, int(m.group(1)) if m else 0, r.stdout + r.stderr


def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}")
    if not ok:
        failures.append(name)


# 1. tool versions
import numpy
versions = f"python {platform.python_version()}\nnumpy {numpy.__version__}\nplatform {platform.platform()}\n"
(WORK / "versions.txt").write_text(versions)

# 2. inputs
inp = WORK / "inputs"
shutil.rmtree(inp, ignore_errors=True)
shutil.copytree(LAB / "fixture", inp)

# 3. required unittest command
rc, n, out = run_unittest(ROOT, CMD)
(WORK / "unittest_output.txt").write_text(out)
check("required unittest command exits 0", rc == 0, f"(rc={rc})")
check("test count is non-zero", n > 0, f"(ran {n})")

# 4. expected vs actual
sys.path.insert(0, str(LAB))
import pipeline as p
records = p.load_records(LAB / "fixture" / "records.csv")
splits = p.Splits.from_assignments(records, p.load_split_assignments(LAB / "fixture" / "splits.csv"))
pipe = p.TextPipeline().fit(splits)
expected = json.loads((LAB / "fixture" / "expected.json").read_text())
actual = {"vocabulary": dict(pipe.vocabulary), "max_len": pipe.max_len}
for s in ("train", "validation", "test"):
    b = pipe.transform(getattr(splits, s))
    actual[s] = {"record_ids": list(b.record_ids), "input_ids": b.input_ids.tolist(),
                 "labels": b.labels.tolist(), "lengths": b.lengths.tolist(),
                 "shape": list(b.input_ids.shape), "dtype": str(b.input_ids.dtype), "unk_count": b.unk_count}
exp_cmp = {k: v for k, v in expected.items() if k != "note"}
(WORK / "expected_vs_actual.json").write_text(json.dumps(
    {"label": "SYNTHETIC pipeline verification; no real-world performance claim",
     "expected": exp_cmp, "actual": actual, "match": exp_cmp == actual}, indent=2))
check("expected == actual", exp_cmp == actual)

# 5. contamination fixture rejected
try:
    p.Splits.from_assignments(records, p.load_split_assignments(LAB / "fixture" / "contaminated_splits.csv"))
    check("contamination fixture rejected", False)
except p.ContaminationError as e:
    check("contamination fixture rejected", True, f"({e})")

# 6. mutation: deliberately change an expected value -> suite MUST fail
with tempfile.TemporaryDirectory() as d:
    copy = Path(d) / "r42-t035"
    shutil.copytree(LAB, copy, ignore=shutil.ignore_patterns("__pycache__"))
    ej = copy / "fixture" / "expected.json"
    data = json.loads(ej.read_text())
    data["train"]["input_ids"][0][0] = 9
    ej.write_text(json.dumps(data))
    rc2, n2, out2 = run_unittest(d, [sys.executable, "-m", "unittest", "discover", "-s", "r42-t035", "-p", "test_*.py"])
    (WORK / "mutation_output.txt").write_text(out2)
    check("mutated expected value makes tests fail (non-zero)", rc2 != 0 and n2 > 0, f"(rc={rc2}, ran {n2})")

print("RESULT:", "FAILED " + str(failures) if failures else "ALL CHECKS PASSED")
sys.exit(1 if failures else 0)
