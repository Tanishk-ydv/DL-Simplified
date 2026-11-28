#!/bin/sh
# Run from repo root. Saves inputs, expected vs actual, versions, test output.
set -u
OUT=work/R42-T034
python3 --version > $OUT/versions.txt 2>&1
cp course-labs/r42-t034/fixture.json $OUT/input_fixture.json
python3 - > $OUT/expected_vs_actual.txt <<'PY'
import sys; sys.path.insert(0, "course-labs/r42-t034")
import pipeline as P
p, r, f = P.precision_recall_f1([1,1,0,0],[1,0,1,0])
print("precision expected 0.5 actual", p)
print("recall    expected 0.5 actual", r)
print("MAE       expected %.6f actual %.6f" % (2/3, P.mae([1,2,3],[1,3,2])))
PY
python3 -m unittest discover -s course-labs/r42-t034 -p "test_*.py" -v > $OUT/test_output.txt 2>&1
RC=$?
cat $OUT/test_output.txt
exit $RC
