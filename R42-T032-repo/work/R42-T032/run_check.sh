#!/bin/sh
# Offline, CPU-only check. Exits non-zero on any failure.
set -e
cd "$(dirname "$0")/../.."
python3 --version > work/R42-T032/tool_versions.txt 2>&1
python3 -m unittest discover -s course-labs/r42-t032 -p "test_*.py" -v > work/R42-T032/test_output.txt 2>&1
cat work/R42-T032/test_output.txt
grep -E "^Ran [1-9][0-9]* tests" work/R42-T032/test_output.txt
