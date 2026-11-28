## R42-T035 - SMS spam (LSTM): preprocessing contract
Student: Tanishk Yadav (2601010362) | Branch: `R42-T035` | Closes #<issue-number>

**Base repository: the S-AI-Projects organisation fork (not upstream abhisheks008/DL-Simplified).**

### What
New scoped contribution `course-labs/r42-t035/`: whitespace tokens, training-only vocabulary, explicit `<unk>` ID (1),
`<pad>` (0). Fixture is **synthetic** (t1..t6); results are pipeline verification, not real-world/clinical evidence.

### Result
Vocabulary `<pad>0 <unk>1 red2 apple3 green4 blue5 sky6 dark7`; train ids `[[2,3],[4,3],[5,6],[7,6]]`,
validation `[[2,1]]`, test `[[5,1]]`; dtype int64, shapes (4,2)/(1,2)/(1,2).

### Checks
`python3 -m unittest discover -s course-labs/r42-t035 -p "test_*.py"` -> 24 tests OK.
Evidence (versions, inputs, expected vs actual, mutation check): `work/R42-T035/` (`run_checks.py`).
- [x] values/dtype/shape asserted
- [x] held-out fitting impossible via public interface
- [x] contamination fixture rejected
- [x] check fails when an expected value is deliberately changed

### Notes
Remove `work/R42-T035/` from any later upstream branch. No upstream PR from this task.
Reviewer: @<instructor-handle>
