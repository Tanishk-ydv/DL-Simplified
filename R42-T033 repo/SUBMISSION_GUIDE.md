# How to submit R42-T033

1. Unzip, then copy `course-labs/r42-t033/` and `work/R42-T033/` into your clone
   of https://github.com/s-and-ai-ru-2/DL-Simplified (not abhisheks008's).
   Optional: copy `.gitignore.sample` content into `.gitignore`.
2. Terminal, from the repo root:
   ```
   git checkout -b R42-T033
   git add course-labs/r42-t033
   git add -f work/R42-T033
   git commit -m "Add R42-T033 majority-class baseline on synthetic 4x4 fixture"
   git push -u origin R42-T033:student/2601010362
   ```
   Step 7 names the branch R42-T033; the assignment table names
   `student/2601010362`. This pushes your local R42-T033 to the assigned name.
3. On GitHub open the org repo -> Compare & pull request.
   - base repository: s-and-ai-ru-2/DL-Simplified, base branch: main
   - compare branch: student/2601010362
   - paste PR_DESCRIPTION.md as the description (replace #<issue-number>)
4. Request the instructor under Reviewers.
5. Paste the PR link on the issue and tick the submission checklist.
6. Later, for any upstream branch: `git rm -r work/R42-T033`.
