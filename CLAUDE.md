# CLAUDE.md -- mrPyTools

Read HANDOFF.md first ("Start here"): it holds the project's whole state, how the work is done,
the decisions agreed with the user and the safety rules for his data. HANDOFF.local.md in the
repository's root (not in git) holds this computer's private notes -- where the data are, the
backups, the git identity: read it too.

**The repository is public since 2026-12-10: never write subject codes, scan dates, data paths or
personal details into tracked files (code, tests, docs, HANDOFF.md, commit messages); the tests
find the data through environment variables or tests/local_data_paths.json (not in git):
tests/_example_data.py.**

~/proj/CLAUDE.md belongs to a different project (~/proj/mrtools-python, a separate Python port):
its conventions -- scipy, nibabel, nilearn, trimesh, black/ruff/mypy, tests/unit, a web frontend
-- do not apply here. mrPyTools uses numpy only in the package (scipy only for a few test
cross-checks), MATLAB's names and 1-based numbers in its API, and the conventions in
notes/05_phase1_design.md.
