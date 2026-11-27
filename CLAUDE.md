# CLAUDE.md -- mrPyTools

Read HANDOFF.md first ("Start here"): it holds the project's whole state, how the work is done,
the decisions agreed with the user and the safety rules for his data.

~/proj/CLAUDE.md belongs to a different project (~/proj/mrtools-python, a separate Python port):
its conventions -- scipy, nibabel, nilearn, trimesh, black/ruff/mypy, tests/unit, a web frontend
-- do not apply here. mrPyTools uses numpy only in the package (scipy only for a few test
cross-checks), MATLAB's names and 1-based numbers in its API, and the conventions in
notes/05_phase1_design.md.
