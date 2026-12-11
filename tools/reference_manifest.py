#!/usr/bin/env python3
"""Status of the MATLAB reference files, and the manifest that records them.

    python tools/reference_manifest.py              every suite: missing (and the MATLAB command
                                                    that makes the file), or the file's SHA-256,
                                                    size, date, MATLAB version, mrTools commit,
                                                    script and arguments, and whether it is the
                                                    file validation/reference_manifest.json records
    python tools/reference_manifest.py --update     record the files present in the manifest
    python tools/reference_manifest.py --update phase4 phase5
                                                    ... only these suites' files

Run it in the venv (or any Python with numpy and mrpytools' src/ next to this file). After
re-running a check script in MATLAB: --update that suite, run ``python -m pytest
--require-reference``, commit the manifest. The suites live in tests/_reference.py (see its
docstring for what the states mean); README.md, "Validation status", has the procedure.

The commands and arguments shown name the data sets' folders of this computer: from their
environment variables or tests/local_data_paths.json (tests/_example_data.py), read here as
pytest reads it; the manifest itself records them as $MRPY_TEST_... (the repository is public).

A tools/ script rather than a ``mrpytools`` subcommand: the reference files and the manifest
exist only in a git checkout (validation/ is not part of the installed package, and the files
are git-ignored per machine), and the suite registry belongs to the test suite.
"""

import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "tests"))
try:
    import mrpytools  # noqa: F401
except ImportError:                     # not installed: use the checkout's
    sys.path.insert(0, os.path.join(REPO, "src"))

import _reference  # noqa: E402

if __name__ == "__main__":
    _reference.load_local_paths()          # (tests/local_data_paths.json, as tests/conftest.py)
    sys.exit(_reference.main(sys.argv[1:]))
