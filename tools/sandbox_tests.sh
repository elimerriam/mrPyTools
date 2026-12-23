#!/bin/bash
# Run mrPyTools' test suite inside the Claude/Cowork sandbox (an Ubuntu VM with Python 3.10 and
# numpy, but no pytest and no PyPI). Not needed on the Mac, where the venv has everything:
#     source .venv/bin/activate.csh; rehash; python -m pytest -rs
#
# Usage (bash; paths are found relative to this file):
#   tools/sandbox_tests.sh setup           once per VM boot (/tmp does not survive a restart):
#                                          copy pytest from the Mac's .venv, plus tomli and
#                                          exceptiongroup, which Python 3.10 needs, into /tmp/pp-UID
#   tools/sandbox_tests.sh a-d             one part of the suite: tests/test_[a-d]*.py
#   tools/sandbox_tests.sh e-g             ... test_[e-g]*.py
#   tools/sandbox_tests.sh h-m             ... test_[h-m]*.py
#   tools/sandbox_tests.sh n-r             ... test_[n-r]*.py
#   tools/sandbox_tests.sh s-z             ... test_[s-z]*.py
#   tools/sandbox_tests.sh g1 (g2, g3, g4) test_g*.py in four parts: with the GLM_v2 MATLAB
#                                          references present (2026-11-29) test_[g-g] alone
#                                          runs past the limit. The twenty parts that fit:
#                                          a-d al e-f g1 g2 g3 g4 h-m n-p prf1 prf2 prf3 prf4 q-r
#                                          s-s t-z tut tut6 tut7 tut7f tut8 (a-d leaves out
#                                          test_align*.py, which is part al: mrAlign's tests,
#                                          2026-12-01; n-p leaves out test_prf*.py, part prf:
#                                          pRFv2's, 2026-12-02 -- in three parts since
#                                          2026-12-03: prf1 its reference tests, prf2 the
#                                          driver-level ones, prf3 the rest; prf4 the
#                                          model-comparison tests since 2026-12-04; t-z leaves
#                                          out test_tutorial*.py since 2026-12-08: tut is
#                                          test_tutorials.py, tut6 tutorial 6's file, tut7 and
#                                          tut7f tutorial 7's, tut8 tutorial 8's since 2026-12-20)
#                                          (any letter range works; these five take 35-125 s
#                                          each with the eight MATLAB references of the work
#                                          Mac, 2026-11-28; e-m in one part takes ~125 s alone
#                                          and is cut off when other agents load the VM)
#                                          Run the parts as separate shell commands:
#                                          one command is cut off at ~180 s, the suite takes ~7 min
#                                          WITH ALL FIVE DATA SETS (2026-12-10: every session-marked
#                                          test runs) a-d, g2, g4, s-s and h-m run past the limit:
#                                          run a-b c1 c2 d-d (for a-d), g2a g2b, g4a g4b, s1 s2 and
#                                          h-l m-m instead -- 26 parts, 20-150 s each, ~45 min
#   tools/sandbox_tests.sh FILE... [ARGS]  given test files and pytest arguments, e.g.
#                                          tools/sandbox_tests.sh tests/test_glm.py -k contrast -x
#
# Runs `setup` first if it has not been run. The example data are used when their folders are
# connected to the session: tests/local_data_paths.json (not in git; tests/_example_data.py) says
# where each data set is on the computer that holds it, and the sandbox shows a connected folder
# under its own name next to this repository, a folder inside a connected one below it -- so each
# entry is looked for as the longest trailing part of its path that exists under the mount point
# (a configured .../freesurfer/<subject>/surfRelax is found as <mnt>/freesurfer/<subject>/surfRelax
# when the freesurfer folder is connected); a session counts only with its mrSession.mat. A
# variable already set (MRPY_TEST_SESSION=... tools/sandbox_tests.sh ...) wins; tests that need
# missing data skip. pytest's temporary directories are deleted before and after every
# run: one full run leaves ~1.5 GB, and a full disk shows up as hundreds of OSErrors that look like
# code bugs. tests/conftest.py itself sets MRPY_STRICT_ARRAYS, MRPY_MRDEFAULTS and MRPY_LOG_FILE.
# MRPY_SANDBOX_PYTHONPATH, if set, is put first on PYTHONPATH: e.g. a folder of one's own TMPDIR
# with a sitecustomize.py of `import os; os.fsync = lambda fd: None` when the VM's fsync is slow.
set -u
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# The data folders are mounted at <mnt>. The repository is mounted there as <mnt>/mrPyTools and,
# when ~/proj is connected, is visible again as <mnt>/proj/mrPyTools: find <mnt> from either.
MNT="$(dirname "$REPO")"
if [ "$(basename "$MNT")" = "proj" ] && [ -d "$(dirname "$MNT")/proj" ] \
        && [ ! -d "$MNT/proj" ]; then
    MNT="$(dirname "$MNT")"
fi
# Per-user paths: the VM (and its /tmp) can outlive a session, and a later session runs as another
# user who can neither read nor delete the previous one's /tmp/pp (its directories are mode 700).
PP=/tmp/pp-$(id -u)
INI=/tmp/pytest-$(id -u).ini

clean() { rm -rf /tmp/pytest-of-* "${TMPDIR:-/tmp}"/pytest-of-* 2>/dev/null; }

# The data sets as they appear in the sandbox: one NAME=folder line per entry of
# tests/local_data_paths.json whose variable is not set already and whose path's longest trailing
# part exists under $MNT (a *_SESSION folder only with its mrSession.mat). Only the exact paths
# derived from the entries are looked at: no folder under $MNT is listed.
data_sets() {
    [ -f "$REPO/tests/local_data_paths.json" ] || return 0
    python3 - "$REPO/tests/local_data_paths.json" "$MNT" <<'PYEOF'
import json, os, sys
entries = json.load(open(sys.argv[1], encoding="utf-8"))
mnt = sys.argv[2]
for name, path in entries.items():
    if not path or os.environ.get(name):
        continue
    parts = [p for p in os.path.normpath(str(path)).split(os.sep) if p and p != "~"]
    for k in range(len(parts)):                     # the longest trailing part first
        d = os.path.join(mnt, *parts[k:])
        if (os.path.isfile(os.path.join(d, "mrSession.mat")) if name.endswith("_SESSION")
                else os.path.isdir(d)):
            print(f"{name}={d}")
            break
PYEOF
}

setup() {
    local site old p
    site="$(ls -d "$REPO"/.venv/lib/python3*/site-packages 2>/dev/null | head -1)"
    if [ -z "$site" ]; then
        echo "no .venv in $REPO: create it on the Mac (HANDOFF.md, 'Setting up another machine')"
        return 1
    fi
    rm -rf "$PP" && mkdir -p "$PP"
    for p in _pytest pytest py.py pluggy iniconfig packaging pygments; do
        cp -r "$site/$p" "$PP/" || return 1
    done
    cp -r "$site"/pluggy-*.dist-info "$site"/pytest-*.dist-info "$PP/"   # (needed for -v)
    if ! python3 -c 'import sys; sys.exit(sys.version_info < (3, 11))'; then
        # Python < 3.11 also needs tomli and exceptiongroup (pure Python): from the repository's
        # .venv (pyproject's test extra installs them, also on 3.13 where pytest needs neither),
        # else from ~/proj/mrtools-python's venv (the work Mac's older venv)
        old=""
        for d in "$site" "$(ls -d "$MNT"/proj/mrtools-python/venv/lib/python3*/site-packages \
                            2>/dev/null | head -1)"; do
            if [ -n "$d" ] && [ -d "$d/tomli" ] && [ -d "$d/exceptiongroup" ]; then
                old="$d"; break
            fi
        done
        if [ -z "$old" ]; then
            echo "Python < 3.11 also needs tomli and exceptiongroup: on the Mac, in the venv," \
                 "pip install -e '.[test,gui]' (or pip install tomli exceptiongroup)"
            return 1
        fi
        cp -r "$old/tomli" "$old/exceptiongroup" "$PP/" || return 1
    fi
    # (the filter as in pyproject.toml: numpy >= 2.5 on the Mac raises where this numpy only warns)
    printf '[pytest]\nmarkers =\n    session: needs an example session\n    gui: needs Qt\nfilterwarnings =\n    error:Conversion of an array with ndim > 0 to a scalar:DeprecationWarning\n' > "$INI"
    echo "pytest copied into $PP from $site; $INI written"
}

run() {
    local d status name
    [ -d "$PP/pytest" ] && [ -f "$INI" ] || setup || return 1
    # (MRPY_SANDBOX_PYTHONPATH: folders put first, e.g. one with a sitecustomize.py holding
    # `import os; os.fsync = lambda fd: None` for a run of one's own when the VM's fsync is slow --
    # instead of one in $PP, which every run of this user would pick up)
    export PYTHONDONTWRITEBYTECODE=1 \
        PYTHONPATH="${MRPY_SANDBOX_PYTHONPATH:+$MRPY_SANDBOX_PYTHONPATH:}$PP:$REPO/src"
    while IFS='=' read -r name d; do
        [ -n "$name" ] && export "$name=$d"
    done < <(data_sets)
    echo "data: $(env | grep '^MRPY_TEST_' | sed 's/=.*//' | sort | tr '\n' ' ')"
    clean
    cd "$REPO" || return 1
    timeout 170 python3 -m pytest -c "$INI" --rootdir="$REPO" -q -p no:cacheprovider "$@"
    status=$?
    clean
    return $status
}

case "${1:-}" in
    setup) setup ;;
    a-d) shift; run $(ls "$REPO"/tests/test_[a-d]*.py | grep -v '/test_align') "$@" ;;
    al) shift; run "$REPO"/tests/test_align*.py "$@" ;;
    n-p) shift; run $(ls "$REPO"/tests/test_[n-p]*.py | grep -v '/test_prf') "$@" ;;
    prf) shift; run "$REPO"/tests/test_prf*.py "$@" ;;
    # (test_prf*.py alone took 165 s of the ~170 s limit on 2026-12-03: its parts -- prf1 the
    # reference tests (MATLAB's prffit, prf, hrflib; AFNI's afniprf6 with the script's self-tests),
    # prf2 the driver-level tests, prf3 the rest)
    prf1) shift; run "$REPO"/tests/test_prf_fit_reference.py "$REPO"/tests/test_prf_reference.py \
                     "$REPO"/tests/test_prf_hrflibrary_reference.py \
                     "$REPO"/tests/test_prf_elliptical_afni.py "$@" ;;
    prf2) shift; run "$REPO"/tests/test_prf_driver.py $(ls "$REPO"/tests/test_prf*_app.py) "$@" ;;
    # (2026-12-22 prf2 ran past the limit under load: prf2a/prf2b split it)
    prf2a) shift; run "$REPO"/tests/test_prf_driver.py $(ls "$REPO"/tests/test_prf_cv*_app.py) "$@" ;;
    prf2b) shift; run $(ls "$REPO"/tests/test_prf*_app.py | grep -v '/test_prf_cv') "$@" ;;
    # (prf3 took 157 s on 2026-12-04 with the model-comparison tests: those are part prf4 since;
    # 2026-12-22 prf3 and prf4 each ran past the limit again: prf3a/prf3b and prf4a/prf4b split
    # them -- run those four in their place)
    prf3|prf3a|prf3b) part="$1"; shift
         files=$(ls "$REPO"/tests/test_prf*.py | grep -v -e '_reference.py' -e '_afni.py' \
                       -e '_app.py' -e '/test_prf_driver.py' -e '/test_prf_crossval.py' \
                       -e '/test_prf_divnorm_neural.py' -e '/test_prf_nested_start.py' \
                       -e '/test_prf_model_comparison_sim_tool.py' \
                       -e '/test_prf_v1_truths_tool.py' -e '/test_prf_compare_cv_tool.py' \
                       -e '/test_prf_cv_trio_tool.py')
         case "$part" in
             prf3a) files=$(echo "$files" | head -n 5) ;;
             prf3b) files=$(echo "$files" | tail -n +6) ;;
         esac
         run $files "$@" ;;
    prf4) shift; run "$REPO"/tests/test_prf_crossval.py "$REPO"/tests/test_prf_divnorm_neural.py \
                     "$REPO"/tests/test_prf_nested_start.py \
                     "$REPO"/tests/test_prf_model_comparison_sim_tool.py \
                     "$REPO"/tests/test_prf_v1_truths_tool.py \
                     "$REPO"/tests/test_prf_compare_cv_tool.py \
                     "$REPO"/tests/test_prf_cv_trio_tool.py "$@" ;;
    prf4a) shift; run "$REPO"/tests/test_prf_crossval.py "$REPO"/tests/test_prf_divnorm_neural.py \
                      "$REPO"/tests/test_prf_nested_start.py \
                      "$REPO"/tests/test_prf_model_comparison_sim_tool.py \
                      "$REPO"/tests/test_prf_v1_truths_tool.py "$@" ;;
    prf4b) shift; run "$REPO"/tests/test_prf_compare_cv_tool.py \
                      "$REPO"/tests/test_prf_cv_trio_tool.py "$@" ;;
    # (the tutorials' end-to-end tests, tests/test_tutorial*.py, took ~150 s of the ~170 s limit
    # for test_tutorials.py alone when the VM's fsync was slow, 2026-12-08: t-z leaves them out,
    # and they run one file a part -- tut, test_tutorials.py (tutorials 1-5 and the checks of
    # every tutorial's text); tut6, tutorial 6's; tut7 and tut7f, tutorial 7's and its 'going
    # further')
    tut) shift; run "$REPO"/tests/test_tutorials.py "$@" ;;
    tut6) shift; run "$REPO"/tests/test_tutorial_retinotopy.py "$@" ;;
    tut7) shift; run "$REPO"/tests/test_tutorial_prf.py "$@" ;;
    tut7f) shift; run $(ls "$REPO"/tests/test_tutorial_prf_*.py) "$@" ;;
    tut8) shift; run "$REPO"/tests/test_tutorial_rois.py "$@" ;;
    t-z) shift; run $(ls "$REPO"/tests/test_[t-z]*.py | grep -v '/test_tutorial') "$@" ;;
    # (with all five data sets configured, 2026-12-10, a-d, g2, g4 and s-s run past the limit --
    # a-d 215 s, g2 205 s, g4 180 s, s-s 180 s: their smaller parts; h-m: h-l and m-m below)
    a-b) shift; run $(ls "$REPO"/tests/test_[a-b]*.py | grep -v '/test_align') "$@" ;;
    c1) shift; run "$REPO"/tests/test_c[a-l]*.py "$@" ;;
    c2) shift; run "$REPO"/tests/test_c[m-z]*.py "$@" ;;
    g2a) shift; run "$REPO"/tests/test_glmv2_analysis_reference.py "$@" ;;
    g2b) shift; run "$REPO"/tests/test_glmv2_analysis.py "$@" ;;
    g4a) shift; run "$REPO"/tests/test_glmv2_[j-z]*.py "$@" ;;
    g4b) shift; run "$REPO"/tests/test_glmv2plots*.py "$REPO"/tests/test_glmv2tools*.py "$@" ;;
    s1) shift; run "$REPO"/tests/test_s[a-e]*.py "$@" ;;
    s2) shift; run "$REPO"/tests/test_s[f-z]*.py "$@" ;;
    [a-z]-[a-z]) part="$1"; shift; run "$REPO"/tests/test_[$part]*.py "$@" ;;
    # test_g* alone runs past the ~170 s limit once the GLM_v2 MATLAB references are present:
    # its four parts
    g1) shift; run "$REPO"/tests/test_glm.py "$REPO"/tests/test_glm_reference.py \
                   "$REPO"/tests/test_glmplot*.py "$REPO"/tests/test_gui*.py "$@" ;;
    g2) shift; run "$REPO"/tests/test_glmv2_analysis*.py "$@" ;;
    g3) shift; run "$REPO"/tests/test_glmv2_[d-i]*.py "$@" ;;
    g4) shift; run "$REPO"/tests/test_glmv2_[j-z]*.py "$REPO"/tests/test_glmv2plots*.py \
                   "$REPO"/tests/test_glmv2tools*.py "$@" ;;
    ""|-h|--help) awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0" ;;
    *) run "$@" ;;
esac
