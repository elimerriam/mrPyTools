#!/bin/sh
#
# afni_prf6_check.sh -- an external reference for mrPyTools' elliptical pRF model
# ('gaussian-elliptical', models.elliptical_rf), made by AFNI itself: the 2-D Gaussian images and
# the model time courses of AFNI's Conv_PRF_6 -- version 1.2 of 20 Jun 2018, the ellipse as
# corrected after Silson, Reynolds, Kravitz & Baker (2018, J Neurosci 38:2294; correction
# 38:9303) -- and of the pre-2018 model AFNI keeps as Conv_PRF_6_BAD, for a designed table of
# parameters.
#
# Usage, from the repository's folder, with AFNI on the PATH (it needs no data; it should take
# about a minute -- not timed yet):
#
#     sh validation/afni_prf6_check.sh
#
# Version 3 ran to its end on the work Mac on 2026-12-04 (AFNI_26.3.14): get_afni_model_PRF_6
# worked for every case, and every run of get_afni_model_PRF_6_BAD crashed (exit status 139) --
# it needs a stimulus of 144 frames, which version 4 gives it (below).
#
# POSIX sh (macOS's /bin/sh, dash, bash, zsh), so that it runs the same from any login shell. It
# replaces a tcsh script that stopped on the user's Mac at its first here-document (tcsh ends one
# only at a line equal to the word as written, quotes included); the parameter table and the
# sidecar's writer are now files beside it, which it reads (tests/test_prf_elliptical_afni.py
# reads and runs them too):
#
#   validation/afni_prf6_cases.txt      the parameter table: one case per line
#   validation/afni_prf6_sidecar.awk    the records -> JSON writer of the sidecar (any POSIX awk)
#
# It writes two files and nothing else (both git-ignored; tests/_reference.py registers them as
# the reference suite 'afniprf6', tests/test_prf_elliptical_afni.py compares with them; AFNI's
# own log of the commands it runs, ~/.afni.log, is switched off: AFNI_DONT_LOGFILE):
#
#   validation/reference_afniprf6.nii   float32, 101 x 101 x 1 x N: the stimulus frames, then
#                                       for each case and model the sub-bricks of the Gauss file
#                                       AFNI writes (the Gaussian, the first stimulus mask)
#   validation/reference_afniprf6.json  the sidecar: the AFNI version, the date, the platform,
#                                       this script's version, the stimuli, the parameter
#                                       table in AFNI's units, each run's exit status, output,
#                                       error output (AFNI 26: the time course is in it), the
#                                       number of values of the time course and the volumes,
#                                       whether get_afni_model_PRF_6_BAD was there
#
# Everything else happens in a new temporary folder (mktemp -d in $TMPDIR, else /tmp), removed at
# the end -- also on an error or an interrupt (Ctrl-C). A failed AFNI call is recorded in the
# sidecar with its error output and the next case goes on. Exit status: 0 all runs succeeded,
# 2 the files were written but some runs failed, 1 nothing was written (or interrupted). Then, in
# the venv:
#
#     python tools/reference_manifest.py --update=afniprf6
#     python -m pytest tests/test_prf_elliptical_afni.py --require-reference -rs
#
# How the model is driven (AFNI's help of model_conv_PRF_6.c and get_afni_model_PRF_6):
#   AFNI_MODEL_PRF_STIM_DSET      a 2-D+time stimulus made here with 3dcalc: 101 x 101 pixels
#                                 (odd, so that the centre is a pixel), 83 frames (stim+orig);
#                                 for the runs of get_afni_model_PRF_6_BAD alone the same 83
#                                 frames followed by 61 blank ones (stim_bad+orig: below)
#   AFNI_CONVMODEL_REF            a delta, the single value 1: the model's time course is then
#                                 A times the RF summed over each stimulus mask (AFNI demeans it)
#   AFNI_MODEL_PRF_ON_GRID        NO: the exact parameters, not a precomputed grid
#   AFNI_MODEL_PRF_PRECOMPUTE_EX  NO: exp computed, not looked up in a table
#   AFNI_MODEL_PRF_GAUSS_FILE     the dataset the model writes its 2-D Gaussian into
# get_afni_model_PRF_6 NT A x y sigma sigrat theta (NT = 83) prints the time course; the pre-2018
# get_afni_model_PRF_6_BAD takes A x y sigma sigrat theta -- no NT, which AFNI added to
# get_afni_model_PRF_6 alone (21 Jul 2020): its time series is 144 frames long (tslen 144, as the
# stimulus 'stim.144...' of AFNI's help example), and its model needs a stimulus of at least that
# many frames (model_conv_PRF_6.c's reset_stim_aperture_dset refuses one with fewer, printing
# "** PRF: dset nt = N, tslen = M", and conv_model goes on without it; the pre-2018 model printed
# the same): given the 83 frames, every run printed "** PRF: dset nt = 83, tslen = 144" and
# crashed (exit status 139; version 3 of this script, AFNI_26.3.14, 2026-12-04). So its runs get
# exactly 144 frames, the 83 and then 61 blank ones (made as the rest, with 3dcalc and 3dTcat; the
# sidecar's stimulus_bad): it should print 144 values, of which the first 83 are compared up to
# one scale and one offset (the blank frames add nothing but a shift of the mean the model
# subtracts). get_afni_model_PRF_6 keeps the 83 frames and NT = 83, its results comparable with
# version 3's. AFNI 26 prints only "-- have nt = N" on stdout, and the
# time course on stderr, after the model's messages, as one line "result:  v1  v2 ..."; the
# sidecar records both streams and, per run, the number of values (n_values, counted by
# afni_prf6_sidecar.awk: those of that line, or of an output of another form -- one value per
# line, ...). get_afni_model_PRF_6_BAD is optional (a cmake build of AFNI may not make it):
# without it its runs are left out (and its stimulus is not made), the sidecar says so
# (bad_available false) and the tests of the pre-2018 model skip. AFNI's units: x, y in [-1, 1]
# across the stimulus image, sigma relative to its radius (1 = the radius), sigrat >= 1, theta in
# [-pi/2, pi/2).
#
# For tests only: MRPY_AFNI_PRF6_TEST_OUTDIR, when set, names an existing folder the two files
# are written into instead of validation/ (tests/test_prf_elliptical_afni.py runs this script
# with stand-in AFNI programs that way). Never set it to make the real reference.

script_name=afni_prf6_check.sh
script_version=4
suite=afniprf6
n=101
nt_expected=83
# the length of get_afni_model_PRF_6_BAD's time series (its tslen: it takes no NT) -- the number
# of frames its stimulus needs
nt_bad=144

# whatever the environment holds: the standard field separators, no CDPATH (cd would print the
# folder and could go elsewhere), no file-name globbing anywhere (set -f: nothing here needs it),
# an unset variable is an error (set -u)
IFS=$(printf ' \t\n.')
IFS=${IFS%.}
unset CDPATH
set -u
set -f

# the words of $1 joined by single spaces (a program's printed number without its white space)
words() {
    set -- $1
    if [ $# -gt 0 ]; then
        printf '%s' "$*"
    fi
}

# is $1 an executable file (not a folder) in a folder of the PATH? (an empty entry is '.')
on_path() {
    _ifs=$IFS
    IFS=:
    for _d in ${PATH:-}; do
        IFS=$_ifs
        if [ -z "$_d" ]; then
            _d=.
        fi
        if [ -x "$_d/$1" ] && [ ! -d "$_d/$1" ]; then
            return 0
        fi
    done
    IFS=$_ifs
    return 1
}

here=$(pwd)

# ------------------------------------------------------------------------------ where we are
me=$0
valdir=$(dirname "$me")
if [ ! -d "$valdir" ]; then
    printf '** cannot find the folder of %s\n' "$me"
    exit 1
fi
valdir=$(cd "$valdir" && pwd)
if [ -z "$valdir" ]; then
    printf '** cannot enter the folder of %s\n' "$me"
    exit 1
fi
repo=$(dirname "$valdir")
if [ ! -f "$valdir/referenceMeta.m" ] || [ ! -f "$repo/tests/_reference.py" ]; then
    printf '** %s is not the validation folder of mrPyTools.\n' "$valdir"
    printf "   Run this script from the repository's folder: sh validation/%s\n" "$script_name"
    exit 1
fi
cases_file=$valdir/afni_prf6_cases.txt
sidecar_awk=$valdir/afni_prf6_sidecar.awk
for f in "$cases_file" "$sidecar_awk"; do
    if [ ! -f "$f" ] || [ ! -r "$f" ]; then
        printf '** %s is missing (it belongs beside %s); nothing was written\n' "$f" "$script_name"
        exit 1
    fi
done
outdir=$valdir
test_outdir=${MRPY_AFNI_PRF6_TEST_OUTDIR:-}
if [ -n "$test_outdir" ]; then
    if [ ! -d "$test_outdir" ]; then
        printf '** MRPY_AFNI_PRF6_TEST_OUTDIR (tests only) is not a folder: %s\n' "$test_outdir"
        exit 1
    fi
    outdir=$(cd "$test_outdir" && pwd)
    if [ -z "$outdir" ]; then
        printf '** cannot enter MRPY_AFNI_PRF6_TEST_OUTDIR: %s\n' "$test_outdir"
        exit 1
    fi
fi
out_nii=$outdir/reference_${suite}.nii
out_json=$outdir/reference_${suite}.json

printf "== %s, version %s: AFNI's Conv_PRF_6 and Conv_PRF_6_BAD\n" "$script_name" \
       "$script_version"
printf '   it will write %s\n' "$out_nii"
printf '             and %s\n' "$out_json"
if [ -n "$test_outdir" ]; then
    printf '   (a test run: MRPY_AFNI_PRF6_TEST_OUTDIR is set, validation/ is left alone)\n'
fi

# ------------------------------------------------------------------- the AFNI programs needed
missing=""
for prog in 3dcalc 3dTcat 3dinfo get_afni_model_PRF_6; do
    if ! on_path "$prog"; then
        missing="$missing $prog"
    fi
done
if [ -n "$missing" ]; then
    printf '** AFNI programs not found on the PATH:%s\n' "$missing"
    printf '   (install AFNI and put it on the PATH; nothing was written)\n'
    exit 1
fi
# the pre-2018 model's program is optional (a cmake build of AFNI may not make it): without it
# its runs are left out, the sidecar says so and the tests of the pre-2018 model skip
have_bad=0
if on_path get_afni_model_PRF_6_BAD; then
    have_bad=1
else
    printf '   get_afni_model_PRF_6_BAD is not on the PATH (a cmake build of AFNI may not make it):\n'
    printf '   the pre-2018 model is left out, and its tests will skip\n'
fi

# ------------------------------------------------------------------- a new temporary folder
# removed by the EXIT trap, whichever way the script ends (an INT, TERM or HUP signal exits
# through it with status 1); only a folder mktemp made, never an empty path or /
tmproot=${TMPDIR:-/tmp}
tmproot=${tmproot%/}
if [ -z "$tmproot" ] || [ ! -d "$tmproot" ]; then
    tmproot=/tmp
fi
tmp=""
cleanup() {
    cd "$here" 2> /dev/null || cd /
    if [ -n "$tmp" ] && [ "$tmp" != "/" ] && [ -d "$tmp" ]; then
        case $tmp in
            "$tmproot"/afniprf6?*) rm -rf "$tmp" ;;
        esac
    fi
}
on_exit() {
    _st=$?
    trap '' INT TERM HUP
    cleanup
    exit "$_st"
}
on_signal() {
    printf '** interrupted: nothing more is written, the temporary folder is removed\n'
    exit 1
}
trap on_exit EXIT
trap on_signal INT TERM HUP
tmp=$(mktemp -d "$tmproot/afniprf6XXXXXX") || tmp=""
if [ -z "$tmp" ] || [ ! -d "$tmp" ]; then
    tmp=""
    printf '** mktemp -d failed: nothing was written\n'
    exit 1
fi
if ! cd "$tmp"; then
    printf '** cannot enter %s: nothing was written\n' "$tmp"
    exit 1
fi
printf '   working in %s (removed at the end)\n' "$tmp"

# AFNI's behaviour, whatever the user's environment says (AFNI's README.environment): no command
# log in the home folder (AFNI_DONT_LOGFILE YES: most AFNI programs append their command line to
# ~/.afni.log), no compression of the datasets (NONE is none of AFNI_COMPRESSOR's compressors
# COMPRESS, GZIP, BZIP2, PIGZ: nothing is compressed, also where ~/.afnirc names one), no version
# check over the network (AFNI_VERSION_CHECK, the interactive afni's), no debug or help output of
# the models (model_conv_PRF_6.c reads AFNI_MODEL_DEBUG, AFNI_MODEL_DITER, AFNI_MODEL_HELP_ALL and
# AFNI_MODEL_HELP_CONV_PRF_6; the pre-2018 model presumably its own HELP_CONV_PRF_6_BAD)
export AFNI_DONT_LOGFILE=YES
export AFNI_COMPRESSOR=NONE
export AFNI_AUTOGZIP=NO
export AFNI_VERSION_CHECK=NO
export AFNI_MODEL_DEBUG=0
export AFNI_MODEL_DITER=-1
export AFNI_MODEL_HELP_ALL=NO
export AFNI_MODEL_HELP_CONV_PRF_6=NO
export AFNI_MODEL_HELP_CONV_PRF_6_BAD=NO

# ------------------------------------------------------------------- provenance
printf '== recording the AFNI version and the platform\n'
if ! afni -ver > afni_ver.txt 2>&1 < /dev/null; then
    3dcalc -ver > afni_ver.txt 2>&1 < /dev/null
fi
uname -a > uname.txt 2>&1
platform="$(uname -s) $(uname -m)"
when=$(date '+%Y-%m-%d %H:%M:%S')
utc_offset=$(date '+%z')
head -n 1 afni_ver.txt

# the records the sidecar is made from (afni_prf6_sidecar.awk): one per line, tab-separated
printf 'r\tformat\t1\n' > records.tsv
printf 's\tsuite\t%s\n' "$suite" >> records.tsv
printf 's\tscript\tafni_prf6_check.sh\n' >> records.tsv
printf 'r\tscript_version\t%s\n' "$script_version" >> records.tsv
printf 'r\targuments\t[]\n' >> records.tsv
printf 's\tdate\t%s\n' "$when" >> records.tsv
printf 's\tutc_offset\t%s\n' "$utc_offset" >> records.tsv
printf 's\tplatform\t%s\n' "$platform" >> records.tsv
printf 'f\tuname\tuname.txt\n' >> records.tsv
printf 'f\tafni_version\tafni_ver.txt\n' >> records.tsv

# the mrPyTools commit of this script (read only: rev-parse, and status without index locks)
commit=""
modified=null
if git -C "$repo" rev-parse HEAD > git_head.txt 2> /dev/null < /dev/null; then
    commit=$(grep -E -o '[0-9a-f]{40}' git_head.txt | tail -n 1)
    if git --no-optional-locks -C "$repo" status --porcelain --untracked-files=no \
            > git_status.txt 2> /dev/null < /dev/null; then
        if [ -s git_status.txt ]; then
            modified=true
        else
            modified=false
        fi
    fi
fi
if [ -z "$commit" ]; then
    printf 'r\tmrpytools_commit\tnull\n' >> records.tsv
else
    printf 's\tmrpytools_commit\t%s\n' "$commit" >> records.tsv
fi
printf 'r\tmrpytools_modified\t%s\n' "$modified" >> records.tsv
if [ "$have_bad" = 1 ]; then
    printf 'r\tbad_available\ttrue\n' >> records.tsv
    printf 'r\tbad_missing\tnull\n' >> records.tsv
else
    printf 'r\tbad_available\tfalse\n' >> records.tsv
    printf 's\tbad_missing\t%s\n' "get_afni_model_PRF_6_BAD was not on the PATH (a cmake build of AFNI may not make it)" >> records.tsv
fi

# ------------------------------------------------------------------- the stimulus
# frame 0 an asymmetric block (the Gauss file's second sub-brick copies the first mask, which
# pins down the storage order), 1 blank, 2 the full field, 3-82 bars in 8 directions (d*45
# degrees in index space) at 10 positions each, 11 pixels wide. Bytes, 0 or 1, as AFNI's own
# example's 'bmask' (no scaling); the reference holds a float copy (stimf).
printf '== the stimulus: %s x %s pixels, %s frames (3dcalc, 3dTcat)\n' "$n" "$n" "$nt_expected"
stim_ok=1
3dcalc -a "jRandomDataset:${n},${n},1,1" -datum byte -nscale -prefix stim_marker \
       -expr "within(i,70,100)*within(j,0,15)" > log_stim.txt 2>&1 < /dev/null || stim_ok=0
3dcalc -a "jRandomDataset:${n},${n},1,1" -datum byte -nscale -prefix stim_blank -expr "0" \
       >> log_stim.txt 2>&1 < /dev/null || stim_ok=0
3dcalc -a "jRandomDataset:${n},${n},1,1" -datum byte -nscale -prefix stim_full -expr "1" \
       >> log_stim.txt 2>&1 < /dev/null || stim_ok=0
bars=""
for d in 0 1 2 3 4 5 6 7; do
    3dcalc -a "jRandomDataset:${n},${n},1,10" -datum byte -nscale -prefix "stim_bar${d}" \
           -expr "within((i-50)*cos(${d}*PI/4)+(j-50)*sin(${d}*PI/4)-(10*l-45),-5.5,5.5)" \
           >> log_stim.txt 2>&1 < /dev/null || stim_ok=0
    bars="$bars stim_bar${d}+orig"
done
if [ "$stim_ok" = 1 ]; then
    3dTcat -prefix stim stim_marker+orig stim_blank+orig stim_full+orig $bars \
           >> log_stim.txt 2>&1 < /dev/null || stim_ok=0
fi
if [ "$stim_ok" = 1 ]; then
    3dcalc -a stim+orig -datum float -prefix stimf -expr "a" \
           >> log_stim.txt 2>&1 < /dev/null || stim_ok=0
fi
nt=""
if [ "$stim_ok" = 1 ]; then
    nt=$(words "$(3dinfo -nt stim+orig 2>> log_stim.txt < /dev/null)")
    ntf=$(words "$(3dinfo -nv stimf+orig 2>> log_stim.txt < /dev/null)")
    if [ "$nt" != "$nt_expected" ] || [ "$ntf" != "$nt_expected" ]; then
        stim_ok=0
    fi
fi
if [ "$stim_ok" != 1 ]; then
    printf "** making the stimulus failed (frames: '%s'); nothing was written. The end of its log:\n" \
           "$nt"
    tail -n 20 log_stim.txt
    exit 1
fi
# get_afni_model_PRF_6_BAD's stimulus (its model needs nt_bad frames: the header): those frames,
# then blank ones, made as they were (bytes, 0); not made without the program
if [ "$have_bad" = 1 ]; then
    npad=$((nt_bad - nt))
    printf "== get_afni_model_PRF_6_BAD's stimulus: %s frames, those %s and %s blank ones (3dcalc, 3dTcat)\n" \
           "$nt_bad" "$nt" "$npad"
    3dcalc -a "jRandomDataset:${n},${n},1,${npad}" -datum byte -nscale -prefix stim_pad \
           -expr "0" >> log_stim.txt 2>&1 < /dev/null || stim_ok=0
    if [ "$stim_ok" = 1 ]; then
        3dTcat -prefix stim_bad stim+orig stim_pad+orig >> log_stim.txt 2>&1 < /dev/null \
            || stim_ok=0
    fi
    ntb=""
    if [ "$stim_ok" = 1 ]; then
        ntb=$(words "$(3dinfo -nt stim_bad+orig 2>> log_stim.txt < /dev/null)")
        nvb=$(words "$(3dinfo -nv stim_bad+orig 2>> log_stim.txt < /dev/null)")
        if [ "$ntb" != "$nt_bad" ] || [ "$nvb" != "$nt_bad" ]; then
            stim_ok=0
        fi
    fi
    if [ "$stim_ok" != 1 ]; then
        printf "** making get_afni_model_PRF_6_BAD's stimulus failed (frames: '%s'); nothing was written. The end of its log:\n" \
               "$ntb"
        tail -n 20 log_stim.txt
        exit 1
    fi
fi

# the delta 'HRF', and the model's settings
printf '1\n' > delta.1D
export AFNI_CONVMODEL_REF=delta.1D
export AFNI_MODEL_PRF_STIM_DSET=stim+orig
export AFNI_MODEL_PRF_ON_GRID=NO
export AFNI_MODEL_PRF_PRECOMPUTE_EX=NO

printf 'r\tnx\t%s\n' "$n" >> records.tsv
printf 'r\tny\t%s\n' "$n" >> records.tsv
printf 'r\tnt\t%s\n' "$nt" >> records.tsv
printf 'r\tstim_volumes\t[0, %s]\n' "$nt" >> records.tsv
printf 'r\tstimulus\t%s\n' '{"made_with": "3dcalc -a jRandomDataset:101,101,1,K -datum byte -nscale, then 3dTcat; the reference holds a float copy", "values": "0 or 1", "frames": [{"first": 0, "count": 1, "kind": "marker", "expr": "within(i,70,100)*within(j,0,15)"}, {"first": 1, "count": 1, "kind": "blank", "expr": "0"}, {"first": 2, "count": 1, "kind": "full field", "expr": "1"}, {"first": 3, "count": 80, "kind": "bars", "expr": "within((i-50)*cos(d*PI/4)+(j-50)*sin(d*PI/4)-(10*l-45),-5.5,5.5)", "order": "d = 0..7 (outer), l = 0..9"}]}' >> records.tsv
# get_afni_model_PRF_6_BAD's stimulus (not in the reference file: the stimulus, then blank frames)
if [ "$have_bad" = 1 ]; then
    printf 'r\tstimulus_bad\t%s\n' '{"frames": 144, "dataset": "stim_bad+orig", "made_with": "3dcalc -a jRandomDataset:101,101,1,61 -datum byte -nscale -expr 0, then 3dTcat stim+orig and those", "parts": [{"first": 0, "count": 83, "kind": "the stimulus (stim_volumes)"}, {"first": 83, "count": 61, "kind": "blank", "expr": "0"}], "used_by": "get_afni_model_PRF_6_BAD alone (AFNI_MODEL_PRF_STIM_DSET for its runs; get_afni_model_PRF_6 keeps stim+orig and NT = 83)", "why": "get_afni_model_PRF_6_BAD takes no NT: its time series is 144 long (tslen) and its model needs at least that many stimulus frames; given the 83 (script version 3, AFNI_26.3.14, 2026-12-04) every run printed ** PRF: dset nt = 83, tslen = 144 and crashed, exit status 139", "compared": "the first 83 of the 144 values it prints, up to one scale and one offset"}' >> records.tsv
else
    printf 'r\tstimulus_bad\tnull\n' >> records.tsv
fi
printf 'r\tenv\t%s\n' '{"AFNI_CONVMODEL_REF": "delta.1D: the single value 1", "AFNI_MODEL_PRF_STIM_DSET": "stim+orig; stim_bad+orig for the runs of get_afni_model_PRF_6_BAD (stimulus_bad)", "AFNI_MODEL_PRF_ON_GRID": "NO", "AFNI_MODEL_PRF_PRECOMPUTE_EX": "NO", "AFNI_MODEL_DEBUG": "0", "AFNI_MODEL_PRF_GAUSS_FILE": "gauss_CASE_MODEL (AFNI format, one per run)", "AFNI_DONT_LOGFILE": "YES"}' >> records.tsv
printf 'r\tprograms\t%s\n' '{"fixed": "get_afni_model_PRF_6 NT A x y sigma sigrat theta", "bad": "get_afni_model_PRF_6_BAD A x y sigma sigrat theta (no NT: its time series is 144 long; run on stimulus_bad; the number of values it printed is n_values)"}' >> records.tsv

# ------------------------------------------------------------------- the runs
# one case per line of afni_prf6_cases.txt (# lines are comments): name, role, A, x, y, sigma,
# sigrat, theta (AFNI's units), the purpose (the rest of the line, its words joined by single
# spaces). Every program reads /dev/null, not the table.
if [ "$have_bad" = 1 ]; then
    models="fixed bad"
    printf '== the cases: get_afni_model_PRF_6 and get_afni_model_PRF_6_BAD\n'
else
    models="fixed"
    printf '== the cases: get_afni_model_PRF_6 (get_afni_model_PRF_6_BAD not on the PATH)\n'
fi
tcat=""
errs_fixed=""
errs_bad=""
vol=$nt
nruns=0
nfail=0
line=""
while IFS= read -r line || [ -n "$line" ]; do
    set -- $line
    case ${1:-#} in
        '#'*) continue ;;
    esac
    if [ $# -lt 9 ]; then
        continue
    fi
    name=$1
    role=$2
    A=$3
    x=$4
    y=$5
    sg=$6
    sr=$7
    th=$8
    shift 8
    purpose="$*"
    printf 'case\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$name" "$role" "$A" "$x" "$y" "$sg" \
           "$sr" "$th" "$purpose" >> records.tsv
    for model in $models; do
        run=${name}_$model
        export AFNI_MODEL_PRF_GAUSS_FILE="gauss_$run"
        if [ "$model" = fixed ]; then
            prog=get_afni_model_PRF_6
            args="$nt $A $x $y $sg $sr $th"
            get_afni_model_PRF_6 "$nt" "$A" "$x" "$y" "$sg" "$sr" "$th" \
                > "tc_$run.txt" 2> "err_$run.txt" < /dev/null
            st=$?
            errs_fixed="$errs_fixed err_$run.txt"
        else
            # its own stimulus, for this command alone (an assignment before a program's name)
            prog=get_afni_model_PRF_6_BAD
            args="$A $x $y $sg $sr $th"
            AFNI_MODEL_PRF_STIM_DSET=stim_bad+orig get_afni_model_PRF_6_BAD "$A" "$x" "$y" \
                "$sg" "$sr" "$th" > "tc_$run.txt" 2> "err_$run.txt" < /dev/null
            st=$?
            errs_bad="$errs_bad err_$run.txt"
        fi
        nruns=$((nruns + 1))
        ok=0
        first=null
        count=null
        # the Gauss file: an AFNI dataset (no extension given), or a NIfTI if AFNI chose one
        gds=""
        if [ -e "gauss_$run+orig.HEAD" ]; then
            gds="gauss_$run+orig"
        elif [ -e "gauss_$run.nii" ]; then
            gds="gauss_$run.nii"
        fi
        why=""
        if [ "$st" != 0 ]; then
            why=""
        elif [ -z "$gds" ]; then
            why="no Gauss file (gauss_$run+orig.HEAD or gauss_$run.nii)"
        elif [ ! -s "tc_$run.txt" ] && ! grep -q '^[[:space:]]*result:' "err_$run.txt"; then
            # (AFNI 26 prints the time course on stderr, as a line 'result: ...')
            why="no time course: no output, and no line 'result: ...' in the error output"
        else
            nv=$(words "$(3dinfo -nv "$gds" 2> /dev/null < /dev/null)")
            case $nv in
                '' | *[!0-9]* | 0*)
                    why="3dinfo -nv $gds printed '$nv'"
                    ;;
                *)
                    ok=1
                    first=$vol
                    count=$nv
                    vol=$((vol + nv))
                    tcat="$tcat $gds"
                    ;;
            esac
        fi
        if [ -n "$why" ]; then
            printf '** %s: %s\n' "$script_name" "$why" >> "err_$run.txt"
        fi
        printf 'run\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$model" "$prog" "$ok" "$st" \
               "$first" "$count" "tc_$run.txt" "err_$run.txt" "$args" >> records.tsv
        if [ "$ok" = 1 ]; then
            printf '   %s: ok\n' "$run"
        else
            nfail=$((nfail + 1))
            printf '** %s: FAILED, exit status %s; the end of its error output:\n' "$run" "$st"
            tail -n 8 "err_$run.txt"
        fi
    done
done < "$cases_file"
if [ "$nruns" = 0 ]; then
    printf '** no case found in %s: nothing was written\n' "$cases_file"
    exit 1
fi

# the models' version lines ("++ model_conv_PRF_6, version 1.2, 20 Jun, 2018")
cat $errs_fixed < /dev/null | grep '^++ model' | head -n 1 > model_version_fixed.txt
printf 'f\tmodel_version\tmodel_version_fixed.txt\n' >> records.tsv
if [ "$have_bad" = 1 ]; then
    cat $errs_bad < /dev/null | grep '^++ model' | head -n 1 > model_version_bad.txt
    printf 'f\tmodel_version_bad\tmodel_version_bad.txt\n' >> records.tsv
else
    printf 'r\tmodel_version_bad\tnull\n' >> records.tsv
fi

# ------------------------------------------------------------------- the reference file
printf '== the reference file (3dTcat): the stimulus (as floats), then the Gauss files\n'
3dTcat -prefix ref.nii stimf+orig $tcat > log_tcat.txt 2>&1 < /dev/null
st=$?
if [ "$st" != 0 ] || [ ! -f ref.nii ]; then
    printf '** 3dTcat failed; nothing was written. The end of its log:\n'
    tail -n 20 log_tcat.txt
    exit 1
fi
nv=$(words "$(3dinfo -nv ref.nii 2>> log_tcat.txt < /dev/null)")
if [ "$nv" != "$vol" ]; then
    printf "** ref.nii has '%s' volumes, expected %s; nothing was written\n" "$nv" "$vol"
    exit 1
fi
printf 'r\tn_volumes\t%s\n' "$vol" >> records.tsv
printf 's\tnifti\treference_%s.nii\n' "$suite" >> records.tsv
# its SHA-256, with the first of these that works
hash_with() {
    "$@" ref.nii > sha.txt 2> /dev/null < /dev/null || return 0
    grep -E -o '^[0-9a-f]{64}' sha.txt | head -n 1
}
sha=$(hash_with shasum -a 256)
if [ -z "$sha" ]; then
    sha=$(hash_with sha256sum)
fi
if [ -z "$sha" ]; then
    sha=$(hash_with openssl dgst -sha256 -r)
fi
if [ -z "$sha" ]; then
    printf 'r\tnifti_sha256\tnull\n' >> records.tsv
else
    printf 's\tnifti_sha256\t%s\n' "$sha" >> records.tsv
fi

# ------------------------------------------------------------------- the sidecar
LC_ALL=C awk -f "$sidecar_awk" records.tsv > sidecar.json < /dev/null
st=$?
if [ "$st" != 0 ] || [ ! -s sidecar.json ]; then
    printf '** writing the sidecar failed; nothing was written\n'
    exit 1
fi

# ------------------------------------------------------------------- into validation/
if ! cp -f ref.nii "$out_nii"; then
    printf '** could not write %s\n' "$out_nii"
    exit 1
fi
if ! cp -f sidecar.json "$out_json"; then
    printf '** could not write %s (the .nii written does not match the old sidecar)\n' "$out_json"
    exit 1
fi
printf '== done: %s AFNI runs, %s failed. Written:\n' "$nruns" "$nfail"
printf '   %s\n' "$out_nii" "$out_json"
if [ "$have_bad" != 1 ]; then
    printf '   (without get_afni_model_PRF_6_BAD: the tests of the pre-2018 model will skip)\n'
fi
if [ "$nfail" != 0 ]; then
    printf '** %s runs failed (above; their error output is in the sidecar)\n' "$nfail"
    exit_status=2
else
    exit_status=0
fi
printf '   Next, in the venv: python tools/reference_manifest.py --update=afniprf6\n'
printf '   then: python -m pytest tests/test_prf_elliptical_afni.py --require-reference -rs\n'
exit "$exit_status"
