#!/bin/tcsh -f
#
# afni_prf6_check.tcsh -- an external reference for mrPyTools' elliptical pRF model
# ('gaussian-elliptical', models.elliptical_rf), made by AFNI itself: the 2-D Gaussian images and
# the model time courses of AFNI's Conv_PRF_6 -- version 1.2 of 20 Jun 2018, the ellipse as
# corrected after Silson, Reynolds, Kravitz & Baker (2018, J Neurosci 38:2294; correction
# 38:9303) -- and of the pre-2018 model AFNI keeps as Conv_PRF_6_BAD, for a designed table of
# parameters.
#
# Usage, from the repository's folder, with AFNI on the PATH (it needs no data; it should take
# about a minute -- not timed yet: the script has not been run on a computer with AFNI):
#
#     tcsh validation/afni_prf6_check.tcsh
#
# It writes two files and nothing else (both git-ignored; tests/_reference.py registers them as
# the reference suite 'afniprf6', tests/test_prf_elliptical_afni.py compares with them; AFNI's
# own log of the commands it runs, ~/.afni.log, is switched off: AFNI_DONT_LOGFILE):
#
#   validation/reference_afniprf6.nii   float32, 101 x 101 x 1 x N: the stimulus frames, then
#                                       for each case and model the sub-bricks of the Gauss file
#                                       AFNI writes (the Gaussian, the first stimulus mask)
#   validation/reference_afniprf6.json  the sidecar: the AFNI version, the date, the platform,
#                                       this script's version, the stimulus, the parameter
#                                       table in AFNI's units, each run's exit status, output
#                                       (the time course) and the number of values in it, error
#                                       output and volumes, whether get_afni_model_PRF_6_BAD
#                                       was there
#
# Everything else happens in a new temporary folder (mktemp -d), removed at the end. A failed
# AFNI call is recorded in the sidecar with its error output and the next case goes on. Exit
# status: 0 all runs succeeded, 2 the files were written but some runs failed, 1 nothing was
# written. Then, in the venv:
#
#     python tools/reference_manifest.py --update=afniprf6
#     python -m pytest tests/test_prf_elliptical_afni.py --require-reference -rs
#
# How the model is driven (AFNI's help of model_conv_PRF_6.c and get_afni_model_PRF_6):
#   AFNI_MODEL_PRF_STIM_DSET      a 2-D+time stimulus made here with 3dcalc: 101 x 101 pixels
#                                 (odd, so that the centre is a pixel), 83 frames
#   AFNI_CONVMODEL_REF            a delta, the single value 1: the model's time course is then
#                                 A times the RF summed over each stimulus mask (AFNI demeans it)
#   AFNI_MODEL_PRF_ON_GRID        NO: the exact parameters, not a precomputed grid
#   AFNI_MODEL_PRF_PRECOMPUTE_EX  NO: exp computed, not looked up in a table
#   AFNI_MODEL_PRF_GAUSS_FILE     the dataset the model writes its 2-D Gaussian into
# get_afni_model_PRF_6 NT A x y sigma sigrat theta prints the time course; the pre-2018
# get_afni_model_PRF_6_BAD takes A x y sigma sigrat theta -- no NT, which AFNI added to
# get_afni_model_PRF_6 alone (21 Jul 2020): how many values it prints is its own (the v1.2
# model, model_conv_PRF_6.c, fills the first min(that many, the stimulus' frames), leaves the
# rest 0 and demeans the whole; the pre-2018 model presumably likewise), recorded per run as
# n_values. get_afni_model_PRF_6_BAD is optional (a cmake build of AFNI may not make it):
# without it its runs are left out, the sidecar says so (bad_available false) and the tests of
# the pre-2018 model skip. AFNI's units: x, y in [-1, 1] across the stimulus image, sigma
# relative to its radius (1 = the radius), sigrat >= 1, theta in [-pi/2, pi/2).
#
# tcsh, written for any user setup: no aliases, no clobber protection, no file-name globbing
# where the table is read.

set script_version = 2
set suite = afniprf6
set n = 101
set nt_expected = 83

# the user's ~/.tcshrc may have run (tcsh without -f): no aliases (rm -i, cp -i, ...), and > may
# overwrite; a pattern that matches no file is kept as it is. (Variables are followed by a
# colon only inside braces, ${name}: -- "$name:" is a csh modifier error.)
set nal = `alias | wc -l`
if ( $nal > 0 ) unalias "*"
if ( $?noclobber ) unset noclobber
set nonomatch

set here = "$cwd"

# ------------------------------------------------------------------------------ where we are
set me = "$0"
set valdir = "$me:h"
if ( "$valdir" == "$me" ) set valdir = "."
if ( ! -d "$valdir" ) then
    echo "** cannot find the folder of $me"
    exit 1
endif
cd "$valdir"
set valdir = "$cwd"
cd "$here"
set repo = "$valdir:h"
if ( ! -f "$valdir/referenceMeta.m" || ! -f "$repo/tests/_reference.py" ) then
    echo "** $valdir is not the validation folder of mrPyTools."
    echo "   Run this script from the repository's folder: tcsh validation/afni_prf6_check.tcsh"
    exit 1
endif
set out_nii = "$valdir/reference_${suite}.nii"
set out_json = "$valdir/reference_${suite}.json"

echo "== afni_prf6_check.tcsh, version ${script_version}: AFNI's Conv_PRF_6 and Conv_PRF_6_BAD"
echo "   it will write $out_nii"
echo "             and $out_json"

# ------------------------------------------------------------------- the AFNI programs needed
set needed = ( 3dcalc 3dTcat 3dinfo get_afni_model_PRF_6 )
set missing = ( )
foreach prog ( $needed )
    set found = 0
    foreach d ( $path:q )
        if ( -x "$d/$prog" && ! -d "$d/$prog" ) then
            set found = 1
            break
        endif
    end
    if ( ! $found ) set missing = ( $missing $prog )
end
if ( $#missing ) then
    echo "** AFNI programs not found on the PATH: $missing"
    echo "   (install AFNI and put it on the PATH; nothing was written)"
    exit 1
endif
# the pre-2018 model's program is optional (a cmake build of AFNI may not make it): without it
# its runs are left out, the sidecar says so and the tests of the pre-2018 model skip
set have_bad = 0
foreach d ( $path:q )
    if ( -x "$d/get_afni_model_PRF_6_BAD" && ! -d "$d/get_afni_model_PRF_6_BAD" ) then
        set have_bad = 1
        break
    endif
end
if ( ! $have_bad ) then
    echo "   get_afni_model_PRF_6_BAD is not on the PATH (a cmake build of AFNI may not make it):"
    echo "   the pre-2018 model is left out, and its tests will skip"
endif

# ------------------------------------------------------------------- a new temporary folder
set tmp = "`mktemp -d /tmp/afniprf6XXXXXX`"
if ( "$tmp" == "" || ! -d "$tmp" ) then
    echo "** mktemp -d failed: nothing was written"
    exit 1
endif
set exit_status = 1
onintr interrupted
cd "$tmp"
echo "   working in $tmp (removed at the end)"

# AFNI's behaviour, whatever the user's environment says (AFNI's README.environment): no command
# log in the home folder (AFNI_DONT_LOGFILE YES: most AFNI programs append their command line to
# ~/.afni.log), no compression of the datasets (NONE is none of AFNI_COMPRESSOR's compressors
# COMPRESS, GZIP, BZIP2, PIGZ: nothing is compressed, also where ~/.afnirc names one), no version
# check over the network (AFNI_VERSION_CHECK, the interactive afni's), no debug or help output of
# the models (model_conv_PRF_6.c reads AFNI_MODEL_DEBUG, AFNI_MODEL_DITER, AFNI_MODEL_HELP_ALL and
# AFNI_MODEL_HELP_CONV_PRF_6; the pre-2018 model presumably its own HELP_CONV_PRF_6_BAD)
setenv AFNI_DONT_LOGFILE YES
setenv AFNI_COMPRESSOR NONE
setenv AFNI_AUTOGZIP NO
setenv AFNI_VERSION_CHECK NO
setenv AFNI_MODEL_DEBUG 0
setenv AFNI_MODEL_DITER -1
setenv AFNI_MODEL_HELP_ALL NO
setenv AFNI_MODEL_HELP_CONV_PRF_6 NO
setenv AFNI_MODEL_HELP_CONV_PRF_6_BAD NO

# ------------------------------------------------------------------- provenance
echo "== recording the AFNI version and the platform"
( afni -ver ) >& afni_ver.txt
if ( $status ) then
    ( 3dcalc -ver ) >& afni_ver.txt
endif
( uname -a ) >& uname.txt
set platform = "`uname -s` `uname -m`"
set when = "`date '+%Y-%m-%d %H:%M:%S'`"
set utc_offset = "`date '+%z'`"
head -n 1 afni_ver.txt

# the records the sidecar is made from (make_json.awk, below): one per line, tab-separated
printf 'r\tformat\t1\n' > records.tsv
printf 's\tsuite\t%s\n' "$suite" >> records.tsv
printf 's\tscript\tafni_prf6_check.tcsh\n' >> records.tsv
printf 'r\tscript_version\t%s\n' "$script_version" >> records.tsv
printf 'r\targuments\t[]\n' >> records.tsv
printf 's\tdate\t%s\n' "$when" >> records.tsv
printf 's\tutc_offset\t%s\n' "$utc_offset" >> records.tsv
printf 's\tplatform\t%s\n' "$platform" >> records.tsv
printf 'f\tuname\tuname.txt\n' >> records.tsv
printf 'f\tafni_version\tafni_ver.txt\n' >> records.tsv

# the mrPyTools commit of this script (read only: rev-parse, and status without index locks)
set commit = ""
set modified = null
( git -C "$repo" rev-parse HEAD > git_head.txt ) >& /dev/null
if ( ! $status ) then
    set commit = "`grep -E -o '[0-9a-f]{40}' git_head.txt | tail -n 1`"
    ( git --no-optional-locks -C "$repo" status --porcelain --untracked-files=no > git_status.txt ) >& /dev/null
    if ( ! $status ) then
        if ( -z git_status.txt ) then
            set modified = false
        else
            set modified = true
        endif
    endif
endif
if ( "$commit" == "" ) then
    printf 'r\tmrpytools_commit\tnull\n' >> records.tsv
else
    printf 's\tmrpytools_commit\t%s\n' "$commit" >> records.tsv
endif
printf 'r\tmrpytools_modified\t%s\n' "$modified" >> records.tsv
if ( $have_bad ) then
    printf 'r\tbad_available\ttrue\n' >> records.tsv
    printf 'r\tbad_missing\tnull\n' >> records.tsv
else
    printf 'r\tbad_available\tfalse\n' >> records.tsv
    printf 's\tbad_missing\t%s\n' "get_afni_model_PRF_6_BAD was not on the PATH (a cmake build of AFNI may not make it)" >> records.tsv
endif

# ------------------------------------------------------------------- the stimulus
# frame 0 an asymmetric block (the Gauss file's second sub-brick copies the first mask, which
# pins down the storage order), 1 blank, 2 the full field, 3-82 bars in 8 directions (d*45
# degrees in index space) at 10 positions each, 11 pixels wide. Bytes, 0 or 1, as AFNI's own
# example's 'bmask' (no scaling); the reference holds a float copy (stimf).
echo "== the stimulus: $n x $n pixels, $nt_expected frames (3dcalc, 3dTcat)"
set stim_ok = 1
3dcalc -a "jRandomDataset:${n},${n},1,1" -datum byte -nscale -prefix stim_marker \
       -expr "within(i,70,100)*within(j,0,15)" >& log_stim.txt
if ( $status ) set stim_ok = 0
3dcalc -a "jRandomDataset:${n},${n},1,1" -datum byte -nscale -prefix stim_blank -expr "0" \
       >>& log_stim.txt
if ( $status ) set stim_ok = 0
3dcalc -a "jRandomDataset:${n},${n},1,1" -datum byte -nscale -prefix stim_full -expr "1" \
       >>& log_stim.txt
if ( $status ) set stim_ok = 0
set bars = ( )
foreach d ( 0 1 2 3 4 5 6 7 )
    3dcalc -a "jRandomDataset:${n},${n},1,10" -datum byte -nscale -prefix stim_bar$d \
           -expr "within((i-50)*cos(${d}*PI/4)+(j-50)*sin(${d}*PI/4)-(10*l-45),-5.5,5.5)" \
           >>& log_stim.txt
    if ( $status ) set stim_ok = 0
    set bars = ( $bars stim_bar${d}+orig )
end
if ( $stim_ok ) then
    3dTcat -prefix stim stim_marker+orig stim_blank+orig stim_full+orig $bars >>& log_stim.txt
    if ( $status ) set stim_ok = 0
endif
if ( $stim_ok ) then
    3dcalc -a stim+orig -datum float -prefix stimf -expr "a" >>& log_stim.txt
    if ( $status ) set stim_ok = 0
endif
set nt = ""
if ( $stim_ok ) then
    set nt = ( `3dinfo -nt stim+orig` )
    set ntf = ( `3dinfo -nv stimf+orig` )
    if ( "$nt" != "$nt_expected" || "$ntf" != "$nt_expected" ) set stim_ok = 0
endif
if ( ! $stim_ok ) then
    echo "** making the stimulus failed (frames: '$nt'); nothing was written. The end of its log:"
    tail -n 20 log_stim.txt
    goto finish
endif

# the delta 'HRF', and the model's settings
echo 1 > delta.1D
setenv AFNI_CONVMODEL_REF delta.1D
setenv AFNI_MODEL_PRF_STIM_DSET stim+orig
setenv AFNI_MODEL_PRF_ON_GRID NO
setenv AFNI_MODEL_PRF_PRECOMPUTE_EX NO

printf 'r\tnx\t%s\n' "$n" >> records.tsv
printf 'r\tny\t%s\n' "$n" >> records.tsv
printf 'r\tnt\t%s\n' "$nt" >> records.tsv
printf 'r\tstim_volumes\t[0, %s]\n' "$nt" >> records.tsv
printf 'r\tstimulus\t%s\n' '{"made_with": "3dcalc -a jRandomDataset:101,101,1,K -datum byte -nscale, then 3dTcat; the reference holds a float copy", "values": "0 or 1", "frames": [{"first": 0, "count": 1, "kind": "marker", "expr": "within(i,70,100)*within(j,0,15)"}, {"first": 1, "count": 1, "kind": "blank", "expr": "0"}, {"first": 2, "count": 1, "kind": "full field", "expr": "1"}, {"first": 3, "count": 80, "kind": "bars", "expr": "within((i-50)*cos(d*PI/4)+(j-50)*sin(d*PI/4)-(10*l-45),-5.5,5.5)", "order": "d = 0..7 (outer), l = 0..9"}]}' >> records.tsv
printf 'r\tenv\t%s\n' '{"AFNI_CONVMODEL_REF": "delta.1D: the single value 1", "AFNI_MODEL_PRF_STIM_DSET": "stim+orig", "AFNI_MODEL_PRF_ON_GRID": "NO", "AFNI_MODEL_PRF_PRECOMPUTE_EX": "NO", "AFNI_MODEL_DEBUG": "0", "AFNI_MODEL_PRF_GAUSS_FILE": "gauss_CASE_MODEL (AFNI format, one per run)", "AFNI_DONT_LOGFILE": "YES"}' >> records.tsv
printf 'r\tprograms\t%s\n' '{"fixed": "get_afni_model_PRF_6 NT A x y sigma sigrat theta", "bad": "get_afni_model_PRF_6_BAD A x y sigma sigrat theta (no NT: how many values it prints is its own, n_values)"}' >> records.tsv

# ------------------------------------------------------------------- the parameter table
# one case per line: name, role, A, x, y, sigma, sigrat, theta (AFNI's units), the purpose. The
# role 'mapping' marks the off-centre circular cases the test infers the pixel -> (x, y) mapping
# from (along x only, along y only, off both axes); 'circle' and 'ellipse' cases are verified
# with it. tests/test_prf_elliptical_afni.py reads this table too.
cat > cases.txt << 'EOT_CASES'
c_xpos     mapping  100  0.437   0       0.1    1     0                    circular, off-centre along +x only: the axis and sign of x
c_xneg     mapping  100  -0.35   0       0.12   1     0                    circular, off-centre along -x only
c_ypos     mapping  100  0       0.383   0.1    1     0                    circular, off-centre along +y only: the axis and sign of y
c_yneg     mapping  100  0       -0.61   0.08   1     0                    circular, off-centre along -y only
c_diag     mapping  100  -0.53   0.29    0.15   1     0                    circular, off both axes: a cross-check of the mapping
c_big      circle   100  0.05    -0.1    0.6    1     0                    circular, large sigma: the RF runs off the stimulus image
e_t0       ellipse  100  0.2     -0.3    0.08   2.5   0                    sigrat 2.5 at theta 0: the major axis along x
e_tp4      ellipse  100  -0.25   0.15    0.07   3     0.7853981633974483   theta = +pi/4
e_tm4      ellipse  100  0.3     0.35    0.07   3     -0.7853981633974483  theta = -pi/4
e_t15      ellipse  100  -0.1    0.2     0.1    2     1.5                  theta = 1.5, near pi/2
e_small    ellipse  100  0.5     0.5     0.025  1.6   0.3                  small sigma, about a pixel
e_large    ellipse  100  0.1     -0.2    0.45   1.8   -0.4                 large sigma: the RF runs off the stimulus image
e_oblique  ellipse  100  0.5     0.3     0.06   2     1.2                  off-centre, major axis neither radial at 0.54 nor tangential at 2.11
afni_help  ellipse  2    0.2     0.5     0.05   5     0.3927               the example in the help of get_afni_model_PRF_6
EOT_CASES

# ------------------------------------------------------------------- the runs
set models = ( fixed )
if ( $have_bad ) then
    set models = ( fixed bad )
    echo "== the cases: get_afni_model_PRF_6 and get_afni_model_PRF_6_BAD"
else
    echo "== the cases: get_afni_model_PRF_6 (get_afni_model_PRF_6_BAD not on the PATH)"
endif
set noglob
set lines = ( "`cat cases.txt`" )
unset noglob
set tcat = ( )
@ vol = $nt
set nruns = 0
set nfail = 0
foreach line ( $lines:q )
    set noglob
    set f = ( $line )
    unset noglob
    if ( $#f < 9 ) continue
    set name = "$f[1]"
    set role = "$f[2]"
    set A = "$f[3]"
    set x = "$f[4]"
    set y = "$f[5]"
    set sg = "$f[6]"
    set sr = "$f[7]"
    set th = "$f[8]"
    set purpose = "$f[9-]"
    printf 'case\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$name" "$role" "$A" "$x" "$y" "$sg" \
           "$sr" "$th" "$purpose" >> records.tsv
    foreach model ( $models )
        if ( "$model" == "fixed" ) then
            set prog = get_afni_model_PRF_6
            set args = ( $nt $A $x $y $sg $sr $th )
        else
            set prog = get_afni_model_PRF_6_BAD
            set args = ( $A $x $y $sg $sr $th )
        endif
        set run = ${name}_$model
        setenv AFNI_MODEL_PRF_GAUSS_FILE gauss_$run
        ( $prog $args > tc_$run.txt ) >& err_$run.txt
        set st = $status
        @ nruns++
        set ok = 0
        set first = null
        set count = null
        # the Gauss file: an AFNI dataset (no extension given), or a NIfTI if AFNI chose one
        set gds = ""
        if ( -e gauss_${run}+orig.HEAD ) then
            set gds = gauss_${run}+orig
        else if ( -e gauss_${run}.nii ) then
            set gds = gauss_${run}.nii
        endif
        if ( "$st" == "0" && "$gds" != "" && ! -z tc_$run.txt ) then
            set nv = ( `3dinfo -nv $gds` )
            if ( $#nv == 1 ) then
                echo "$nv" | grep -E -q '^[1-9][0-9]*$'
                if ( ! $status ) then
                    set ok = 1
                    set first = $vol
                    set count = $nv
                    @ vol = $vol + $nv
                    set tcat = ( $tcat $gds )
                endif
            endif
        endif
        printf 'run\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$model" "$prog" "$ok" "$st" "$first" \
               "$count" tc_$run.txt err_$run.txt "$args" >> records.tsv
        if ( $ok ) then
            echo "   ${run}: ok"
        else
            @ nfail++
            echo "** ${run}: FAILED, exit status ${st}; the end of its error output:"
            tail -n 8 err_$run.txt
        endif
    end
end

# the models' version lines ("++ model_conv_PRF_6, version 1.2, 20 Jun, 2018")
grep -h '^++ model' err_*_fixed.txt | head -n 1 > model_version_fixed.txt
printf 'f\tmodel_version\tmodel_version_fixed.txt\n' >> records.tsv
if ( $have_bad ) then
    grep -h '^++ model' err_*_bad.txt | head -n 1 > model_version_bad.txt
    printf 'f\tmodel_version_bad\tmodel_version_bad.txt\n' >> records.tsv
else
    printf 'r\tmodel_version_bad\tnull\n' >> records.tsv
endif

# ------------------------------------------------------------------- the reference file
echo "== the reference file (3dTcat): the stimulus (as floats), then the Gauss files"
( 3dTcat -prefix ref.nii stimf+orig $tcat ) >& log_tcat.txt
if ( $status || ! -f ref.nii ) then
    echo "** 3dTcat failed; nothing was written. The end of its log:"
    tail -n 20 log_tcat.txt
    goto finish
endif
set nv = ( `3dinfo -nv ref.nii` )
if ( "$nv" != "$vol" ) then
    echo "** ref.nii has '$nv' volumes, expected $vol; nothing was written"
    goto finish
endif
printf 'r\tn_volumes\t%s\n' "$vol" >> records.tsv
printf 's\tnifti\treference_%s.nii\n' "$suite" >> records.tsv
set sha = ""
foreach hasher ( "shasum -a 256" sha256sum "openssl dgst -sha256 -r" )
    if ( "$sha" == "" ) then
        ( $hasher ref.nii > sha.txt ) >& /dev/null
        if ( ! $status ) set sha = "`grep -E -o '^[0-9a-f]{64}' sha.txt | head -n 1`"
    endif
end
if ( "$sha" == "" ) then
    printf 'r\tnifti_sha256\tnull\n' >> records.tsv
else
    printf 's\tnifti_sha256\t%s\n' "$sha" >> records.tsv
endif

# ------------------------------------------------------------------- the sidecar
# records -> JSON with awk (any POSIX awk; no exclamation mark and no backslash at a line's end
# in it, for tcsh). tests/test_prf_elliptical_afni.py runs this program too, on records of its own.
cat > make_json.awk << 'EOT_AWK'
# make_json.awk: the sidecar of afni_prf6_check.tcsh from its records, one per line, fields
# separated by tabs:
#   s KEY TEXT     a string field             r KEY JSON    a field written as it is
#   f KEY FILE     a string field: the file's text, its lines joined (null: unreadable)
#   case NAME ROLE A X Y SIGMA SIGRAT THETA PURPOSE      a case; the runs that follow are its
#   run MODEL PROGRAM OK STATUS FIRST COUNT STDOUT_FILE STDERR_FILE ARGUMENTS
# (a run's n_values: the lines of its output that hold one number each -- its time course)
function esc(s,    out, k, n, ch) {
    out = ""
    n = length(s)
    for (k = 1; k <= n; k++) {
        ch = substr(s, k, 1)
        if (ch == "\\") out = out "\\\\"
        else if (ch == "\"") out = out "\\\""
        else if (ch == "\t") out = out "\\t"
        else if (ch < " " || ch > "~") out = out "?"
        else out = out ch
    }
    return out
}
function filetext(fname,    line, text, k, rc) {
    text = ""
    k = 0
    while ((rc = (getline line < fname)) > 0) {
        if (k > 0) text = text "\\n"
        text = text esc(line)
        k++
    }
    if (rc < 0) return "null"
    close(fname)
    return "\"" text "\""
}
function num(v) {
    if (v ~ /^-?[0-9]+$/) return v
    return "null"
}
function nvalues(fname,    line, w, n, rc) {
    n = 0
    while ((rc = (getline line < fname)) > 0) {
        w = tolower(line)
        if (w ~ /^[ \t]*[-+]?([0-9]+[.]?[0-9]*|[.][0-9]+)(e[-+]?[0-9]+)?[ \t]*$/) n++
        else if (w ~ /^[ \t]*[-+]?(nan|inf|infinity)[ \t]*$/) n++
    }
    if (rc < 0) return "null"
    close(fname)
    return n
}
BEGIN { FS = "\t"; ntop = 0; ncase = 0; nfail = 0 }
$1 == "s" { top[++ntop] = "\"" $2 "\": \"" esc($3) "\""; next }
$1 == "r" { top[++ntop] = "\"" $2 "\": " $3; next }
$1 == "f" { top[++ntop] = "\"" $2 "\": " filetext($3); next }
$1 == "case" {
    ncase++
    cname[ncase] = $2
    b = "\"name\": \"" esc($2) "\", \"role\": \"" esc($3) "\", \"A\": " $4
    b = b ", \"x\": " $5 ", \"y\": " $6 ", \"sigma\": " $7 ", \"sigrat\": " $8
    b = b ", \"theta\": " $9 ", \"purpose\": \"" esc($10) "\""
    cbody[ncase] = b
    next
}
$1 == "run" {
    ok = "false"
    if ($4 == "1") ok = "true"
    else failed[++nfail] = cname[ncase] "/" $2
    b = ",\n      \"" $2 "\": {\"program\": \"" esc($3) "\", \"ok\": " ok
    b = b ", \"status\": " num($5) ", \"first_volume\": " num($6) ", \"n_volumes\": " num($7)
    b = b ", \"arguments\": \"" esc($10) "\", \"n_values\": " nvalues($8)
    b = b ",\n        \"stdout\": " filetext($8)
    b = b ",\n        \"stderr\": " filetext($9) "}"
    cbody[ncase] = cbody[ncase] b
    next
}
END {
    print "{"
    for (k = 1; k <= ntop; k++) print "  " top[k] ","
    print "  \"cases\": ["
    for (k = 1; k <= ncase; k++) {
        sep = ","
        if (k == ncase) sep = ""
        print "    {" cbody[k] "}" sep
    }
    print "  ],"
    line = "  \"failed\": ["
    for (k = 1; k <= nfail; k++) {
        if (k > 1) line = line ", "
        line = line "\"" esc(failed[k]) "\""
    }
    print line "],"
    print "  \"n_cases\": " ncase
    print "}"
}
EOT_AWK
env LC_ALL=C awk -f make_json.awk records.tsv > sidecar.json
if ( $status || -z sidecar.json ) then
    echo "** writing the sidecar failed; nothing was written"
    goto finish
endif

# ------------------------------------------------------------------- into validation/
cp -f ref.nii "$out_nii"
if ( $status ) then
    echo "** could not write $out_nii"
    goto finish
endif
cp -f sidecar.json "$out_json"
if ( $status ) then
    echo "** could not write $out_json (the .nii written does not match the old sidecar)"
    goto finish
endif
echo "== done: $nruns AFNI runs, $nfail failed. Written:"
echo "   $out_nii"
echo "   $out_json"
if ( ! $have_bad ) then
    echo "   (without get_afni_model_PRF_6_BAD: the tests of the pre-2018 model will skip)"
endif
if ( $nfail ) then
    echo "** $nfail runs failed (above; their error output is in the sidecar)"
    set exit_status = 2
else
    set exit_status = 0
endif
echo "   Next, in the venv: python tools/reference_manifest.py --update=afniprf6"
echo "   then: python -m pytest tests/test_prf_elliptical_afni.py --require-reference -rs"
goto finish

interrupted:
echo "** interrupted"
set exit_status = 1

finish:
cd "$here"
if ( "$tmp" != "" && "$tmp" != "/" && -d "$tmp" ) rm -rf "$tmp"
exit $exit_status
