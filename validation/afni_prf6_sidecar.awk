# afni_prf6_sidecar.awk -- the sidecar of validation/afni_prf6_check.sh (reference_afniprf6.json)
# from its records, one per line, fields separated by tabs (any POSIX awk; the script runs it
# with LC_ALL=C, and tests/test_prf_elliptical_afni.py runs it too, on records of its own):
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
