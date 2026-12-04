# afni_prf6_sidecar.awk -- the sidecar of validation/afni_prf6_check.sh (reference_afniprf6.json)
# from its records, one per line, fields separated by tabs (any POSIX awk; the script runs it
# with LC_ALL=C, and tests/test_prf_elliptical_afni.py runs it too, on records of its own):
#   s KEY TEXT     a string field             r KEY JSON    a field written as it is
#   f KEY FILE     a string field: the file's text, its lines joined (null: unreadable)
#   case NAME ROLE A X Y SIGMA SIGRAT THETA PURPOSE      a case; the runs that follow are its
#   run MODEL PROGRAM OK STATUS FIRST COUNT STDOUT_FILE STDERR_FILE ARGUMENTS
# A run's n_values: the number of values of the time course its output and error output hold,
# found as tests/test_prf_elliptical_afni.py finds them (result_text, parse_values): the first
# line 'result: v1 v2 ...' -- AFNI 26 prints the time course so, on stderr, after the model's
# messages -- with the lines right after it that hold only numbers, in the error output, else in
# the output (0 if a word of them is not a number); without such a line, the output's lines that
# hold only numbers (the others ignored): one value each, or 'index value' (the index counting
# from 0 or from 1), or a single line of values (0 for any other mix); null if the output cannot
# be read.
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
# is the word w a number (as C's printf writes one, nan and inf included)?
function isnum(w) {
    w = tolower(w)
    if (w ~ /^[-+]?([0-9]+[.]?[0-9]*|[.][0-9]+)(e[-+]?[0-9]+)?$/) return 1
    return (w ~ /^[-+]?(nan|inf|infinity)$/)
}
# the number of words of s if it has any and all are numbers, else 0
function numwords(s,    w, m, k) {
    m = split(s, w, " ")
    for (k = 1; k <= m; k++)
        if (!isnum(w[k])) return 0
    return m
}
# the values of the first line 'result: ...' of fname and of the lines right after it that hold
# only numbers (0 if a word of them is not a number); -1: no such line; -2: fname unreadable
function result_values(fname,    line, rc, state, n, m, w, k, bad) {
    state = 0
    n = 0
    bad = 0
    while ((rc = (getline line < fname)) > 0) {
        if (state == 0) {
            if (line ~ /^[ \t]*result:/) {
                sub(/^[ \t]*result:/, "", line)
                n = split(line, w, " ")
                for (k = 1; k <= n; k++)
                    if (!isnum(w[k])) bad = 1
                state = 1
            }
        } else if (state == 1) {
            m = numwords(line)
            if (m > 0) n += m
            else state = 2
        }
    }
    if (rc < 0) return -2
    close(fname)
    if (state == 0) return -1
    if (bad) return 0
    return n
}
# the values of the lines of fname that hold only numbers: one per line, 'index value' lines
# (the index counting from 0 or 1) or a single line; 0 for any other mix; -2: unreadable
function plain_values(fname,    line, rc, rows, m, first, ones, twos, from0, from1, w) {
    rows = 0
    first = 0
    ones = 1
    twos = 1
    from0 = 1
    from1 = 1
    while ((rc = (getline line < fname)) > 0) {
        m = numwords(line)
        if (m == 0) continue
        rows++
        if (rows == 1) first = m
        if (m != 1) ones = 0
        if (m != 2) twos = 0
        else {
            split(line, w, " ")
            if (w[1] + 0 != rows - 1) from0 = 0
            if (w[1] + 0 != rows) from1 = 0
        }
    }
    if (rc < 0) return -2
    close(fname)
    if (rows == 0) return 0
    if (ones || (twos && (from0 || from1))) return rows
    if (rows == 1) return first
    return 0
}
# a run's n_values (the header) from its output and error output
function nvalues(out, err,    n) {
    n = result_values(err)
    if (n < 0) n = result_values(out)
    if (n == -1) n = plain_values(out)
    if (n < 0) return "null"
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
    b = b ", \"arguments\": \"" esc($10) "\", \"n_values\": " nvalues($8, $9)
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
