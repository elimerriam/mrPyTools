"""Varian and RIKEN physiology files: ``readprocpar`` (mrTools' mrUtilities/File/Varian/
readprocpar.m: the parameters of a Varian scan's fid directory), ``readcar`` (gru/riken/readcar.m:
a .car file of the RIKEN physiology recorder -- the acquisition pulses at 1 kHz, respiration,
cardiac and up to 13 more channels at 100 Hz) and ``readbit`` (jgMatlab/readbit.m: the
acq/cardio/respir .peak.bit files of detected peaks). Edit > Scan > Edit Stimfile shows a car file
beside the stimfile when the scan's fid directory holds one (plot/editstimfile_car.py).

Values are MATLAB's: row vectors as (1, n) float arrays, a char array of procpar as a list of
strings, a missing file as None after MATLAB's message.
"""

from __future__ import annotations

import os

import numpy as np

from ..core.mlr import mlr
from ..core.mlrutil import getext, setext, str2num
from ..io.matfile import MatStruct

__all__ = ["readprocpar", "readcar", "readbit"]


# ==============================================================================================
# readprocpar
# ==============================================================================================
def _strtok(s: str, delims=" \t\n\r\f\v"):
    """MATLAB's ``[token, rest] = strtok(s, delims)``: leading delimiters skipped; the token up
    to the next delimiter; the rest from that delimiter on."""
    i = 0
    while i < len(s) and s[i] in delims:
        i += 1
    j = i
    while j < len(s) and s[j] not in delims:
        j += 1
    return s[i:j], s[j:]


def _is_digit(c: str) -> bool:
    return "0" <= c <= "9"


def readprocpar(procdir=None, verbose=0):
    """readprocpar(procdir): the Varian ``procpar`` of a fid directory as a struct -- a numeric
    parameter as a row of numbers, a string parameter as a list of strings -- with the fields
    readprocpar.m derives: ``accfactor``, ``tSenseAccfactor`` (always 1: MATLAB tests the field
    'tSesnseAccfactor'), ``numshots`` (from the epi petable's name, or ``nseg``), ``navecho`` and
    ``navechoes``. ``procdir`` without the 'par' extension gets '.fid' appended unless it has it.
    None (after MATLAB's message) when there is no procpar."""
    if procdir is None:
        procdir = "./"
    else:
        procdir = os.fspath(procdir)
        if getext(procdir) != "par":
            procdir = setext(procdir, "fid", False)
    if not procdir.endswith("/"):
        procdir += "/"
    path = procdir + "procpar"
    if verbose:
        mlr.disp("(readprocpar) Reading procpar...")
    try:
        with open(path, "r", encoding="latin-1", newline="") as fh:
            lines = fh.read().splitlines(keepends=True)
    except OSError:
        mlr.disp("(readprocpar) ERROR: Could not open %s" % path)
        return None
    pp = MatStruct()
    k = 0

    def next_line():
        nonlocal k
        if k < len(lines):
            k += 1
            return lines[k - 1]
        return None

    line = next_line()
    while line is not None:
        token, _ = _strtok(line)
        if token and not _is_digit(token[0]) and token[0] != '"':
            fieldname = token
            line = next_line()
            if line is None:
                break
            length, line = _strtok(line)
            n = str2num(length)
            n = int(np.ravel(n)[0]) if n is not None and np.size(n) else 0
            if len(line) > 2 and line[1] != '"':
                value = str2num(line)             # one number a float, several a (1, n) row
                pp[fieldname] = value if value is None or isinstance(value, float) else \
                    np.asarray(value, dtype=float).reshape(1, -1)
            else:
                strings = []
                for _j in range(n):
                    while line and line[0] == " ":
                        line = line[1:]
                    if not line or line[0] != '"':
                        strings.append("")        # (MATLAB's warning is a sprintf: not shown)
                    else:
                        s, _ = _strtok(line, '"\n')
                        strings.append(s.replace("'", '"'))
                    line = next_line()
                    if line is None:
                        line = ""
                pp[fieldname] = strings
        line = next_line()
    if "accfactor" not in pp:
        pp.accfactor = 1.0
    if "tSesnseAccfactor" not in pp:                     # (MATLAB's typo: always true)
        pp.tSenseAccfactor = 1.0
    if "numshots" not in pp:
        pp.numshots = 1.0
    if "petable" in pp and pp.petable:
        token = pp.petable[0]
        if token[:3] == "epi":
            _petable(pp, token)
    if "nseg" in pp:
        pp.numshots = pp.nseg
    if "navecho" not in pp:
        pp.navecho = 0.0
    pp.navechoes = np.asarray(pp.navecho, dtype=float) * np.asarray(pp.numshots, dtype=float) \
        / np.asarray(pp.accfactor, dtype=float)
    if np.size(pp.navechoes) == 1:
        pp.navechoes = float(np.ravel(pp.navechoes)[0])
    if verbose:
        mlr.disp("(readprocpar) Finished.")
    return pp


def _petable(pp, token):
    """readprocpar.m's parse of an epi petable name ('epi132alt8k'): the number of shots, an
    acceleration factor before 'r' (SENSE) or 't' (t-SENSE), navecho 1."""
    digits = "0123456789"
    n = len(token)
    j = 0                                                # MATLAB's j = 1, 0-based here
    while j < n - 1 and token[j] not in digits:
        j += 1
    while j < n - 1 and token[j] in digits:
        j += 1
    while j < n - 1 and token[j] not in digits:
        j += 1
    k = j
    while k < n - 1 and token[k] in digits:
        k += 1
    shots = str2num(token[j:k])
    pp.numshots = float(np.ravel(shots)[0]) if shots is not None and np.size(shots) else None
    while j < n - 1 and token[j] in digits:
        j += 1
    while j < n - 1 and token[j] not in digits:
        j += 1
    k = j
    while k < n - 1 and token[k] in digits:
        k += 1
    if j < n - 1:
        tail = token[j + 1:k + 1]
        val = str2num(token[j:k])
        val = float(np.ravel(val)[0]) if val is not None and np.size(val) else None
        if tail == "r":
            pp.accfactor = val
        elif tail == "t":
            pp.tSenseAccfactor = val
    if "navecho" not in pp:
        pp.navecho = 1.0


# ==============================================================================================
# readcar
# ==============================================================================================
def readcar(filename, verbose=0):
    """readcar(filename): a RIKEN physiology .car file. Version 2 (the first byte's top bit set;
    its bits 2-6 give the number of channels - 1): big-endian 16-bit samples, one row per
    channel -- ``acq`` the 10 one-millisecond acquisition bits of channel 1 in time order
    (1 kHz), ``cardio`` and ``resp`` channels 2 and 3, ``channels`` the others (rows 4...; 100 Hz).
    Version 1: 32-bit samples with 4 acq bits and 12-bit respiration and cardiac values scaled
    to +-5 (MATLAB's sign conversion subtracts 0xFFF; kept), no ``channels``. ``filename`` is
    tried as it is, then with '.car'. Returns the struct (``filename`` as given), None after
    MATLAB's message if the file cannot be opened; a version-2 file whose length is not a
    multiple of the channels comes back without its data, as MATLAB's."""
    d = MatStruct()
    d.filename = os.fspath(filename)
    path = d.filename if os.path.isfile(d.filename) else setext(d.filename, "car")
    try:
        with open(path, "rb") as fh:
            raw = fh.read()
    except OSError:
        mlr.disp("ERROR: Could not open %s" % path)
        return None
    first = raw[0] if raw else 0
    if first & 0x80:
        if verbose:
            mlr.disp("(readcar) Reading Car version 2 file")
        d.carVersion = 2.0
        d.numChannels = float(((first & 0x7C) >> 2) + 1)
        _read_version2(raw, d)
    else:
        d.carVersion = 1.0
        d.numChannels = 16.0
        if verbose:
            mlr.disp("(readcar) Reading Car version 1 file")
        _read_version1(raw, d)
    return d


def _read_version2(raw: bytes, d):
    d.acq = None
    d.resp = None
    d.cardio = None
    d.channels = None
    nch = int(d.numChannels)
    u = np.frombuffer(raw[: len(raw) // 2 * 2], dtype=">u2")
    n = u.size
    if n % nch != 0:
        mlr.disp("(readcar) **** Car file length is incorrect. %i samples does not divide evenly "
                 "by number of channels: %i ****" % (n, nch))
        return
    ns = n // nch
    u = u.reshape(ns, nch).T                       # reshape(raw, numChannels, numSamples)
    low = (u[0] & 0x3FF).astype(np.uint16)         # the 10 acquisition bits, bit 0 earliest
    bits = ((low[:, None] >> np.arange(10)) & 1).astype(float)
    d.acq = bits.reshape(1, -1)
    s = np.frombuffer(raw[: len(raw) // 2 * 2], dtype=">i2").reshape(ns, nch).T
    d.cardio = s[1].astype(float).reshape(1, -1)
    d.resp = s[2].astype(float).reshape(1, -1)
    d.channels = s[3:].astype(float)


def _read_version1(raw: bytes, d):
    u = np.frombuffer(raw[: len(raw) // 4 * 4], dtype=">u4").astype(np.uint64)
    acq = ((u >> 28) & 0xF).astype(float)
    cardio = ((u >> 16) & 0xFFF).astype(float)
    resp = (u & 0xFFF).astype(float)
    resp = (resp > 0x7FF) * -float(0xFFF) + resp
    cardio = (cardio > 0x7FF) * -float(0xFFF) + cardio
    d.acq = acq.reshape(1, -1)
    d.cardio = (5 * cardio / float(0x7FF)).reshape(1, -1)
    d.resp = (5 * resp / float(0x7FF)).reshape(1, -1)


# ==============================================================================================
# readbit
# ==============================================================================================
def _bits(path):
    """fread(f,'ubit1'): every bit of the file, the least significant of each byte first, as a
    column of 0s and 1s."""
    with open(path, "rb") as fh:
        b = np.frombuffer(fh.read(), dtype=np.uint8)
    return ((b[:, None] >> np.arange(8)) & 1).astype(float).reshape(-1, 1)


def readbit(bitdir=".", verbose=1):
    """readbit(bitdir, verbose): the peak files acq.peak.bit, cardio.peak.bit and
    respir.peak.bit of a fid directory (``bitdir``, or ``bitdir`` with '.fid') as columns of
    bits (``acq``, ``cardio``, ``respir``; a missing file gives None, said when ``verbose``).
    None when the directory does not exist (after MATLAB's message); unequal lengths are said
    and the struct returned as it is."""
    bitdir = os.fspath(bitdir)
    if not os.path.isdir(bitdir):
        bitdir = setext(bitdir, "fid")
        if not os.path.isdir(bitdir):
            mlr.disp("(readbit) Could not find directory %s" % bitdir)
            return None
    out = MatStruct()
    for field, name in (("acq", "acq.peak.bit"), ("cardio", "cardio.peak.bit"),
                        ("respir", "respir.peak.bit")):
        path = os.path.join(bitdir, name)
        try:
            out[field] = _bits(path)
        except OSError:
            if verbose:
                mlr.disp("(readbit) Could not open %s" % path)
            out[field] = None
    lens = [0 if out[f] is None else out[f].shape[0] for f in ("acq", "cardio", "respir")]
    if lens[0] != lens[1] or lens[0] != lens[2]:
        mlr.disp("(readbit) data lengths not equal (acq = %i, cardio = %i, respir = %i)"
                 % tuple(lens))
    return out
