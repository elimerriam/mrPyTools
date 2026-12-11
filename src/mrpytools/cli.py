"""Command line entry point: ``mrpytools <command> ...``.

Commands
--------
info <session>               summary of a session (groups, scans, analyses, bases, ROIs)
roundtrip <session> <out>    read every session file with mrpytools and write it to <out>
                             (for checking in MATLAB that Python-written files are identical)
fix-surface-offset <base>    copy a MATLAB-made FreeSurfer surface/flat base with MATLAB's
                             (1/voxel - 1)-voxel surface offset removed (sub-mm anatomies)
fix-base-origin <base>       copy a flat (or surface) base made with an anatomy header storing
                             pixdim(6:8) other than 1 -- MATLAB's File > Import flat, a voxel off
                             per axis where it stores 0 -- with its coordinates where makeFlat
                             puts them
check-session <session>      report groups with more auxParams than scans, which MATLAB's
                             Delete Scan leaves (each later scan then reads its predecessor's
                             stimfile, dicomInfo, ...), stimfile links MATLAB's analyses read
                             wrongly (a concatenation whose runs and stimfiles do not pair, a
                             scan whose several stimfiles -- an average's -- differ), and
                             flat/surface bases made with an anatomy header storing pixdim(6:8)
                             other than 1 (MATLAB's File > Import flat); changes nothing; exit
                             status 1 if found
set-stimfile [session]       link the mgl stimfiles of <session>/Etc to the scans of group 1 (Raw)
                             as MATLAB's setStimfile: its listing and question in the terminal
gui [session] [--read-only]  open the mrLoadRet window (needs the 'gui' extra)
init [session]               make <session>/mrSession.mat and Readme.txt from the NIfTI files in
                             <session>/Raw/TSeries with mrInit's two dialogs (needs the 'gui'
                             extra)
align [dest] [src] [--read-only]
                             open the mrAlign window, loading the destination (volume) and
                             source (inplane) files given (needs the 'gui' extra)
disp-overlay <session> <map> [<map> ...] [options]
                             show NIfTI maps made by other programs as overlays in the mrLoadRet
                             window, as MATLAB's mrDispOverlay (the window's options; needs the
                             'gui' extra), or with --save-name save them as an analysis without
                             the window
"""

from __future__ import annotations

import argparse
import glob
import os
import shutil
import struct
import sys

import numpy as np

from .io import matfile, nifti, session as ses
from .io.matfile import as_list


def cmd_info(args):
    s, groups, problems = ses.load_session(args.session)
    print(f"Session: {s.get('description')}  subject={s.get('subject')}  "
          f"mrLoadRetVersion={s.get('mrLoadRetVersion')}")
    for g in as_list(groups):
        scans = as_list(g.get("scanParams"))
        here = os.path.isdir(os.path.join(args.session, g.name))
        print(f"  group {g.name!r}: {len(scans)} scan(s){'' if here else '  [directory missing]'}")
        for i, sp in enumerate(scans):
            f = os.path.join(args.session, g.name, "TSeries", sp.fileName)
            ok = "" if os.path.exists(f) else "  [file missing]"
            dims = "x".join(str(int(x)) for x in matfile.as_list(sp.dataSize))
            print(f"    {i + 1}: {sp.description[:60]!r} {dims}, {sp.nFrames:g} frames{ok}")
        for a in sorted(glob.glob(os.path.join(args.session, g.name, "*", "*.mat"))):
            if os.path.basename(os.path.dirname(a)) != "TSeries":
                print(f"    analysis file: {os.path.relpath(a, args.session)}")
    for p in problems:
        print("  PROBLEM:", p)
    v, _ = ses.load_last_view(args.session)
    if v is not None:
        print("  mrLastView bases:", [b.name for b in as_list(v.baseVolumes)])
        print("  mrLastView ROIs:", [r.name for r in as_list(v.ROIs)])
    return 0


def cmd_roundtrip(args):
    src, out = os.path.abspath(args.session), os.path.abspath(args.out)
    if os.path.abspath(src) == os.path.abspath(out):
        print("refusing to write into the source session")
        return 1
    os.makedirs(out, exist_ok=True)
    written = []
    # mrSession.mat (validated like loadSession does)
    s, groups, _ = ses.load_session(src)
    written.append(ses.save_session(out, s, groups, backup=False))
    # every other .mat (analyses, ROIs, tseries/anatomy sidecars, mrLastView)
    n_opaque = 0
    for path in sorted(glob.glob(os.path.join(src, "**", "*.mat"), recursive=True)):
        rel = os.path.relpath(path, src)
        if rel == "mrSession.mat":
            continue
        d, info = matfile.loadmat(path, return_info=True)
        n_opaque += info["n_opaque"]
        dst = os.path.join(out, rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        compress = rel != "mrLastView.mat"  # MATLAB writes mrLastView with -V6
        matfile.savemat(dst, d, compress=compress)
        written.append(dst)
    # anatomy images, re-written through the NIfTI writer as float32 (what saveAnat does)
    if not args.no_images:
        for img in sorted(glob.glob(os.path.join(src, "Anatomy", "*.img")) +
                          glob.glob(os.path.join(src, "Anatomy", "*.nii"))):
            data, hdr = nifti.read_nifti(img)
            dst = os.path.join(out, "Anatomy", os.path.basename(img))
            h = hdr.copy()
            h.scl_slope, h.scl_inter = 1.0, 0.0  # data are already scaled
            nifti.write_nifti(dst, data, h, prec="float32")
            written.append(dst)
    for w in written:
        print("wrote", os.path.relpath(w, out))
    print(f"{len(written)} files written to {out}")
    if n_opaque:
        print(f"note: {n_opaque} MATLAB graphics handle value(s) were written as [] "
              "(they cannot be stored outside MATLAB; MATLAB treats stale handles as empty)")
    return 0


def _base_stem(path) -> str:
    """``Anatomy/<name>`` of a saved base given as its .mat, .hdr, .img or .nii file."""
    path = os.path.abspath(os.fspath(path))
    stem, ext = os.path.splitext(path)
    return stem if ext.lower() in (".mat", ".hdr", ".img", ".nii") else path


def _base_image(stem):
    """The NIfTI file(s) of a saved base: ``[<stem>.hdr, <stem>.img]`` or ``[<stem>.nii]``
    (saveAnat's image beside the .mat sidecar), or [] when there is none."""
    if os.path.isfile(stem + ".hdr") and os.path.isfile(stem + ".img"):
        return [stem + ".hdr", stem + ".img"]
    if os.path.isfile(stem + ".nii"):
        return [stem + ".nii"]
    return []


#: byte offset of pixdim(6:8) (C: pixdim[5..7]) in a NIfTI-1 / Analyze header
_PIXDIM_6_OFFSET = 76 + 5 * 4


def _copy_base_image(files, out_stem, origin_one=False):
    """Copy a saved base's NIfTI file(s) to ``out_stem`` -- byte for byte, or with
    ``origin_one`` pixdim(6:8) set to 1 in the copy's header (every other byte the same).
    Returns the files written."""
    written = []
    for src in files:
        dst = out_stem + os.path.splitext(src)[1]
        if origin_one and src.lower().endswith((".hdr", ".nii")):
            with open(src, "rb") as f:
                raw = bytearray(f.read())
            e = "<" if struct.unpack_from("<i", raw, 0)[0] == 348 else ">"
            struct.pack_into(e + "3f", raw, _PIXDIM_6_OFFSET, 1.0, 1.0, 1.0)
            with open(dst, "wb") as f:
                f.write(raw)
        else:
            shutil.copyfile(src, dst)
        written.append(dst)
    return written


def _refuse_existing(paths, source) -> bool:
    """Print and return True when one of ``paths`` exists or is one of the ``source`` files."""
    bad = [p for p in paths if os.path.exists(p) or os.path.abspath(p) in source]
    if bad:
        print(f"{bad[0]} exists (or is the input); choose another name with --out")
    return bool(bad)


def cmd_fix_surface_offset(args):
    """Write a copy of a MATLAB-made surface/flat base file with MATLAB's FreeSurfer surface
    offset removed (io.surface.correct_surface_offset): ``<name>_offsetFixed.mat``, and copies
    of its image (``.hdr``/``.img`` or ``.nii``) under that name when they are beside it, so
    that File > Base anatomy > Load can open it. The original is never overwritten."""
    from .io.surface import correct_surface_offset
    d = matfile.loadmat(args.base)
    if "base" not in d:
        print(f"{args.base}: no 'base' variable -- not a base anatomy file")
        return 1
    try:
        fixed, offset = correct_surface_offset(d["base"], voxel_size=args.voxel_size,
                                               force=args.force)
    except ValueError as e:
        print(e)
        return 1
    stem = os.path.splitext(os.path.basename(args.base))[0]
    out = args.out or os.path.join(os.path.dirname(os.path.abspath(args.base)),
                                   stem + "_offsetFixed.mat")
    out_stem = os.path.splitext(os.path.abspath(out))[0]
    images = _base_image(os.path.splitext(os.path.abspath(args.base))[0])
    targets = [out] + [out_stem + os.path.splitext(f)[1] for f in images]
    if _refuse_existing(targets, {os.path.abspath(args.base)} | set(images)):
        return 1
    fixed.name = os.path.basename(out_stem)                   # the base name mrLoadRet shows
    matfile.savemat(out, {"base": fixed})
    copied = _copy_base_image(images, out_stem)
    print(f"{args.base}: coordinates moved by {-offset} voxels -> {out} (base '{fixed.name}')"
          + (f"; image copied to {', '.join(os.path.basename(c) for c in copied)}" if copied
             else "; no image beside it to copy (Load needs <name>.img/.hdr or .nii beside "
                  "the .mat)"))
    return 0


def cmd_fix_base_origin(args):
    """Write a corrected copy of a saved flat (or surface) base made with an anatomy header
    storing pixdim(6:8) other than 1 -- MATLAB's File > Import flat (io.flat.correct_header_origin):
    ``<name>_originFixed.mat`` with the coordinates moved to where makeFlat puts them, and its
    image with pixdim(6:8) = 1 in the header (every other byte copied). The original is never
    overwritten."""
    from .io.flat import correct_header_origin
    stem = _base_stem(args.base)
    mat, images = stem + ".mat", _base_image(stem)
    if not os.path.isfile(mat) or not images:
        print(f"{args.base}: a saved base needs both <name>.mat and its image (<name>.hdr/.img or "
              "<name>.nii) in the Anatomy folder")
        return 1
    d = matfile.loadmat(mat)
    if "base" not in d:
        print(f"{mat}: no 'base' variable -- not a base anatomy file")
        return 1
    hdr = nifti.read_header(images[0])
    try:
        fixed, offset = correct_header_origin(d["base"], hdr)
    except ValueError as e:
        print(f"{images[0]}: {e}")
        return 1
    out_stem = os.path.splitext(os.path.abspath(args.out))[0] if args.out else \
        stem + "_originFixed"
    targets = [out_stem + ".mat"] + [out_stem + os.path.splitext(f)[1] for f in images]
    if _refuse_existing(targets, {os.path.abspath(mat)} | set(images)):
        return 1
    fixed.name = os.path.basename(out_stem)                   # the base name mrLoadRet shows
    matfile.savemat(out_stem + ".mat", {"base": fixed})
    copied = _copy_base_image(images, out_stem, origin_one=True)
    pix = np.ravel(np.asarray(hdr.pixdim, dtype=float))[5:8]
    print(f"{os.path.basename(images[0])}: made with pixdim(6:8) = "
          f"[{' '.join('%g' % x for x in pix)}]; coordinates moved up by "
          f"[{' '.join('%g' % x for x in offset)}] voxels -> {os.path.basename(out_stem)}.mat and "
          f"{', '.join(os.path.basename(c) for c in copied)} (base '{fixed.name}', pixdim(6:8) "
          "= 1)")
    return 0


def _aux_summary(aux) -> str:
    """One line for an auxParams entry: the fields that tell which run it belongs to."""
    if not isinstance(aux, matfile.MatStruct):
        return "-"

    def one(x):
        if isinstance(x, str):
            return x
        try:
            return "%g" % float(np.ravel(x)[0])
        except (TypeError, ValueError, IndexError):
            return str(x)

    def text(val):
        if isinstance(val, str):
            return val
        items = [x for x in np.ravel(np.asarray(val, dtype=object)) if not matfile.is_empty(x)]
        return ", ".join(one(x) for x in items)
    parts = []
    for f in ("stimFileName", "fidFilename", "eyeposFileName"):
        if not matfile.is_empty(aux.get(f)):
            parts.append(f"{f}: {text(aux.get(f))}")
    dicom = aux.get("dicomInfo")
    if isinstance(dicom, matfile.MatStruct):
        series = " ".join(text(dicom.get(f)) for f in ("SeriesNumber", "SeriesDescription")
                          if not matfile.is_empty(dicom.get(f)))
        parts.append(f"dicomInfo: series {series}" if series else "dicomInfo")
    spikes = aux.get("spikeinfo")
    if isinstance(spikes, matfile.MatStruct) and not matfile.is_empty(spikes.get("filename")):
        parts.append(f"spikeinfo for {text(spikes.filename)}")
    return "; ".join(parts) if parts else "(no stimfile, dicomInfo, eye position or fid file)"


def check_session(session_dir) -> list:
    """The groups of ``<session_dir>/mrSession.mat`` that have more auxParams than scans --
    what MATLAB's Delete Scan leaves (viewSet deleteScan removes scanParams(n) but not
    auxParams(n)), after which every later scan of the group reads its predecessor's stimfile,
    dicomInfo, eye position, spike info and fid file. Returns ``[(group name, number of scans,
    number of auxParams, [(scan number or None for a surplus entry, file name, summary of the
    auxParams entry read for it)])]``; nothing is changed."""
    raw = matfile.loadmat(os.path.join(session_dir, "mrSession.mat"), variable_names=["groups"])
    found = []
    for g in as_list(raw.get("groups")):
        scans = as_list(g.get("scanParams"))
        aux = as_list(g.get("auxParams"))
        if len(aux) > len(scans):
            rows = [(s + 1, str(scans[s].get("fileName")) if s < len(scans) else "",
                     _aux_summary(aux[s])) for s in range(len(scans))]
            rows += [(None, "", _aux_summary(a)) for a in aux[len(scans):]]
            found.append((str(g.get("name")), len(scans), len(aux), rows))
    return found


def _base_type(base) -> int:
    t = base.get("type") if isinstance(base, matfile.MatStruct) else None
    if t is None or matfile.is_empty(t):
        return 0
    try:
        return int(round(float(np.ravel(np.asarray(t, dtype=float))[0])))
    except (TypeError, ValueError):
        return 0


def check_base_origins(session_dir, last_view=True) -> list:
    """The flat and surface bases of ``session_dir`` made with an anatomy header storing
    pixdim(6:8) other than 1 -- MATLAB's File > Import flat (importFlatOFF without params builds
    the flat from mrFlatViewer's surfaces, which mrFlatViewer put in array coordinates with
    cbiReadNifti's header, and keeps that header as the base's): their coordinates lie
    ``(1 - pixdim(6:8))/voxel size`` voxels below where makeFlat, importSurfaceOFF and mrPyTools
    put the same surfaces (io.flat.header_origin_offset). Looks at the saved bases (an
    ``Anatomy/<name>.mat`` holding a flat or surface base, with its .hdr/.img or .nii) and, with
    ``last_view``, at the bases of mrLastView.mat (read whole). Returns ``[(where, base name,
    base type, pixdim(6:8), offset)]``; nothing is changed."""
    from .io.flat import header_origin_offset
    found = []

    def check(where, base, hdr):
        offset = header_origin_offset(hdr)
        if np.any(np.abs(offset) > 1e-6):
            pix = np.ravel(np.asarray(hdr["pixdim"], dtype=float))[5:8]
            found.append((where, str(base.get("name", "")), _base_type(base), pix, offset))

    for mat in sorted(glob.glob(os.path.join(session_dir, "Anatomy", "*.mat"))):
        images = _base_image(os.path.splitext(mat)[0])
        if not images:
            continue
        try:
            base = matfile.loadmat(mat, variable_names=["base"]).get("base")
        except Exception:  # noqa: BLE001  (not a MAT file mrpytools can read)
            continue
        if _base_type(base) not in (1, 2):
            continue
        try:
            hdr = nifti.read_header(images[0])
        except Exception:  # noqa: BLE001
            continue
        check(os.path.relpath(images[0], session_dir), base, hdr)
    lv = os.path.join(session_dir, "mrLastView.mat")
    if last_view and os.path.isfile(lv):
        try:
            view = matfile.loadmat(lv, variable_names=["view"]).get("view")
        except Exception:  # noqa: BLE001
            view = None
        bases = view.get("baseVolumes") if isinstance(view, matfile.MatStruct) else None
        for base in as_list(bases) if bases is not None else []:
            if isinstance(base, matfile.MatStruct) and _base_type(base) in (1, 2):
                hdr = base.get("hdr")
                if isinstance(hdr, matfile.MatStruct):
                    check("mrLastView.mat", base, hdr)
    return found


# ----------------------------------------------------------------------------------------------
# stimfiles that do not pair with the runs of a concatenation, an average's that differ
# ----------------------------------------------------------------------------------------------
def _mgl_trials(sf) -> list:
    """An mgl stimfile's trials, for comparing two stimfiles whatever variable an analysis
    names: for each task and phase (getTaskParameters), the trials' volumes and every parameter's
    and randVar's value per trial."""
    from .analysis.stimvol import get_task_parameters
    e = get_task_parameters(sf.myscreen, sf.task)
    tasks = e if (isinstance(e, list) and e and isinstance(e[0], list)) else [e]
    out = []
    for phases in tasks:
        for p in phases:
            vols = np.ravel(np.asarray(p.get("trialVolume", np.zeros(0)), dtype=float))
            values = {}
            for kind in ("parameter", "randVars"):
                group = p.get(kind)
                if not isinstance(group, matfile.MatStruct):
                    continue
                for name in group.fieldnames():
                    try:
                        values[f"{kind}.{name}"] = np.ravel(np.asarray(group[name], dtype=float))
                    except (TypeError, ValueError):
                        values[f"{kind}.{name}"] = repr(group[name])
            out.append((vols, values))
    return out


def _mgl_differences(a, b) -> str:
    """How two stimfiles' trials (:func:`_mgl_trials`) differ, in a few words; '' when they do
    not."""
    if len(a) != len(b):
        return f"{len(b)} task phases against {len(a)}"
    for (va, pa), (vb, pb) in zip(a, b):
        if va.size != vb.size:
            return f"{vb.size} trials against {va.size}"
        moved = int(np.sum(va != vb))
        if moved:
            by = float(np.max(np.abs(va - vb)))
            return (f"{moved} of {va.size} trials at other volumes, by up to {by:g} volume"
                    f"{'' if by == 1 else 's'}")
        if sorted(pa) != sorted(pb):
            return "other variables"
        for name in sorted(pa):
            x, y = pa[name], pb[name]
            same = (x == y) if isinstance(x, str) or isinstance(y, str) else \
                (x.shape == y.shape and np.array_equal(x, y, equal_nan=True))
            if not same:
                return f"other values of {name.split('.', 1)[1]}"
    return ""


def _events_of(sf, tr, n_frames):
    """A non-mgl stimfile's events as getStimvol reads them (names, stimvols, durations), on a
    scan of ``n_frames`` frames of ``tr`` s without junk frames."""
    from .analysis.stimvol import get_stimvol
    d = matfile.MatStruct(stimfile=[sf], tr=tr, dim=np.array([[1.0, 1.0, 1.0, n_frames]]))
    d = get_stimvol(d, "x")
    return ([str(x) for x in np.ravel(d.stimNames)], list(d.stimvol), list(d.stimDurations))


def _stimfiles_differ(files, tr, n_frames) -> list:
    """For each of ``files`` (loaded stimfiles) after the first whose events are not the
    first's: (its name, how they differ) -- mgl stimfiles compared trial by trial (volumes and
    every variable), the other kinds by the events getStimvol reads."""
    from .analysis.stimvol import _differences, _file_label, _same_events
    kinds = [str(f.filetype) for f in files]
    out = []
    if all(k == "mgl" for k in kinds):
        first = _mgl_trials(files[0])
        for f in files[1:]:
            how = _mgl_differences(first, _mgl_trials(f))
            if how:
                out.append((_file_label(f), how))
        return out
    if "mgl" in kinds:
        return [(_file_label(f), f"an {k} stimfile beside the first's {kinds[0]}")
                for f, k in zip(files[1:], kinds[1:]) if k != kinds[0]]
    first = _events_of(files[0], tr, n_frames)
    for f in files[1:]:
        other = _events_of(f, tr, n_frames)
        if not _same_events(first, other):
            out.append((_file_label(f), _differences(first, other, 1.0)))
    return out


def check_stimfiles(session_dir) -> tuple:
    """The stimfile links of ``session_dir`` that MATLAB's analyses read wrongly: ``(findings,
    notes)``, each a list of ``(scan, text)``. Findings:

    * a concatenation whose runs and stimfiles do not pair -- a run whose original scan has no
      stimfile (MATLAB's getStimvol takes viewGet's list in order: the events of the runs after
      it go into the run before them, the last run gets none, without a word), a run linked to
      several (getStimvol stops with an error; pRF (v2) takes one per scan of a run that is an
      average), the concatenation linked itself to fewer stimfiles than it has runs (getStimvol
      reads them as the first runs');
    * a scan without concatInfo nesting several stimfiles in one entry (a scan it was made from
      linked to two: getStimvol stops with an error).

    A concatenation none of whose runs has a stimfile is no finding (an analysis that needs none,
    a corAnal). Notes: a scan without concatInfo with several stimfiles whose events differ -- an
    average of scans with a stimfile each, or a scan linked to several: an analysis takes the
    first one's events (MATLAB's getStimvol without a word, the port's with a warning; mgl
    stimfiles compared trial by trial, whatever variable an analysis names) -- a note, not a
    finding, since an average may be made for another purpose (the user's decision of
    2026-12-06); and scans that could not be checked (a stimfile that cannot be read, ...).
    Read only: the session is opened with ``mlr.read_only`` set -- or, when it is the open one,
    a view of it made and deleted --, and nothing is written. Not in MATLAB (the bug policy's tool
    for existing data: analysis/stimvol.py refuses the findings' cases, docs/differences.md "Fixed
    on purpose")."""
    from .analysis import stimvol as SV
    from .core.mlr import close_session, mlr, open_session
    from .core.view import delete_view, new_view, view_get
    home = os.path.realpath(os.path.abspath(os.path.expanduser(os.fspath(session_dir))))
    opened = not mlr.is_open
    if not opened and os.path.realpath(mlr.home_dir or "") != home:
        raise ValueError(f"(check-session) Another session is open ({mlr.home_dir}): close it "
                         "first")
    if opened:
        open_session(home)
    read_only, disp, warn = mlr.read_only, mlr.disp, mlr.warn
    mlr.read_only = True
    mlr.disp = lambda m: None
    mlr.warn = lambda m: None
    findings, notes = [], []
    v = new_view()
    try:
        for g in range(1, int(view_get(v, "numberOfGroups") or 0) + 1):
            for s in range(1, int(view_get(v, "nScans", g) or 0) + 1):
                try:
                    _check_scan_stimfiles(v, s, g, findings, notes)
                except Exception as e:  # noqa: BLE001  (said: the rest is checked)
                    notes.append((SV._origin_label(s, g), f"not checked: {type(e).__name__}: {e}"))
    finally:
        mlr.disp, mlr.warn = disp, warn
        # (the flag put back first: a session closed read-only is reopened read-only later in the
        #  process -- core/mlr.py close_session -- and this check's read-only is its own)
        mlr.read_only = read_only
        if opened:
            close_session()
        else:
            delete_view(v, keep_session=True)   # (the caller's session stays open)
    return findings, notes


def _check_scan_stimfiles(v, s, g, findings, notes=None):
    """:func:`check_stimfiles` for one scan (appends to ``findings``, and to ``notes`` a scan whose
    several stimfiles differ)."""
    from .analysis import stimvol as SV
    from .core.view import view_get
    ci = view_get(v, "concatInfo", s, g)
    if ci is not None and not matfile.is_empty(ci) and "runTransition" in ci:
        n = int(np.atleast_2d(np.asarray(ci.runTransition, dtype=float)).shape[0])
        label = SV._scan_label(s, g)
        links = SV._concat_links(s, g, n)
        if links is None:
            return
        own, runs = links
        if own:
            k = len(own)
            if k < n:
                what = ("MATLAB's getStimvol reads it as run 1's: the events within run 1's frames "
                        "are kept and every later one removed" if k == 1 else
                        f"MATLAB's getStimvol reads them as the first {k} runs' stimfiles: "
                        f"{SV._runs_text(list(range(k + 1, n + 1)))} get no events")
                findings.append((f"{label} ({n} runs)",
                                 f"linked itself to {k} stimfile{'' if k == 1 else 's'} "
                                 f"({', '.join(own)}), not its runs. {what}, without a word: "
                                 "event-related and GLM analyses MATLAB made of this scan are "
                                 "wrong."))
            elif k > n:
                findings.append((f"{label} ({n} runs)",
                                 f"linked itself to {k} stimfiles ({', '.join(own)}), more than "
                                 "its runs: MATLAB's getStimvol stops with an index error."))
            return
        if not any(r.names for r in runs):
            return
        parts, missing, several = SV._run_problems(runs, "events")
        if not parts:
            return
        text = "; ".join(parts) + "."
        if missing:
            at_end = missing == list(range(n - len(missing) + 1, n + 1))
            text += (f" MATLAB's getStimvol leaves {SV._runs_text(missing)} without events, "
                     "without a word" if at_end else
                     " MATLAB's getStimvol takes the stimfiles in order: the events of the runs "
                     "after a missing one go into the run before them and the last run gets "
                     "none, without a word")
            text += ": event-related and GLM analyses MATLAB made of this scan are wrong."
        if several:
            text += (" A run with several stimfiles stops MATLAB's getStimvol with an error (pRF "
                     "(v2) takes one for each scan of a run that is an average of scans).")
        findings.append((f"{label} ({n} runs)", text))
        return
    label = SV._origin_label(s, g)
    origs = SV._originals(s, g)
    if SV._own_names(s, g) and len(SV._own_names(s, g)) == 1:
        return                                 # (one stimfile of its own: read instead)
    entries = view_get(v, "stimFile", s, g) or []
    nested = [e for e in entries if len(SV._entry_files(e)) > 1]
    if nested:
        names = [SV._file_label(f) for f in SV._entry_files(nested[0])]
        findings.append((label, f"a scan it was made from is linked to {SV._names_text(names)}: "
                                "MATLAB's getStimvol stops with an error here (a scan needs one "
                                "stimfile)."))
        return
    files = [f for e in entries for f in SV._entry_files(e)]
    if len(files) < 2:
        return
    tr = float(np.ravel(np.asarray(view_get(v, "framePeriod", s, g), dtype=float))[0])
    n_frames = float(np.ravel(np.asarray(view_get(v, "totalFrames", s, g), dtype=float))[0])
    differ = _stimfiles_differ(files, tr, n_frames)
    if not differ:
        return
    first = SV._file_label(files[0])
    what = (f"an average of {len(origs)} scans with a stimfile each" if len(origs) > 1 else
            f"linked to {len(files)} stimfiles")
    how = "; ".join(f"{name}: {text}" for name, text in differ)
    # (a note, not a finding: an average may be made for another purpose than an event-related
    #  analysis -- the user's decision of 2026-12-06; getStimvol warns and takes the first's)
    (notes if notes is not None else findings).append(
        (label, f"{what} ({', '.join(SV._file_label(f) for f in files)}), whose events differ "
                f"({how}): an event-related or GLM analysis of this scan uses {first}'s events "
                "(MATLAB's getStimvol without a word, mrPyTools with a warning) -- right if the "
                "scans averaged were runs of one stimulus sequence; otherwise analyse the runs "
                "as a concatenation."))


def cmd_check_session(args):
    """Report (never fix) the signature of MATLAB's Delete Scan -- groups with more auxParams
    than scans --, stimfile links MATLAB's analyses read wrongly (:func:`check_stimfiles`:
    concatenations whose runs and stimfiles do not pair; scans whose several stimfiles' events
    differ are noted, not counted) and flat/surface bases made with an anatomy header storing pixdim(6:8) other than 1
    (MATLAB's File > Import flat). Exit status 1 when one is found, 2 when there is no
    mrSession.mat."""
    if not os.path.isfile(os.path.join(args.session, "mrSession.mat")):
        print(f"{args.session}: no mrSession.mat")
        return 2
    status = 0
    found = check_session(args.session)
    if not found:
        print(f"{args.session}: no group has more auxParams than scans")
    else:
        status = 1
        for name, n_scans, n_aux, rows in found:
            print(f"group {name!r}: {n_scans} scan(s) but {n_aux} auxParams entries")
            for s, fname, summary in rows:
                print(f"  {'scan %d' % s if s else 'surplus':>8}  {fname:<28} {summary}")
        print("\nMATLAB's Delete Scan (viewSet deleteScan) removes a scan but not its auxParams "
              "entry,\nso from the deleted scan on each scan reads the entry of the scan before "
              "it: its\nstimfile (event-related and GLM designs), dicomInfo, eye position, spike "
              "info and fid\nfile. Scans made from these (motion compensation, averages, "
              "concatenations) read their\noriginal scans' entries. Compare each scan's file with "
              "its entry above; relink the\nstimfiles that are wrong (Edit > Scan > Link Stimfile, "
              "or viewSet stimFilename), then\nrecompute the analyses that used them. Nothing was "
              "changed.")
    stim, notes = check_stimfiles(args.session)
    if not stim:
        print(f"{args.session}: no stimfile link that MATLAB's analyses read wrongly (the runs of "
              "each concatenation pair with their stimfiles)")
    else:
        status = 1
        print()
        for where, text in stim:
            print(f"{where}: {text}")
        print("\nMATLAB's getStimvol, which places the events of every event-related and GLM "
              "analysis, takes a\nconcatenation's stimfiles in order -- one per run, whatever run "
              "each belongs to --, without a\nword; mrPyTools refuses such a concatenation "
              "(docs/differences.md, \"Fixed on purpose\"). Link "
              "each run's stimfile to the run's original scan (group Raw: mrpytools\nset-stimfile, "
              "or Edit > Scan > Set Stimfiles... in the mrLoadRet window), or one stimfile to a\n"
              "scan itself (Edit > Scan > Link Stimfile: read before the stimfiles of the scans it "
              "was made\nfrom), then recompute the analyses MATLAB made of these scans. Nothing was "
              "changed.")
    for where, text in notes:
        print(f"{where}: {text}")
    bases = check_base_origins(args.session, last_view=not getattr(args, "no_last_view", False))
    if not bases:
        print(f"{args.session}: no flat or surface base made with an anatomy header storing "
              "pixdim(6:8) other than 1")
        return status
    print()
    for where, name, btype, pix, offset in bases:
        kind = {1: "flat", 2: "surface"}.get(btype, "base")
        print(f"{where}: {kind} base {name!r} made with pixdim(6:8) = "
              f"[{' '.join('%g' % x for x in pix)}]: coordinates "
              f"[{' '.join('%g' % x for x in offset)}] voxels below makeFlat's placement")
    print("\nMATLAB's File > Import flat (importFlatOFF without params) builds the flat from "
          "mrFlatViewer's\nsurfaces, which mrFlatViewer puts in array coordinates with the "
          "anatomy's header as\ncbiReadNifti reads it, and keeps that header. Where that header "
          "stores pixdim(6:8) other\nthan 1 (old SurfRelax .hdr files store 0) the flat lies "
          "(1 - pixdim(6:8))/voxel size\nvoxels below where makeFlat and importSurfaceOFF put the "
          "same surfaces -- for surfaces\nfrom FreeSurfer, that many voxels off the anatomy on "
          "each axis, so overlays and ROIs on\nthe flat are read from the wrong voxels. "
          "'mrpytools fix-base-origin Anatomy/<name>.img'\nwrites a corrected copy of a saved base "
          "(one only in mrLastView.mat: save it first,\nFile > Base anatomy > Save), or import "
          "the flat again with mrPyTools. Nothing was changed.")
    return 1


def cmd_set_stimfile(args):
    """``mrpytools set-stimfile [session]``: MATLAB's setStimfile (the lab's gru/mrTools) in the
    terminal -- groupInfo('Raw'), the stimfiles of Etc with the scans of group 1 linked to each,
    and the question until y (save) or q (quit): edit/setstimfile.py terminal_main (its exit
    statuses: 0 saved, 1 nothing saved, 2 no folder or no mrSession.mat, 130 Ctrl-C)."""
    from .edit.setstimfile import terminal_main
    return terminal_main(args.session)


# ----------------------------------------------------------------------------------------------
# disp-overlay: mrDispOverlay for NIfTI maps made by other programs
# ----------------------------------------------------------------------------------------------
DISP_OVERLAY_DESCRIPTION = """\
Show maps made by other programs (FSL, AFNI, SPM, a Python script, ...) as overlays in the
mrLoadRet window -- MATLAB's mrDispOverlay(map, scanNum, groupNum) for image files: the window
opens on the session (restoring mrLastView.mat, as 'mrpytools gui'), the maps installed and
shown, fully interrogable; the command ends when the window is closed (closing it is mrQuit:
mrLastView.mat is saved unless --read-only). With --save-name the analysis is saved instead,
without the window (MATLAB's saveName).

Each file is read and checked against the scan as File > Import > Overlay reads it: NIfTI
(.nii, .nii.gz, .hdr/.img) or a .mat file holding one array; every frame of a 4-D file is a
map. A map whose x, y and slices are the scan's goes in as it is; one of other dimensions is
resampled through its sform into the scan (as importOverlay does); one of other dimensions
without an sform is refused, with nothing shown or saved."""

DISP_OVERLAY_EPILOG = """\
which scans get which maps (as mrDispOverlay):
  one scan (--scan N)       every map is an overlay of that scan
  several (--scan 1 2 3)    a map per scan, in order: one overlay with data for each --
                            or one map for all of them

where the overlays go: as mrDispOverlay, into the group's current analysis when the window
restores one from mrLastView.mat, else into a new analysis named --anal-name (default
mrDispOverlayAnal); with --save-name always a new analysis, saved as
<session>/<group>/<anal-name>/<save-name>.mat.

overlay names: --overlay-names, one per overlay (the missing ones <first name>2, 3, ...), or
--name (also spelt --overlay-name); by default the files' names without their extensions
('<name> (frame k)' for the frames of a 4-D file).

Give --read-only (or --save-name NAME) first, right after disp-overlay: a line cut short then
stays harmless (a window without them writes mrLastView.mat into the session when it is
closed -- for your own sessions only). Options that take several values (--scan 1 2,
--overlay-names) go after the files. Negative numbers for --range and --clip may be written as
-5, -0.5 or -5e-1. The guide: docs/mr_disp_overlay.md.

examples:
  mrpytools disp-overlay --read-only ~/data/mysession zstat1.nii.gz --scan 1 --group MotionComp
  mrpytools disp-overlay --read-only ~/data/mysession map.nii --scan 1 --group Raw --name myMap
  mrpytools disp-overlay --read-only ~/data/mysession tstat.nii --group 2 --range -5 5 --clip 2 -2 --colormap-type setRangeToMaxAroundZero
  mrpytools disp-overlay --read-only ~/data/mysession run1_r2.nii run2_r2.nii --scan 1 2 --name r2
  mrpytools disp-overlay --save-name betaAnal --anal-name betas ~/data/mysession betas.nii

exit status: 0 the window was closed (or the analysis saved); 1 refused -- before anything is
shown or saved: a file that cannot be read or put into the scan, a group or scan the session
lacks, an existing --save-name without --overwrite, no GUI or display for the window -- or failed
(an error once the window was open: the window is closed again without writing); 2 wrong
arguments; 130 Ctrl-C (which closes the window first)."""


#: a negative number for argparse -- '-5', '-0.5', '-.5' and also '-5e-1' (Python before 3.14
#: takes '-5e-1' for an option: '--range -5e-1 5' would fail with 'expected 2 arguments';
#: Python 3.14's argparse matches such numbers itself)
_NEGATIVE_NUMBER = r"^-(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$"


def _add_disp_overlay_parser(sub):
    """``mrpytools disp-overlay``'s arguments (also used by the tests)."""
    import re
    p = sub.add_parser("disp-overlay", formatter_class=argparse.RawDescriptionHelpFormatter,
                       help="show NIfTI maps made by other programs as overlays in the mrLoadRet "
                            "window (MATLAB's mrDispOverlay), or save them as an analysis "
                            "(--save-name)",
                       description=DISP_OVERLAY_DESCRIPTION, epilog=DISP_OVERLAY_EPILOG)
    # (argparse's own attribute: what it takes for a negative number rather than an option)
    p._negative_number_matcher = re.compile(_NEGATIVE_NUMBER)
    p.add_argument("session", help="session folder holding mrSession.mat")
    p.add_argument("maps", nargs="+", metavar="map",
                   help="image file: NIfTI .nii / .nii.gz, .hdr/.img, or a .mat file holding one "
                        "array (each frame of a 4-D file is a map)")
    p.add_argument("--scan", type=int, nargs="+", default=[1], metavar="N",
                   help="the scan(s) of the group (default 1)")
    p.add_argument("--group", default="1", metavar="G",
                   help="the group: a number or a name (default 1)")
    p.add_argument("--name", "--overlay-name", dest="overlay_name", metavar="NAME",
                   help="the overlay's name (mrDispOverlay's overlayName; made a valid MATLAB "
                        "name: 'my map' becomes my_map)")
    p.add_argument("--overlay-names", nargs="+", metavar="NAME",
                   help="a name per overlay (overlayNames)")
    p.add_argument("--range", nargs=2, type=float, metavar=("MIN", "MAX"),
                   help="the colormap's range (default: the smallest and largest value of the "
                        "maps)")
    p.add_argument("--clip", nargs=2, type=float, metavar=("MIN", "MAX"),
                   help="the values shown (default as --range; MIN above MAX hides the values "
                        "between them: --clip 2 -2)")
    p.add_argument("--cmap", metavar="NAME",
                   help="the colormap, by name: hot, jet, gray, cool, hsv, ... or mrTools' "
                        "(redGreenCmap, ...) with 256 colours (default: the brightest 256 of "
                        "hot(312))")
    p.add_argument("--colormap-type", metavar="TYPE",
                   help="setRangeToMax (default), normal, setRangeToMaxAroundZero, ...")
    p.add_argument("--interrogator", metavar="NAME",
                   help="the function a click on the overlay runs (default timecoursePlot)")
    p.add_argument("--anal-name", metavar="NAME",
                   help="the new analysis' name and type (default mrDispOverlayAnal)")
    p.add_argument("--save-name", metavar="NAME",
                   help="save the analysis as <session>/<group>/<anal-name>/NAME.mat instead of "
                        "opening the window")
    p.add_argument("--overwrite", action="store_true",
                   help="with --save-name: replace an existing NAME.mat (otherwise refused)")
    p.add_argument("--read-only", action="store_true",
                   help="a read-only window: nothing is written into the session, not even "
                        "mrLastView.mat when it is closed (not with --save-name)")
    p.add_argument("--use-sform", action="store_true",
                   help="resample through the file's sform also when its dimensions are the "
                        "scan's (File > Import > Overlay's useSform)")
    p.add_argument("--interp-method", choices=("nearest", "linear", "spline"),
                   help="the interpolation when a map is resampled (default: the interpMethod "
                        "preference, else nearest)")
    p.set_defaults(func=cmd_disp_overlay)
    return p


def _disp_overlay_options(args, names) -> dict:
    """mr_disp_overlay's options from the command's flags; the overlay names default to the
    files' names (``names``, one per map)."""
    opts = {}
    if args.overlay_names:
        opts["overlayNames"] = list(args.overlay_names)
    if args.overlay_name:
        opts["overlayName"] = args.overlay_name
    if not args.overlay_names and not args.overlay_name:
        if len(args.scan) == 1 and len(names) > 1:
            opts["overlayNames"] = list(names)
        else:
            opts["overlayName"] = names[0]
    for flag, name in (("range", "range"), ("clip", "clip")):
        value = getattr(args, flag)
        if value is not None:
            opts[name] = [float(x) for x in value]
    for flag, name in (("cmap", "cmap"), ("colormap_type", "colormapType"),
                       ("interrogator", "interrogator"), ("anal_name", "analName"),
                       ("save_name", "saveName")):
        value = getattr(args, flag)
        if value:
            opts[name] = value
    return opts


def cmd_disp_overlay(args, block=None):
    """``mrpytools disp-overlay <session> <map> ...``: the maps read and checked
    (analysis/dispoverlay.py load_overlay_maps, File > Import > Overlay's reader), then
    mr_disp_overlay: the window opened and waited for (``block`` False: not waited for -- the
    tests), or with --save-name the analysis saved without it. Exit statuses: 0 done, 1 refused
    (before anything is shown or saved) or failed (a window that had opened is closed again
    without writing), 2 contradictory flags, 130 Ctrl-C."""
    import shlex
    home = os.path.abspath(os.path.expanduser(args.session))
    prog = "mrpytools disp-overlay"
    if not os.path.isfile(os.path.join(home, "mrSession.mat")):
        print(f"No mrSession.mat in {home}\nTo create a session from the NIfTI files in "
              f"{os.path.join(home, 'Raw', 'TSeries')}: mrpytools init {shlex.quote(home)}",
              file=sys.stderr)
        return 1
    if args.save_name and args.read_only:
        print(f"{prog}: --save-name writes into the session, which --read-only forbids",
              file=sys.stderr)
        return 2
    if args.overwrite and not args.save_name:
        print(f"{prog}: --overwrite needs --save-name", file=sys.stderr)
        return 2
    paths = [os.path.abspath(os.path.expanduser(p)) for p in args.maps]
    window = not args.save_name
    show = None
    if window:
        try:
            from .gui import show
        except ImportError as e:
            print(f"{prog}: the mrLoadRet window needs the GUI, which cannot be imported ({e}): "
                  "in the venv, pip install -e '.[gui]' -- or give --save-name to save the "
                  "analysis without the window. Nothing was shown or saved.", file=sys.stderr)
            return 1
        from .analysis.dispoverlay import _display_unavailable
        reason = _display_unavailable()
        if reason is not None:
            print(f"{prog}: the mrLoadRet window cannot open: {reason} -- give --save-name to "
                  "save the analysis without the window. Nothing was shown or saved.",
                  file=sys.stderr)
            return 1
    from .analysis.dispoverlay import load_overlay_maps, mr_disp_overlay
    from .core.mlr import close_session, mlr, open_session
    from .core.prefs import set_pref
    from .core.ui import configure_logging, install_excepthook
    from .core.view import delete_view, new_view, view_get
    from .io.matfile import MatStruct, is_empty
    configure_logging()
    restore_hooks = install_excepthook()
    restore_qt_messages = None
    try:
        if window:
            restore_qt_messages = show.install_message_handler()   # (Qt's messages: the log)
        os.chdir(home)                      # (mrLoadRet runs in the session directory)
        open_session(home, read_only=bool(args.read_only))
        v0 = new_view()
        group = int(args.group) if str(args.group).strip().isdigit() else str(args.group)
        try:
            maps, names = load_overlay_maps(v0, paths, args.scan, group,
                                            use_sform=args.use_sform,
                                            interp_method=args.interp_method)
        except ValueError as e:
            print(f"{prog}: {e}. Nothing was shown or saved.", file=sys.stderr)
            close_session()
            return 1
        opts = _disp_overlay_options(args, names)
        if not window:
            group_name = view_get(v0, "groupName", view_get(v0, "groupNum", group))
            target = ses.analysis_path(home, MatStruct(groupName=group_name,
                                                       type=args.anal_name or "mrDispOverlayAnal",
                                                       name=args.save_name))
            if os.path.exists(target) and not args.overwrite:
                print(f"{prog}: {target} exists: give --overwrite to replace it, or another "
                      "--save-name. Nothing was saved.", file=sys.stderr)
                close_session()
                return 1
            if args.overwrite:
                set_pref("overwritePolicy", "Overwrite")         # (in memory, for this run)
            try:
                _, analysis = mr_disp_overlay(maps, args.scan, group, None, **opts)
            except Exception as e:  # noqa: BLE001  (the reason, then exit status 1)
                print(f"{prog}: {e}. Nothing was saved.", file=sys.stderr)
                close_session()
                return 1
            saved = analysis is not None and os.path.isfile(target)
            close_session()
            if not saved:
                print(f"{prog}: nothing was saved (see the messages above)", file=sys.stderr)
                return 1
            n = len(list(analysis.overlays)) if not is_empty(analysis.overlays) else 0
            print(f"(mrDispOverlay) Saved {target} ({n} overlay(s))")
            return 0
        try:
            v, analysis = mr_disp_overlay(maps, args.scan, group, None, show=True, block=False,
                                          **opts)
        except Exception as e:  # noqa: BLE001  (the reason, then exit status 1)
            # (refusals come before the window opens: mr_disp_overlay decides them first; an
            #  error once it was open closes it again, writing nothing)
            windows = show.session_windows()
            print(f"{prog}: {e}" + (". The window was closed again; nothing was saved."
                                    if windows else ". Nothing was shown or saved."),
                  file=sys.stderr)
            for w in windows:
                w.read_only = True          # (closed after a failure: nothing written)
                w.close()
            if mlr.is_open:
                close_session()
            return 1
        delete_view(v0)                     # (the window's view keeps the session open)
        if analysis is None:
            print(f"{prog}: no overlay was installed (see the messages above)", file=sys.stderr)
        if block is False:
            return 0
        try:
            show.wait_for_windows()
        except KeyboardInterrupt:
            return 130
        return 0
    finally:
        if restore_qt_messages is not None:
            restore_qt_messages()
        restore_hooks()


def main(argv=None):
    p = argparse.ArgumentParser(prog="mrpytools")
    sub = p.add_subparsers(dest="cmd", required=True)
    pi = sub.add_parser("info", help="summarize a session")
    pi.add_argument("session")
    pi.set_defaults(func=cmd_info)
    pr = sub.add_parser("roundtrip", help="re-write all session files to another directory")
    pr.add_argument("session")
    pr.add_argument("out")
    pr.add_argument("--no-images", action="store_true", help="skip Anatomy images")
    pr.set_defaults(func=cmd_roundtrip)
    pf = sub.add_parser("fix-surface-offset",
                        help="copy a MATLAB-made FreeSurfer surface/flat base without MATLAB's "
                             "(1/voxel - 1)-voxel surface offset")
    pf.add_argument("base", help="Anatomy/<name>.mat of a surface or flat base")
    pf.add_argument("--voxel-size", type=float, default=None,
                    help="the volume anatomy's voxel size in mm (default: from the base)")
    pf.add_argument("--out", default=None, help="output file (default <name>_offsetFixed.mat)")
    pf.add_argument("--force", action="store_true", help="correct a base marked as corrected")
    pf.set_defaults(func=cmd_fix_surface_offset)
    po = sub.add_parser("fix-base-origin",
                        help="copy a flat/surface base made with an anatomy header storing "
                             "pixdim(6:8) other than 1 (MATLAB's File > Import flat) with its "
                             "coordinates where makeFlat puts them")
    po.add_argument("base", help="Anatomy/<name>.img (or .hdr, .nii, .mat) of a saved flat or "
                                 "surface base")
    po.add_argument("--out", default=None,
                    help="output name (default <name>_originFixed: .mat and .hdr/.img or .nii)")
    po.set_defaults(func=cmd_fix_base_origin)
    pc = sub.add_parser("check-session",
                        help="report groups with more auxParams than scans (left by MATLAB's "
                             "Delete Scan: later scans read their predecessor's stimfile), "
                             "stimfile links MATLAB's analyses read wrongly (a concatenation "
                             "whose runs and stimfiles do not pair, a scan whose several "
                             "stimfiles differ) and flat/surface bases made with an anatomy "
                             "header storing pixdim(6:8) other than 1 (MATLAB's File > Import "
                             "flat); changes nothing")
    pc.add_argument("session")
    pc.add_argument("--no-last-view", action="store_true",
                    help="do not read mrLastView.mat (read whole) for its bases")
    pc.set_defaults(func=cmd_check_session)
    ps = sub.add_parser("set-stimfile",
                        help="link the mgl stimfiles of <session>/Etc to the scans of group 1 "
                             "(Raw), as MATLAB's setStimfile: the listing and its question in "
                             "the terminal")
    ps.add_argument("session", nargs="?", default=".",
                    help="session folder holding mrSession.mat (default: the current folder)")
    ps.set_defaults(func=cmd_set_stimfile)
    pg = sub.add_parser("gui", help="open the mrLoadRet main window")
    pg.add_argument("session", nargs="?", default=".")
    pg.add_argument("--read-only", action="store_true",
                    help="write nothing into the session: the commands that would write (the "
                         "analyses, motion compensation, Average, Concatenate, the imports that "
                         "add scans, the Save items, ...) refuse with a message in the status "
                         "bar, and mrLastView.mat is not saved when the last window is closed (or "
                         "File > Quit); the windows Window > New Window opens are read-only too")
    pg.set_defaults(func=lambda a: __import__("mrpytools.gui.app", fromlist=["main"]).main(
        [a.session] + (["--read-only"] if a.read_only else [])))
    pn = sub.add_parser("init", help="make a session's mrSession.mat and Readme.txt from the "
                                     "NIfTI files in <session>/Raw/TSeries with mrInit's dialogs "
                                     "(needs the 'gui' extra)")
    pn.add_argument("session", nargs="?", default=".",
                    help="session folder holding Raw/TSeries (default: the current folder)")
    pn.set_defaults(func=lambda a: __import__("mrpytools.gui.initapp", fromlist=["main"]).main(
        [a.session]))
    pa = sub.add_parser("align", help="open the mrAlign window (align a source anatomy to a "
                                      "destination volume)")
    pa.add_argument("destination", nargs="?", default=None,
                    help="destination (volume) NIfTI file, loaded as File > Load Destination")
    pa.add_argument("source", nargs="?", default=None,
                    help="source (inplane) NIfTI file, loaded as File > Load Source")
    pa.add_argument("--read-only", action="store_true",
                    help="refuse every command that writes a file")
    pa.set_defaults(func=lambda a: __import__("mrpytools.align.app", fromlist=["main"]).main(
        (["--read-only"] if a.read_only else [])
        + [x for x in (a.destination, a.source) if x is not None]))
    _add_disp_overlay_parser(sub)
    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
