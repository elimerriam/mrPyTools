"""Command line entry point: ``mrpytools <command> ...``.

Commands
--------
info <session>               summary of a session (groups, scans, analyses, bases, ROIs)
roundtrip <session> <out>    read every session file with mrpytools and write it to <out>
                             (for checking in MATLAB that Python-written files are identical)
fix-surface-offset <base>    copy a MATLAB-made FreeSurfer surface/flat base with MATLAB's
                             (1/voxel - 1)-voxel surface offset removed (sub-mm anatomies)
check-session <session>      report groups with more auxParams than scans, which MATLAB's
                             Delete Scan leaves (each later scan then reads its predecessor's
                             stimfile, dicomInfo, ...); changes nothing; exit status 1 if found
gui [session] [--read-only]  open the mrLoadRet window (needs the 'gui' extra)
"""

from __future__ import annotations

import argparse
import glob
import os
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


def cmd_fix_surface_offset(args):
    """Write a copy of a MATLAB-made surface/flat base file with MATLAB's FreeSurfer surface
    offset removed (io.surface.correct_surface_offset). The original is never overwritten."""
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
    if os.path.abspath(out) == os.path.abspath(args.base) or os.path.exists(out):
        print(f"{out} exists (or is the input); choose another name with --out")
        return 1
    fixed.name = os.path.splitext(os.path.basename(out))[0]     # the base name mrLoadRet shows
    matfile.savemat(out, {"base": fixed})
    print(f"{args.base}: coordinates moved by {-offset} voxels -> {out} (base '{fixed.name}')")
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


def cmd_check_session(args):
    """Report (never fix) the signature of MATLAB's Delete Scan: groups with more auxParams
    than scans. Exit status 1 when one is found, 2 when there is no mrSession.mat."""
    if not os.path.isfile(os.path.join(args.session, "mrSession.mat")):
        print(f"{args.session}: no mrSession.mat")
        return 2
    found = check_session(args.session)
    if not found:
        print(f"{args.session}: no group has more auxParams than scans")
        return 0
    for name, n_scans, n_aux, rows in found:
        print(f"group {name!r}: {n_scans} scan(s) but {n_aux} auxParams entries")
        for s, fname, summary in rows:
            print(f"  {'scan %d' % s if s else 'surplus':>8}  {fname:<28} {summary}")
    print("\nMATLAB's Delete Scan (viewSet deleteScan) removes a scan but not its auxParams entry,\n"
          "so from the deleted scan on each scan reads the entry of the scan before it: its\n"
          "stimfile (event-related and GLM designs), dicomInfo, eye position, spike info and fid\n"
          "file. Scans made from these (motion compensation, averages, concatenations) read their\n"
          "original scans' entries. Compare each scan's file with its entry above; relink the\n"
          "stimfiles that are wrong (Edit > Scan > Link Stimfile, or viewSet stimFilename), then\n"
          "recompute the analyses that used them. Nothing was changed.")
    return 1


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
    pc = sub.add_parser("check-session",
                        help="report groups with more auxParams than scans (left by MATLAB's "
                             "Delete Scan: later scans read their predecessor's stimfile); "
                             "changes nothing")
    pc.add_argument("session")
    pc.set_defaults(func=cmd_check_session)
    pg = sub.add_parser("gui", help="open the mrLoadRet main window")
    pg.add_argument("session", nargs="?", default=".")
    pg.add_argument("--read-only", action="store_true", help="do not save mrLastView.mat on quit")
    pg.set_defaults(func=lambda a: __import__("mrpytools.gui.app", fromlist=["main"]).main(
        [a.session] + (["--read-only"] if a.read_only else [])))
    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
