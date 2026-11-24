"""Command line entry point: ``mrpytools <command> ...``.

Commands
--------
info <session>               summary of a session (groups, scans, analyses, bases, ROIs)
roundtrip <session> <out>    read every session file with mrpytools and write it to <out>
                             (for checking in MATLAB that Python-written files are identical)
fix-surface-offset <base>    copy a MATLAB-made FreeSurfer surface/flat base with MATLAB's
                             (1/voxel - 1)-voxel surface offset removed (sub-mm anatomies)
gui [session] [--read-only]  open the mrLoadRet window (needs the 'gui' extra)
"""

from __future__ import annotations

import argparse
import glob
import os
import sys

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
    pg = sub.add_parser("gui", help="open the mrLoadRet main window")
    pg.add_argument("session", nargs="?", default=".")
    pg.add_argument("--read-only", action="store_true", help="do not save mrLastView.mat on quit")
    pg.set_defaults(func=lambda a: __import__("mrpytools.gui.app", fromlist=["main"]).main(
        [a.session] + (["--read-only"] if a.read_only else [])))
    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
