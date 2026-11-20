# Differences from MATLAB mrTools

Policy (PLAN.md §3.3, agreed 2026-11-19): reproduce behaviour that changes what users see; fix
crashes and data errors; list every deviation here.

## Fixed on purpose

| MATLAB behaviour | mrPyTools | where |
|---|---|---|
| `viewGet 'datadir'/'tseriesdir'/'roidir'/...` create missing directories as a side effect (recreating pruned `Raw/`) | reading never creates directories; writers create only the directory they write into | io/session.py |
| corAnal merge drops `trigonometricFunction` from old params | (Phase 6) | — |
| `setRangeToMax` for alpha overlays references an undefined variable | (Phase 2) | — |
| `setRangeToMaxAcrossSlices` wrong indexing after the first overlay | (Phase 2) | — |

## Kept on purpose (MATLAB quirks reproduced)

| quirk | where |
|---|---|
| `base2mag` with sform_code 0 uses the *current* base's qform; `base2scan` fallback uses the *current* scan's/base's qforms (pass `cur_base_qform`/`cur_scan_qform`) | core/xforms.py |
| `cbiReadNiftiHeader`'s `is_analyze` is `[]` (never true), so qform44/sform44 are always computed | io/nifti.py |
| `cbiCreateNiftiHeader` sets `qform_code` (not `sform_code`) to 1 when an sform exists with sform_code 0 | io/nifti.py |
| `cbiWriteNifti` integer conversion: slope = max/MAXINT (in the data's integer class for integer data), round half away from zero, saturate | io/nifti.py |
| `isscan` rejects scans with any unknown field; `isroi`/`isbase`/`isview` delete unknown fields | core/validate.py |
| unknown colour names in `color2RGB` give white | core/mlrutil.py |
| every selected overlay uses the first overlay's alpha; no ROI highlight with several ROIs selected | (Phase 2/4) |

## Unavoidable

| difference | why |
|---|---|
| graphics handles stored in files (`base.h`, `base.hROI`, ...) are written back as `[]` | they are MATLAB objects; MATLAB treats stale handles as empty |
| function handles and sparse matrices inside session files are written back as `[]` (counted and reported) | not used by mrTools session files in practice |
| MAT v7.3 (HDF5) files cannot be read yet | needs h5py; MATLAB only uses v7.3 for variables > 2 GB |
| `.mat` files written by Python store integer-valued doubles as doubles (MATLAB compresses them to small integer types on disk) | the MATLAB class is identical (double); files are compressed anyway |
| NaNs are written with MATLAB's bit pattern (sign bit set) | makes re-written NIfTI files byte-identical |
