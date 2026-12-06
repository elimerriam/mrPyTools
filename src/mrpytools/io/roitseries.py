"""loadROITSeries (mrLoadRet/File/loadROITSeries.m, Justin Gardner, 2007): the time series of
every voxel of one or more ROIs in one or more scans, with all of MATLAB's options -- the ROI
given by name, file, number or struct, several ROIs and scans at once, loadType 'block' / 'vox' /
'none', keepNAN, matchScanNum / matchGroupNum (getROICoordinatesMatching), straightXform -- and
its option syntax (getArgs: core/getargs.py).

The help is :func:`load_roi_tseries`'s docstring (``help(load_roi_tseries)``, or call it with no
arguments, as MATLAB's ``loadROITSeries`` prints its help). ``loadROITSeries`` is the same
function under MATLAB's name. API only: mrLoadRet has no menu item for it (the interrogators,
mlrExportForAnalysis and projectOutMeanVector call it; io/tseries.py keeps a
``load_roi_tseries`` that hands over to this one for them).

The deviations from MATLAB -- crashes fixed, data errors fixed by default with ``matlab=True``
reproducing MATLAB, the user's two decisions of 2026-12-05 (the view's ROIs are never changed;
matched voxels outside the target scan get NaN time series) -- are listed in the help's last
sections and in docs/differences.md, "loadROITSeries".
"""

from __future__ import annotations

import inspect
import os
import time
from dataclasses import dataclass
from fnmatch import fnmatch

import numpy as np

from ..core.getargs import get_args
from ..core.mlr import mlr
from ..core.mlrutil import disppercent_time, fix_bad_chars, get_last_dir, mr_str2num
from ..core.roi_coords import get_roi_coordinates, get_roi_coordinates_matching
from ..core.view import View, new_view, view_get, view_set
from ..io.matfile import MatStruct, MatStructArray, as_list, is_empty, loadmat
from ..mlab import mlength, num2str, sprintf_i
from .tseries import load_tseries

__all__ = ["load_roi_tseries", "loadROITSeries", "UNSET", "OUTPUT_FIELDS", "LOAD_TYPES",
           "VALID_VARS"]


class _Marker:
    def __init__(self, name):
        self._name = name

    def __repr__(self):
        return self._name


#: the view left out (MATLAB's nargin < 1: with no argument at all the help is printed)
UNSET = _Marker("UNSET")

#: the fields loadROITSeries adds to each ROI struct, in its order (scan2roi only without
#: matchScanNum)
OUTPUT_FIELDS = ("scanNum", "groupNum", "scanCoords", "scan2roi", "n", "tSeries", "concatInfo",
                 "framePeriod", "nFrames")

#: the values of loadType (compared with strcmp: the case matters)
LOAD_TYPES = ("block", "vox", "none")

#: loadROITSeries.m:97's getArgs list: the options and their defaults
VALID_VARS = ["loadType=block", "keepNAN", False, "matchScanNum=[]", "matchGroupNum=[]",
              "straightXform=0"]

#: the Python keywords of the options
_KEYWORDS = {"load_type": "loadType", "keep_nan": "keepNAN", "match_scan_num": "matchScanNum",
             "match_group_num": "matchGroupNum", "straight_xform": "straightXform"}

#: the variables of MATLAB's loadROITSeries that an unknown option of that name changes there
#: (getArgs assigns it in loadROITSeries' workspace: loadROITSeries.m:97), with how the same is
#: given here -- the port-only line after getArgs' 'Unknown argument' (the others it may name,
#: roinum, scanNum, x, ..., are set again before MATLAB uses them)
_VARIABLE_HINTS = {
    "view": "give the view as the first argument",
    "roiname": "give the ROIs as the second argument",
    "scanList": "give the scans as the third argument",
    "groupNum": "give the group as the fourth argument",
    "groupName": "the group's name is that of the fourth argument",
    "roidir": "give an ROI file by its path",
    "rois": "the ROIs are what the call returns",
    "roi": "give ROI structs in the second argument",
}

_UNREADABLE = _Marker("UNREADABLE")


def _unknown_note(name):
    """The port's line after getArgs' '(loadROITSeries) Unknown argument <name>' for a name of
    one of MATLAB's loadROITSeries variables (``_VARIABLE_HINTS``), else None."""
    hint = _VARIABLE_HINTS.get(fix_bad_chars(name))
    if hint is None:
        return None
    return (f"(loadROITSeries) {name} is a variable of MATLAB's loadROITSeries, which getArgs "
            f"sets all the same (MATLAB's call changes); ignored here: {hint}")


def _check_keywords(kwargs):
    """A keyword that is neither an option's snake_case name (a parameter) nor MATLAB's name of
    one in any capitalization raises TypeError (MATLAB's names go to getArgs, another
    capitalization with its 'Mis-capitalized argument' line)."""
    known = {n.lower() for n in _KEYWORDS.values()}
    unknown = [k for k in kwargs if k.lower() not in known]
    if unknown:
        raise TypeError(
            f"(loadROITSeries) unknown keyword argument(s): {', '.join(unknown)} -- the options "
            f"are {', '.join(_KEYWORDS)} (or MATLAB's names {', '.join(_KEYWORDS.values())}) "
            "and matlab; the view, the ROIs, the scans and the group are the arguments v, "
            "roiname, scan_list and group_num")


def load_roi_tseries(v=UNSET, roiname=None, scan_list=None, group_num=None, *args,
                     load_type=None, keep_nan=None, match_scan_num=None, match_group_num=None,
                     straight_xform=None, matlab=False, **kwargs):
    """rois = load_roi_tseries(v, roiname, scan_list, group_num, *options, **keywords)

    The time series of every voxel of one or more ROIs in one or more scans: the port of
    mrTools' loadROITSeries (mrLoadRet/File/loadROITSeries.m, Justin Gardner, 03/22/07).

        MATLAB:  rois = loadROITSeries(view, <roiname>, <scanList>, <groupNum>, <varargin>)
        Python:  rois = load_roi_tseries(v, roiname=None, scan_list=None, group_num=None,
                                         *options, load_type='block', keep_nan=False,
                                         match_scan_num=None, match_group_num=None,
                                         straight_xform=False, matlab=False)

    ``loadROITSeries`` is the same function under MATLAB's name (``from mrpytools.io.roitseries
    import loadROITSeries``). Arguments are MATLAB's, in MATLAB's order, with MATLAB's 1-based
    scan, group and ROI numbers; ``None`` is MATLAB's ``[]`` (the default); options can be given
    as MATLAB's strings (``'loadType=none'``, ``'keepNAN', True``) or as Python keywords
    (``load_type='none'``, ``keep_nan=True``), or both. Called with no argument at all, the
    function prints this help and returns ``[]`` (MATLAB: ``help loadROITSeries``).

    Quick start
    -----------
    ::

        from mrpytools.core.mlr import open_session
        from mrpytools.core.ui import configure_logging
        from mrpytools.core.view import new_view
        from mrpytools.io.roitseries import load_roi_tseries

        configure_logging(log_file=None)     # show the messages (below) in the terminal
        open_session("~/data/s001720171026")
        v = new_view()
        roi = load_roi_tseries(v, "lV1", 1, "Raw")
        roi.tSeries        # n x frames: one row per voxel, every frame of the file
        roi.scanCoords     # 3 x n: each voxel's x, y, z in the scan (1-based)
        roi.n              # the number of voxels

    Arguments
    ---------
    v
        The view: a :class:`~mrpytools.core.view.View` of the open session (``new_view()``).
        ``None`` (MATLAB's ``[]``): a new view is made (newView: the session in the current
        folder is opened if none is open; the new view stays in the session, as MATLAB's).
        Anything that is not a live view -- a deleted view, a view number, a struct --:
        ``(loadROITSeries) Passed in view is not valid`` and ``[]`` is returned (MATLAB's
        ``{}``).

    roiname
        Which ROIs. One of the forms below, or a list (or tuple) mixing them -- MATLAB's cell
        array; the ROIs come back in the order of the list, each ROI with all its scans before
        the next ROI.

        * **The name of an ROI loaded in the view**, ``'lV1'``: that ROI as the view holds it.
          A path whose last part is the name of a loaded ROI (``'/data/s2/ROIs/lV1'``) is the
          file ``<path>.mat`` when it exists -- looked for as below: as given, then in the ROI
          directory --, else the loaded ROI (MATLAB fails on any such path: see "Differences
          from MATLAB"). A one-character name (``'a'``) is not looked up among the loaded ROIs
          but as a file: MATLAB's viewGet roiNum takes it as its character code ('a' is ROI 97),
          kept.
        * **An ROI file**, by its name with or without ``.mat`` (``'rV1'``, ``'rV1.mat'``), a
          relative path or a full path (a text or a ``pathlib.Path``). The file ``<name>.mat`` is
          looked for **in the current folder first** (``os.getcwd()``: a file there wins over the
          session's), then in the view's ROI directory (``view_get(v, 'roiDir')``, the session's
          ``ROIs`` folder) -- a relative path is taken relative to each. A name with another
          extension, ``'V1.5'``, is looked for as ``V1.5.mat`` (MATLAB's stripext takes any
          extension off: see "Differences from MATLAB"). **Every variable of the file is an
          ROI**, in the file's order: a file saved with two ROI variables gives two ROIs, a
          variable holding a struct array each of its ROIs. Each ROI is the struct as stored in
          the file -- its own ``name`` field, which can differ from the variable's name (loadROI
          renames it after the variable; loadROITSeries does not) --, not added to the view. Not
          found: ``(loadROITSeries) Could not find roi <ROI directory>/<name>`` and the ``.mat``
          files of the ROI directory are listed (MATLAB's ``dir``); the entry gives nothing and
          the next one is read.
        * **A number**, ``2``: the view's ROI of that number (1-based, the order of the ROI
          menu). Out of range -- or not a whole number --: ``(loadROITSeries) No ROI number 7
          (number of ROIs = 5)`` and nothing for that entry. A numpy vector of numbers,
          ``np.array([1, 3])``, is several numbers (MATLAB: an error; a Python list is
          MATLAB's cell, ``[1, 3]`` works in both). True is no ROI number (MATLAB fails on it).
        * **An ROI struct** (a :class:`~mrpytools.io.matfile.MatStruct` with at least
          ``name``, ``voxelSize`` and ``xform`` -- isroi's required fields --: what
          ``view_get(v, 'roi', n)``, ``matfile.loadmat`` of an ROI file or a previous result of
          this function gives): that struct, used as it is -- it is not added to the view. One
          without ``coords`` has no voxels: ``n = 0``, no message. A struct that is no ROI
          gives ``(getROICoordinates) Invalid ROI passed in`` and an entry with ``n = 0``. A
          struct array (MatStructArray, such as the view's ``v.s.ROIs``) is each of its ROIs.
        * **None, '' or []** (MATLAB's ``[]``, or the argument left out): a file dialog,
          'Choose one or more ROIs', opened in the ROI directory (the current folder when that
          does not exist), several files selectable (``*.mat``); each file chosen is read as an
          ROI file above. Cancel returns ``[]``. A script without a GUI has no dialog: the
          call returns ``[]`` -- give ``roiname``.

        An entry of the list that is none of these (None, True, a nested list) is skipped with
        ``(loadROITSeries) Entry <k> of the ROI list is no ROI name, number or struct:
        ignored``. An ROI named with one character, however it is given, is read with its own
        voxels (MATLAB reads the current ROI's: see "Differences from MATLAB").

    scan_list
        The scans, 1-based numbers in ``group_num``: one number or several (``[1, 2, 3]``,
        ``np.array([1, 2])``); each ROI is loaded in each scan in this order. Default (None or
        ``[]``): the view's current scan -- read **before** the view changes to ``group_num``,
        so it is the current scan of the group that was current (MATLAB's order; it may be no
        scan of ``group_num``). A number that is no scan of the group raises ValueError before
        anything is read (MATLAB fails, after loading the other scans). True and False are 1
        and 0, as in MATLAB (here and for ``group_num``, matchScanNum and matchGroupNum).

    group_num
        The group: its number (1-based) or its name, ``'Raw'``, ``'MotionComp'``. Default (None
        or ``[]``): the view's current group. **The view's current group changes to this
        group** and stays so after the call (MATLAB's viewSet currentGroup; in the GUI the
        window shows the new group). Each ROI's ``groupNum`` field holds the argument as given:
        the number (True as 1.0), or the name when a name was given (mlrExportForAnalysis
        passes the name). An unknown group raises ValueError before anything changes.

    Options
    -------
    Each option in MATLAB's form, as one of the ``*options`` strings after ``group_num``, or as
    a Python keyword (snake_case, or MATLAB's own name: ``loadType='vox'``, ``keepNAN=True``).
    Python keywords are taken after the strings; any other keyword raises TypeError (an option
    string that is no option is getArgs' 'Unknown argument', below). An option that MATLAB
    does not use in a call is not read either -- any value passes, as in MATLAB: keepNAN with
    loadType 'none', straightXform with matchScanNum, matchGroupNum without it.

    ``'loadType=block'`` / ``load_type='block'`` (default ``'block'``)
        How the time series are read from the scan's file. ``'block'``: the block of the image
        that holds every voxel of the ROI (its bounding box, all frames) is read at once and
        each voxel's series picked out of it -- fast, but the whole box is in memory
        (box voxels x frames x 4 or 8 bytes). ``'vox'``: each voxel's series is read on its own
        -- slow for large ROIs, little memory. Both give the same values (tested). ``'none'``:
        the coordinates only, no time series read (no ``tSeries`` field). Exactly one of these
        three texts (MATLAB compares with strcmp: ``'Block'`` is no load type): any other
        value raises ValueError before anything is read.
    ``'keepNAN', True`` / ``'keepNAN=1'`` / ``keep_nan=True`` (default False)
        Voxels whose time series hold a NaN in any frame -- typically a voxel at the edge of
        the scan that motion compensation filled with NaN -- are **removed** from ``tSeries``,
        ``scanCoords`` and ``n``, with the message ``Deleted ...`` (below). With keepNAN true
        they are kept (rows with NaN), with the message ``... has k/n (p%) voxels with NaNs in
        timeseries``. Not used, and not read, with loadType 'none'.
    ``'matchScanNum=1'`` / ``match_scan_num=1`` (default None: no matching)
        The voxels of each ROI are taken in this scan of ``matchGroupNum`` -- not in the
        target scan -- and each is mapped to its nearest voxel of the target scan
        (getROICoordinatesMatching: ``round(scan2scan * [x; y; z; 1])``), so that the ROI has
        exactly the same voxels, one for one, in every scan it is loaded in: what a classifier
        trained on one session and tested on another needs. ``scanCoords`` then has **4
        rows** (the homogeneous row of ones kept), one column per voxel of the ROI in the
        match scan, in that scan's order, **not unique** (two match voxels can map to one
        target voxel: both are kept) and **not checked** against the target scan: voxels that
        map outside it get NaN time series, with a message (below; MATLAB fails, or in one case
        reads the wrong voxels: see "Differences from MATLAB") -- they are then removed as NaN
        voxels unless keepNAN keeps them (the match one for one preserved). ``straightXform``
        is not used (getROICoordinatesMatching computes the match scan's voxels with
        getROICoordinates' default) and there is **no scan2roi field**. A number that is no
        scan of the match group gives every ROI ``n = 0``, with ``(getRoiCoordinates) No xform
        available`` (MATLAB's behaviour); 0, a fraction or several numbers raise ValueError
        (MATLAB fails on them -- on 0 only when a base is loaded: "Differences from MATLAB").
    ``'matchGroupNum=2'`` / ``match_group_num=2`` or ``'MotionComp'`` (default: ``group_num``)
        The group of matchScanNum: a number or a name; a text that names no group is read as a
        number (``'matchGroupNum', '2'`` is group 2). Without matchScanNum it does nothing and
        is not read. A group that does not exist raises ValueError (MATLAB fails: "Differences
        from MATLAB").
    ``'straightXform=1'`` / ``straight_xform=True`` (default False)
        How the ROI's voxels are put into the scan (getROICoordinates). Default: xformROIcoords
        supersamples each ROI voxel (per dimension 4 x the ratio of the voxel sizes rounded up,
        made odd: 5 samples for equal sizes) and keeps the scan voxels the samples fall in most,
        as many as keep the ROI's volume -- what the display and the analyses use. With
        straightXform each ROI voxel's centre is transformed and rounded, ``round(inv(scan2roi)
        * coords)`` -- one scan voxel per ROI voxel (pRF uses this). The two give the same
        voxels when the ROI is in the scan's own voxel grid (the same voxel size, the identity
        between them); otherwise they differ -- most when the ROI's voxels are larger than the
        scan's: the straight transform then takes one scan voxel per ROI voxel and leaves
        holes, where the supersampling fills the ROI's volume; with smaller ROI voxels it keeps
        every scan voxel that holds an ROI voxel's centre (more than the volume needs); shifted
        or oblique grids differ at the edges. Not used, and not read, with matchScanNum.

    How the strings are read (MATLAB's getArgs, core/getargs.py): ``'name=value'`` -- the value
    is a number when it reads as one (``'keepNAN=1'``, ``'matchScanNum=[2]'``), MATLAB's eval
    of the text when it starts with a quote (``"loadType='vox'"`` gives the text vox; a quote
    not closed raises ValueError), the text otherwise (``'loadType=vox'``), ``[]`` for
    ``'name='``, ``'name=[]'`` and ``'name={}'`` (the default then); a name followed by any
    value that is not a text holding ``=`` (``'keepNAN', True``, ``'loadType', 'vox'``); a name
    alone at the end, or before a ``'name=value'`` string, is 1 (``'keepNAN'``). An option given
    twice takes the last value, but whether the default applies is decided by the first
    (``'loadType=[]', 'loadType=vox'`` gives 'block'), with ``(loadROITSeries) Warning:
    Variable 'loadType' has been set 2 times``. A name that differs from an option only in case
    is corrected: ``(loadROITSeries) Mis-capitalized argument keepnan changed to keepNAN``; any
    other name: ``(loadROITSeries) Unknown argument foo``, ignored -- for a name of one of
    MATLAB's loadROITSeries variables (``'scanList=[1 2]'``, ``'groupNum=2'``, ``'roidir=...'``,
    which MATLAB's getArgs sets all the same, changing MATLAB's call) followed by a line saying
    how to give it here (port only); an argument that is no text and not a value:
    ``(getArgs:loadROITSeries) Argument 1 is not a variable name``. These messages come after
    the ROI dialog, where MATLAB prints them. A text value of keepNAN, straightXform,
    matchScanNum or matchGroupNum given as the value of a bare name (``'keepNAN', 'false'``,
    ``'straightXform', '0'``, ``keep_nan='false'``, and ``'keepNAN=false'``, where getArgs
    leaves the text 'false') is read as the text after '=' is read -- a number, ``true`` /
    ``false``, ``[]`` -- (matchGroupNum: a group's name first); a text that cannot be read
    raises ValueError. MATLAB takes any such text as it is (see "Differences from MATLAB").

    ``matlab=True`` (port only, default False) reproduces MATLAB where the port fixes one of
    its data errors (see "Differences from MATLAB"); the crash fixes and the user's two
    decisions stay.

    Returns
    -------
    One ROI struct (a MatStruct) when the call gives one ROI in one scan; a list of them when it
    gives several (ROI by ROI, each in every scan); ``[]`` when it gives none (MATLAB's ``{}``).
    Each struct is a copy of the ROI's struct as it came (the view's ROI, the file's variable,
    the struct passed -- with its fields in their order, not normalized by isroi: editing it,
    or its arrays, never changes the view's ROI or the struct passed, as in MATLAB), followed
    by, in this order:

    ``scanNum``
        the scan (a float).
    ``groupNum``
        ``group_num`` as given (a float, or the group's name), or the current group's number.
    ``scanCoords``
        the ROI's voxels in the scan, 1-based: a 3 x n float array, unique and sorted by x,
        then y, then z, only voxels inside the scan (getROICoordinates); with matchScanNum a 4 x
        n array as described there. ``None`` when the ROI has no coordinates or no transform; a
        3 x 0 array when none of its voxels is inside the scan. Voxels removed for NaNs are
        removed here too, so column i is the voxel of ``tSeries`` row i (3 x 0, or 4 x 0, when
        every voxel was removed).
    ``scan2roi``
        the 4 x 4 transform from the scan's voxels to the ROI's (viewGet scan2roi, the ROI's
        own xform and sformCode against the scan's); None when there is none. **Not set with
        matchScanNum.**
    ``n``
        the number of voxels (a float), after removing NaN voxels; 0 when the ROI has no voxel
        in the scan, or when every voxel was removed.
    ``tSeries``
        n x frames: row i is voxel i's time series over **every frame of the file**
        (totalFrames: junk frames included -- ``nFrames`` and the scan's junkFrames tell which
        to drop). Float64 (double) with loadType 'block', whatever the defaultPrecision
        preference (MATLAB fills ``nan(n, frames)``); with 'vox' the class loadTSeries reads
        (defaultPrecision: double, or float32 for 'single'). ``None`` (MATLAB's ``[]``) when the
        ROI has no voxel in the scan (``scanCoords`` None or 3 x 0); 0 x frames when every voxel
        was removed for NaNs (as MATLAB). **No tSeries field with loadType 'none'** (unless the
        ROI has no voxel in the scan: then None).
    ``concatInfo``
        the scan's concatInfo (viewGet: a struct for a concatenation, else None).
    ``framePeriod``
        the scan's frame period in seconds.
    ``nFrames``
        the scan's number of frames without the junk frames.

    Messages
    --------
    Printed with ``mlr.disp`` (the log; in a script call
    ``mrpytools.core.ui.configure_logging(log_file=None)`` to see them in the terminal), as
    MATLAB prints them, in MATLAB's order:

    * ``(loadROITSeries) Loading tSeries for lV1 from Raw: 1: took 0 secs 52 ms`` -- for each
      ROI and scan with voxels (also for loadType 'none'), after the reading (MATLAB's
      disppercent shows a percentage while it reads, then this line: 'took 2 min 5 secs 3
      ms' past a minute). This is mgl's disppercent (mgl/utils, first on a lab's path: it
      prints '<message>: ', then the percentage in place with ``tput sc`` / ``tput rc``);
      mrTools' own disppercent.m, used when mgl is not on the path, writes a space instead
      of the colon (``... Raw: 1 took 0 secs 52 ms``).
    * ``(loadROITSeries) Not loading time series (loadType=none)``
    * ``(loadROITSeries) lV1 Raw:1 has 2/180 (1.11%) voxels with NaNs in timeseries``
      (keepNAN), or ``(loadROITSeries) Deleted 2/180 (1.11%) voxels with NaNs in timeseries
      in ROI lV1 Raw:1.``
    * ``(loadROITSeries) Could not find roi <ROI directory>/xyz``, then the ROI directory's
      ``.mat`` files.
    * ``(loadROITSeries) No ROI number 7 (number of ROIs = 5)``
    * ``(getROICoordinates) Invalid ROI passed in`` (a struct that is no ROI);
      ``(getRoiCoordinates) No xform available`` (no transform to the scan: a match scan that
      does not exist).
    * ``(getROICoordinatesMatching) Matching Raw:2 ROI coordinates to Raw:1`` (matchScanNum:
      the target scan, then the match scan).
    * ``(viewGet) Could not find group: NoGroup`` -- a group name that does not exist, before
      the ValueError below (for matchGroupNum after getArgs' lines, where MATLAB prints it).
    * The option messages above (getArgs).
    * Port only: ``(loadROITSeries) 9/27 voxels of ROI rV1 matched from Raw:1 are outside
      Raw:2 (8x7x5 voxels): their time series are NaN (MATLAB stops with an error)`` -- where
      MATLAB instead reads a box of the scan's size as the whole scan: ``...: their time
      series are NaN (MATLAB gives every voxel the series of the voxel at x+1, y+0: a box of
      the scan's size is read as the whole scan)``; with loadType 'none': ``...: they stay in
      scanCoords (loadType=none)``; ``(loadROITSeries) Entry 2 of the ROI list is no ROI name,
      number or struct: ignored``; ``(loadROITSeries) Variable x of <file> is no ROI struct:
      ignored``; ``(loadROITSeries) Could not read <file>: <reason>``; after getArgs'
      ``(loadROITSeries) Unknown argument scanList``: ``(loadROITSeries) scanList is a variable
      of MATLAB's loadROITSeries, which getArgs sets all the same (MATLAB's call changes);
      ignored here: give the scans as the third argument``.

    Raised before anything is read or changed (ValueError, the message naming the value): a
    group that does not exist, a scan that is not in the group, an unknown loadType, an option
    text that cannot be read, a matchScanNum of 0, a fraction or several numbers, a
    matchGroupNum that does not exist -- each option only where MATLAB uses it (keepNAN not
    with loadType 'none', straightXform not with matchScanNum, matchGroupNum only with it).
    TypeError: a Python keyword that is no option.

    Examples
    --------
    MATLAB's own examples (loadROITSeries.m's help), translated (``v = new_view()``):

    ::

        rois = load_roi_tseries(v, None, 1, 1)          # choose ROIs in a dialog (GUI only)
        # coordinates only, no time series:
        rois = load_roi_tseries(v, None, 1, 1, 'loadType=none')
        # keep the voxels whose time series hold NaNs:
        rois = load_roi_tseries(v, None, 1, 1, 'keepNAN', True)
        # the same voxels as in scan 1 of group 2 (classification):
        rois = load_roi_tseries(v, None, 1, 1, 'keepNAN', True, 'matchScanNum=1',
                                'matchGroupNum=2')
        # one scan voxel per ROI voxel, without xformROIcoords' supersampling:
        rois = load_roi_tseries(v, None, 1, 1, 'keepNAN', True, 'straightXform=1')

    More:

    ::

        roi = load_roi_tseries(v, 'lV1', 1, 'Raw')           # one ROI, one scan: a struct
        junk = int(view_get(v, 'junkFrames', 1, 'Raw'))      # (view_get: mrpytools.core.view)
        mean_ts = roi.tSeries[:, junk:junk + int(roi.nFrames)].mean(axis=0)   # its mean series
        rois = load_roi_tseries(v, ['lV1', 'rV1'], [1, 2])   # lV1 scan 1, lV1 scan 2, rV1 ...
        rois = load_roi_tseries(v, [1, 2], 3, 2)             # the view's ROIs 1 and 2
        rois = load_roi_tseries(v, 'ROIs/V1_both.mat')       # every ROI the file holds
        roi = load_roi_tseries(v, view_get(v, 'roi', 1), 1)  # a struct
        roi = load_roi_tseries(v, 'lV1', 1, 'Averages', load_type='vox', keep_nan=True)
        roi = load_roi_tseries(v, 'lV1', 2, 'Raw', match_scan_num=1)   # Raw 1's voxels in 2

    The rows of ``tSeries`` are the columns of ``scanCoords``: voxel i is
    ``scanCoords[:3, i]`` (x, y, z, 1-based). To compare scans voxel for voxel, use
    matchScanNum (with keepNAN, so that no voxel is removed in one scan only).

    Notes
    -----
    * **block or vox**: the same numbers. 'block' reads the ROI's bounding box once -- the
      default and the fastest; a large or scattered ROI (both hemispheres) makes a large box:
      'vox' then needs little memory but reads each voxel separately (slow).
    * **NaN voxels**: removed by default (keepNAN keeps them). With several scans the voxels
      removed can differ from scan to scan, so ``n`` and ``scanCoords`` can differ too.
    * **The current group**: the view's current group becomes ``group_num`` (also when the
      dialog is cancelled), as in MATLAB; the default scan is read before that.
    * **The view's ROIs are never changed.** MATLAB's getROICoordinates installs each ROI
      struct it is handed in the view (viewSet newROI, replacing a loaded ROI of the same
      name) and writes that view into MLR.views from loadROITSeries' own stale copy: after a
      MATLAB call the last ROI read from a file is in the view's ROI menu (the earlier ones
      lost again), and a struct passed with the name of a loaded ROI has replaced that ROI.
      Here nothing is added or replaced (the user's decision of 2026-12-05).
    * MATLAB's ``matchgroupNum = groupNum`` (loadROITSeries.m:104, a misspelt variable) has no
      effect: getROICoordinatesMatching takes ``groupNum`` for an empty matchGroupNum itself.
    * The ROI's struct is not normalized (isroi): an ROI file saved by an old mrTools may lack
      fields the view's ROIs have; the coordinates are computed from a normalized copy.

    Differences from MATLAB
    -----------------------
    Fixed (MATLAB fails with an error): a path whose last part names a loaded ROI (MATLAB looks
    the whole path up as a name: here the file ``<path>.mat`` when it exists, else the loaded
    ROI); a numpy vector of ROI numbers, a fraction or NaN as an ROI number; an entry that is
    no name, number or struct; a struct array, passed or a variable of an ROI file (here each
    of its ROIs); a file variable that is no struct (skipped with a message) or a file that
    cannot be read; a struct without a name; Cancel in the dialog; an unknown loadType (MATLAB
    prints 'Not loading time series (loadType=Block)', then fails); a group or a scan that does
    not exist (also the default scan when it is no scan of ``group_num``); a matchScanNum that
    is a fraction, several numbers or 0 -- for scan 0 MATLAB computes the match voxels in the
    current base's coordinates and fails on scan2scan's [] when a base is loaded, and gives
    every ROI ``n = 0`` in a view without bases; a matchGroupNum that does not exist -- a number
    past the groups (viewGet nscans' index), an unknown name, also a text such as ``'2'`` that
    names no group: MATLAB prints '(viewGet) Could not find group: Nope' and
    '(viewGet:getScanAndGroup) Unknown group: Nope' (twice) and fails in viewGet scanVoxelSize
    (``MLR.groups([])``) -- or, when matchScanNum is no scan of ``group_num``, gives every ROI
    ``n = 0`` after those lines; here such a text is read as a number ('2' is group 2) and an
    unknown name is refused, also with ``matlab=True``; **matched voxels outside the target
    scan** (MATLAB's loadTSeries fails -- except in 'block' when their box has exactly the
    scan's size, shifted in x or y: cbiReadNifti then reads the whole scan, the shift is lost
    and every voxel silently gets the series of a neighbour; here NaN rows and a message, also
    with ``matlab=True`` -- the user's decision of 2026-12-05); an option value that MATLAB's
    eval cannot read.

    Fixed, ``matlab=True`` reproduces MATLAB:

    * **Several struct entries**: MATLAB's struct branch adds the struct to the variable that
      holds the previous entry's ROIs (its number branch clears it, its file branch replaces
      it), so a struct after any other entry returns the ROIs of the entries before it again:
      ``{s1, s2}`` gives s1, s1, s2; ``{'lV1', s2}`` lV1, lV1, s2; ``{'file_with_a_and_b', s1}``
      a, b, a, b, s1. Here each entry gives its own ROIs.
    * **A struct that already holds loadROITSeries' fields** (a previous result passed back
      in): MATLAB overwrites them one by one, so with loadType 'none' the old tSeries stays
      (from the other scan), 'vox' writes the new rows into the old array (old rows past the
      new n survive; a different number of frames is an error), and with matchScanNum the old
      scan2roi stays. Here those fields are taken off first: the result describes this call.
    * **An ROI named with one character** (``'a'``), however it is given: getROICoordinates
      installs the ROI struct it is handed and looks its number up by name, and viewGet roiNum
      takes a one-character name as its character code (97: an ROI only in a view holding 97
      ROIs), so its [] falls back to the view's current ROI: MATLAB reads the *current ROI's*
      voxels under the name 'a' (in the GUI), or none -- ``n = 0``, no message -- when there is
      no current ROI, as in a script's view. Here the ROI's own voxels; ``matlab=True`` reads
      MATLAB's (with several ROIs selected, the first: MATLAB reads its voxels, then fails).
    * **A name with another extension** (``'V1.5'``): MATLAB's stripext takes any extension
      off. With ``V1.mat`` in the current folder MATLAB keeps 'V1.5', and its load('V1.5')
      fails (unless a file of that very name exists); otherwise it pastes the ROI directory on,
      ``<ROI directory>/V1``, and loads ``V1.mat`` from there -- another ROI, without a
      message --, or says 'Could not find roi <ROI directory>/V1'. Here the file is
      ``V1.5.mat``; ``matlab=True`` looks the file up as MATLAB does (a load that fails gives
      the port's 'Could not read' line).
    * **Text values of keepNAN, straightXform, matchScanNum**: ``'keepNAN', 'false'`` and
      ``'keepNAN=false'`` give MATLAB the text 'false', which its ``if keepNAN`` takes as true
      (any non-empty text): the NaN voxels are kept; ``'0'`` for straightXform is likewise
      true (the straight transform); a text matchScanNum is used by its character codes
      (``'1'`` is scan 49: every ROI empty). Here the texts are read as numbers / true /
      false; with ``matlab=True`` keepNAN's and straightXform's texts are true and a
      one-character matchScanNum is its character code. (A text matchGroupNum: above.)

    Also: an unknown option is ignored -- MATLAB's getArgs still assigns it in loadROITSeries'
    workspace, so ``'scanList=[1 2]'``, ``'groupNum=2'`` or ``'roidir=...'`` change MATLAB's
    call although reported as unknown (here a line after getArgs' says how to give it); an
    option that MATLAB does not use in the call is not read, so any value passes, as in MATLAB
    (keepNAN with loadType 'none', straightXform with matchScanNum, matchGroupNum without it);
    a Python keyword that is no option raises TypeError; the progress line is printed once,
    when the reading is done; the ROI directory's listing is one line per row of names
    (MATLAB's ``dir`` layout may differ). Kept as MATLAB: everything else -- the default scan
    read before the group changes, the current group changed, a file in the current folder
    before the ROI directory, a one-character name given as text looked for as a file, the
    ROI's own name and fields, the matching coordinates (4 rows, duplicates, no scan2roi,
    straightXform ignored), the empty entries (``n = 0``, ``tSeries`` None, also for 'none'),
    the frames and classes of ``tSeries``, getArgs' rules, a match scan out of range giving
    empty ROIs, True and False as 1 and 0 (for the group, the scans and matchScanNum).

    See also
    --------
    load_tseries (io/tseries.py: loadTSeries), tseries_roi (analysis/signalproc.py: tseriesROI,
    the percent-signal time series of every voxel), get_roi_coordinates and
    get_roi_coordinates_matching (core/roi_coords.py: getROICoordinates,
    getROICoordinatesMatching), core/getargs.py (getArgs), docs/differences.md
    ("loadROITSeries").
    """
    _check_keywords(kwargs)
    explicit = {_KEYWORDS[k]: x for k, x in (
        ("load_type", load_type), ("keep_nan", keep_nan), ("match_scan_num", match_scan_num),
        ("match_group_num", match_group_num), ("straight_xform", straight_xform))}
    if v is UNSET and roiname is None and scan_list is None and group_num is None \
            and not args and all(x is None for x in explicit.values()) and not kwargs:
        print(inspect.getdoc(load_roi_tseries))          # (MATLAB: help loadROITSeries)
        return []
    if v is UNSET or v is None or (not isinstance(v, View) and is_empty(v)):
        v = new_view()                                    # (ieNotDefined('view'))
    if not _valid_view(v):
        mlr.disp("(loadROITSeries) Passed in view is not valid")
        return []
    roidir = view_get(v, "roiDir")

    # the group and the scans (the default scan before the group changes)
    if _not_defined(group_num):
        group_num = view_get(v, "currentGroup")
    g = _group_number(v, group_num, "groupNum")
    group_name = view_get(v, "groupName", g)
    defaulted = _not_defined(scan_list)
    if defaulted:
        scan_list = view_get(v, "currentScan")
    scans = _scan_numbers(scan_list)

    # the options (getArgs; its messages printed where MATLAB prints them, after the dialog)
    held = []
    try:
        ctx = _read_options(v, args, explicit, kwargs, held.append, matlab)
        _check_scans(v, scans, g, group_name, defaulted)
    except Exception:
        _flush(held)
        raise
    ctx.g, ctx.group_name, ctx.matlab = g, group_name, matlab
    ctx.group_value = group_num if isinstance(group_num, str) else \
        float(np.ravel(np.asarray(group_num, dtype=float))[0])

    view_set(v, "currentGroup", g)

    if roiname is None or (not isinstance(roiname, MatStruct) and is_empty(roiname)):
        roiname = _choose_rois(v)
        if roiname is None:                               # (Cancel: MATLAB fails)
            _flush(held)
            return []
    entries = _cell_array(roiname)
    _flush(held)

    rois = []
    # MATLAB's variable roi -- fieldname -> (struct, the file it came from) --, which its file
    # branch replaces (load), its number branch clears, and its struct branch adds to: with
    # matlab=True a struct entry returns the ROIs of the entries before it again
    roi_vars = {}
    nrois = int(view_get(v, "numberOfROIs") or 0)
    for k, entry in enumerate(entries, 1):
        found = _resolve(v, entry, k, roidir, nrois, matlab)
        if found is None:
            continue
        # (a struct array: each of its structs an entry of its own -- port: MATLAB fails)
        items = [("struct", s) for s in found[1]] if found[0] == "structs" else [found]
        for item in items:
            kind, value = item[0], item[1]
            if kind == "file":
                roi_vars = {name: (x, item[2]) for name, x in value.items()}
            elif kind == "number":
                this = view_get(v, "roi", value)
                roi_vars = {fix_bad_chars(_text(this.get("name"))): (this, None)}
            else:
                if not matlab:
                    roi_vars = {}
                name = value.get("name")
                roi_vars[fix_bad_chars(name) if isinstance(name, str) else ""] = (value, None)
            for var_name, (src, path) in list(roi_vars.items()):
                # a file variable holding a struct array: each of its structs (port: MATLAB
                # fails, as for any variable that is no 1x1 struct: rois{end}.scanNum = ...)
                structs = as_list(src) if isinstance(src, MatStructArray) else [src]
                if not structs or not all(isinstance(s, MatStruct) for s in structs):
                    mlr.disp(f"(loadROITSeries) Variable {var_name} of {path} is no ROI struct: "
                             "ignored")
                    continue
                for s in structs:
                    for scan in scans:
                        rois.append(_load_one(v, s, scan, ctx))

    for r in rois:
        s = int(r.scanNum)
        r.concatInfo = view_get(v, "concatInfo", s, g)
        r.framePeriod = view_get(v, "framePeriod", s, g)
        r.nFrames = view_get(v, "nFrames", s, g)
    if len(rois) == 1:
        return rois[0]
    return rois


#: MATLAB's name
loadROITSeries = load_roi_tseries


# ==============================================================================================
# the arguments
# ==============================================================================================
@dataclass
class _Context:
    load_type: str = "block"
    keep_nan: bool = False
    straight: bool = False
    match_scan: int | None = None
    match_group: int | None = None
    g: int = 1
    group_name: str = ""
    group_value: object = None
    matlab: bool = False


def _not_defined(x) -> bool:
    """MATLAB's ieNotDefined: missing or empty."""
    return x is None or is_empty(x)


def _valid_view(v) -> bool:
    """isview: a View that is one of the session's live views."""
    if not isinstance(v, View):
        return False
    try:
        n = int(float(np.ravel(np.asarray(v.s.viewNum, dtype=float))[0]))
    except Exception:  # noqa: BLE001  (no viewNum: not a view)
        return False
    return 1 <= n <= len(mlr.views) and mlr.views[n - 1] is v


def _shown(x) -> str:
    """A value as the messages show it: a text quoted, [] for empty, numbers as num2str."""
    if isinstance(x, str):
        return f"'{x}'"
    if x is None or is_empty(x):
        return "[]"
    try:
        a = np.asarray(x, dtype=float)
    except (TypeError, ValueError):
        return repr(x)
    return num2str(a) if a.size == 1 else "[" + num2str(a) + "]"


def _text(x) -> str:
    return x if isinstance(x, str) else ("" if x is None else str(x))


def _int_value(x):
    """A scalar's whole-number value, or None (several values, a fraction, NaN, no number).
    True and False are 1 and 0, as MATLAB indexes with them (MLR.groups(true) is group 1)."""
    if isinstance(x, str) or x is None:
        return None
    try:
        a = np.asarray(x, dtype=float)
    except (TypeError, ValueError):
        return None
    if a.size != 1:
        return None
    f = float(a.ravel()[0])
    return int(f) if np.isfinite(f) and f == int(f) else None


def _group_names(v) -> str:
    return ", ".join(str(n) for n in (view_get(v, "groupNames") or []))


def _group_number(v, group, what) -> int:
    """A group given by number or name as its number; ValueError for one that does not exist
    (MATLAB fails: viewGet groupName's index, viewSet currentGroup's mrErrorDlg)."""
    if isinstance(group, str):
        n = view_get(v, "groupNum", group)
        if n is None:
            raise ValueError(f"(loadROITSeries) No group {group} ({what}); the groups are "
                             f"{_group_names(v)}")
        return int(n)
    n = _int_value(group)
    n_groups = int(view_get(v, "nGroups") or 0)
    if n is None or not 1 <= n <= n_groups:
        raise ValueError(f"(loadROITSeries) No group {_shown(group)} ({what}); the session has "
                         f"groups 1 to {n_groups} ({_group_names(v)})")
    return n


def _scan_numbers(scan_list) -> list:
    """scanList's numbers in MATLAB's order: ``scanList(1:length(scanList))``."""
    if isinstance(scan_list, str):
        raise ValueError(f"(loadROITSeries) scanList must be scan numbers, not the text "
                         f"'{scan_list}'")
    try:
        a = np.asarray(scan_list, dtype=float)
    except (TypeError, ValueError):
        raise ValueError(f"(loadROITSeries) scanList must be scan numbers, not {scan_list!r}") \
            from None
    flat = np.ravel(a, order="F")
    return [float(x) for x in flat[:mlength(a)]]


def _check_scans(v, scans, g, group_name, defaulted):
    """Each scan a scan of the group, before anything is read (MATLAB fails: loadTSeries, or
    viewGet concatInfo after the loading)."""
    n = int(view_get(v, "nScans", g) or 0)
    for s in scans:
        if not (np.isfinite(s) and s == int(s) and 1 <= s <= n):
            has = {0: "no scans", 1: "one scan"}.get(n, f"scans 1 to {n}")
            note = ""
            if defaulted and int(view_get(v, "currentGroup")) != g:
                note = (f" (the default scan list: the view's current scan, read in group "
                        f"{view_get(v, 'groupName')} before the view changes to group "
                        f"{group_name}, as MATLAB does)")
            raise ValueError(f"(loadROITSeries) Scan {sprintf_i(s)} is not a scan of group "
                             f"{group_name}, which has {has}{note}")


def _read_text(name, text):
    """A text value of keepNAN, straightXform, matchScanNum or matchGroupNum read as getArgs
    reads the text after '=': [] for '', '[]', '{}'; a number (mrStr2num); true / false (as
    str2num reads them); else _UNREADABLE."""
    t = text.strip()
    if t in ("", "[]", "{}"):
        return None
    num = mr_str2num(t)
    if num is not None:
        return num
    if t.lower() in ("true", "false"):
        return 1.0 if t.lower() == "true" else 0.0
    return _UNREADABLE


def _numbers(name, value):
    """A value as a float array (ValueError when it is none, or holds NaN: MATLAB's 'NaN's
    cannot be converted to logicals')."""
    try:
        a = np.asarray(value, dtype=float)
    except (TypeError, ValueError):
        raise ValueError(f"(loadROITSeries) {name}={value!r} cannot be read as a number or true / "
                         "false") from None
    if np.isnan(a).any():
        raise ValueError(f"(loadROITSeries) {name}={_shown(value)}: NaN cannot be read as true or "
                         "false")
    return a


def _flag(name, value, matlab) -> bool:
    """keepNAN: MATLAB's ``if keepNAN`` -- non-empty and every element nonzero."""
    if isinstance(value, str):
        if matlab:
            return len(value) > 0                 # MATLAB: any non-empty text is true
        read = _read_text(name, value)
        if read is _UNREADABLE:
            raise ValueError(f"(loadROITSeries) {name}='{value}' cannot be read: give true or "
                             "false (or 1 or 0)")
        value = read
    if _not_defined(value):
        return False
    return bool(np.all(_numbers(name, value) != 0))


def _straight(value, matlab) -> bool:
    """straightXform: getROICoordinates' ``if ~straightXform`` -- the straight transform unless
    the value is empty or every element is 0."""
    if isinstance(value, str):
        if matlab:
            return len(value) > 0                 # MATLAB: ~'0' is false (a character code)
        read = _read_text("straightXform", value)
        if read is _UNREADABLE:
            raise ValueError(f"(loadROITSeries) straightXform='{value}' cannot be read: give true "
                             "or false (or 1 or 0)")
        value = read
    if _not_defined(value):
        return False
    return not bool(np.all(_numbers("straightXform", value) == 0))


def _match_scan(value, matlab):
    """matchScanNum: None (no matching) or a scan number (True is 1); 0, a fraction or several
    numbers raise (MATLAB fails on them -- on 0 when a base is loaded; without a base its scan 0
    has no transform, every ROI n = 0)."""
    if isinstance(value, str):
        if matlab and len(value) == 1:
            return ord(value)                     # MATLAB: the character's code as the scan
        if not matlab:
            read = _read_text("matchScanNum", value)
            if read is _UNREADABLE:
                raise ValueError(f"(loadROITSeries) matchScanNum='{value}' cannot be read as a "
                                 "scan number")
            value = read
    if _not_defined(value):
        return None
    s = _int_value(value)
    if s is None or s == 0:
        raise ValueError(f"(loadROITSeries) matchScanNum={_shown(value)} is no scan number (give "
                         "one whole number, not 0)")
    return s


def _match_group(v, value, disp):
    """matchGroupNum: None (the group of the scans) or a group number. A text is a group's
    name, as MATLAB takes it; a text that names no group is read as a number ('2'; [] for '' or
    '[]'), else refused -- MATLAB fails on any group name it cannot find (getScanAndGroup's []
    in viewGet scanVoxelSize). The lookup's line goes to ``disp``, after getArgs' lines, where
    MATLAB prints it (getROICoordinatesMatching, in the loop)."""
    if isinstance(value, str):
        if value in [str(n) for n in (view_get(v, "groupNames") or [])]:
            return int(view_get(v, "groupNum", value))
        read = _read_text("matchGroupNum", value)
        if read is _UNREADABLE:
            disp(f"(viewGet) Could not find group: {value}")
            raise ValueError(f"(loadROITSeries) No group {value} (matchGroupNum); the groups are "
                             f"{_group_names(v)}")
        value = read
    if _not_defined(value):
        return None
    return _group_number(v, value, "matchGroupNum")


def _read_options(v, args, explicit, kwargs, disp, matlab) -> _Context:
    """getArgs(varargin, {'loadType=block','keepNAN',false,'matchScanNum=[]',
    'matchGroupNum=[]','straightXform=0'}) with the keywords after the strings; the values
    checked and read (module help, "Options") -- each only where MATLAB uses it: keepNAN not
    with loadType 'none', straightXform not with matchScanNum, matchGroupNum only with it
    (MATLAB never looks at them otherwise, so any value passes)."""
    pairs = [(name, x) for name, x in explicit.items() if x is not None] + list(kwargs.items())
    a = get_args(list(args), VALID_VARS, funname="loadROITSeries", pairs=pairs, disp=disp,
                 note_unknown=_unknown_note)
    values = a.values
    load_type = values.get("loadType")
    if not isinstance(load_type, str) or load_type not in LOAD_TYPES:
        raise ValueError(f"(loadROITSeries) Unknown loadType {_shown(load_type)}: give 'block', "
                         "'vox' or 'none'")
    c = _Context(load_type=load_type, match_scan=_match_scan(values.get("matchScanNum"), matlab))
    if load_type != "none":
        c.keep_nan = _flag("keepNAN", values.get("keepNAN"), matlab)
    if c.match_scan is None:
        c.straight = _straight(values.get("straightXform"), matlab)
    else:
        c.match_group = _match_group(v, values.get("matchGroupNum"), disp)
    return c


def _flush(held):
    for msg in held:
        mlr.disp(msg)
    held.clear()


def _choose_rois(v):
    """mlrGetPathStrDialog(roiDir, 'Choose one or more ROIs', '*.mat', 'on'): the paths chosen
    (a list), or None when cancelled."""
    start = view_get(v, "roiDir")
    start = os.path.expanduser(os.fspath(start)) if start else ""
    if not start or not os.path.isdir(start):
        start = os.getcwd()
    got = mlr.ui.get_file("Choose one or more ROIs", start_path=start, filterspec="*.mat",
                          multi_select=True)
    if got is None or (isinstance(got, (list, tuple)) and not got):
        return None
    if isinstance(got, (str, os.PathLike)):
        got = [got]
    return [os.fspath(p) for p in got]


def _cell_array(roiname) -> list:
    """cellArray(roiname): a list is MATLAB's cell array; a struct array and a numpy array of
    numbers or texts are their elements (port: MATLAB makes such an array one entry, which
    fails); anything else is one entry."""
    if isinstance(roiname, (list, tuple)):
        return list(roiname)
    if isinstance(roiname, MatStructArray):
        return as_list(roiname)
    if isinstance(roiname, np.ndarray):
        if roiname.dtype == object:
            return as_list(roiname)
        if roiname.dtype.kind in "biufU":
            return [x.item() for x in np.ravel(roiname, order="F")]
    return [roiname]


# ==============================================================================================
# each entry of roiname
# ==============================================================================================
def _fullfile(a, b) -> str:
    """MATLAB's fullfile(a, b): joined with one separator (an absolute b is not a new root)."""
    a = "" if a is None else os.fspath(a)
    if not a:
        return b
    if not b:
        return a
    return a.rstrip("/" + os.sep) + os.sep + b.lstrip("/" + os.sep)


def _stem(name) -> str:
    """The name of an ROI file without '.mat' (stripext, for that extension only: module help,
    "Differences from MATLAB")."""
    base = os.path.basename(name)
    if "." in base and base.rsplit(".", 1)[1].lower() == "mat":
        return name[:len(name) - 4]
    return name


def _stripext(name, matlab) -> str:
    """stripext as loadROITSeries uses it: by default '.mat' only (:func:`_stem`); with
    ``matlab`` MATLAB's stripext.m -- the text from the last '.' on removed, unless a file
    separator follows that '.' -- so 'V1.5' becomes 'V1'."""
    if not matlab:
        return _stem(name)
    dot = name.rfind(".")
    return name[:dot] if dot >= 0 and dot > name.rfind(os.sep) else name


def _find_roi_file(name, roidir, matlab):
    """loadROITSeries.m:115-119: ``<stripext(name)>.mat`` as given (relative to the current
    folder), else with the ROI directory pasted on, ``fullfile(roidir, stripext(name))`` (which
    the second check strips again). Returns (the name as MATLAB holds it then -- what 'Could
    not find roi' prints --, the file to read or None). The file: ``<name>.mat`` (port), or with
    ``matlab`` what MATLAB's ``load(name)`` reads -- the name itself when it has an extension,
    else ``<name>.mat``."""
    if not os.path.isfile(_stripext(name, matlab) + ".mat"):
        name = _fullfile(roidir, _stripext(name, matlab))
    if not os.path.isfile(_stripext(name, matlab) + ".mat"):
        return name, None
    if matlab:
        return name, (name if "." in os.path.basename(name) else name + ".mat")
    return name, _stem(name) + ".mat"


def _read_roi_file(path):
    """``roi = load(path)``: ('file', {variable: value}, path), or None when it cannot be read
    (its message said; MATLAB's load fails)."""
    try:
        variables = dict(loadmat(path))
    except Exception as e:  # noqa: BLE001  (MATLAB's load fails)
        mlr.disp(f"(loadROITSeries) Could not read {path}: {e}")
        return None
    return "file", variables, path


def _dir_listing(roidir):
    """MATLAB's ``dir(fullfile(roidir,'*.mat'))`` printed: the names, a row at a time."""
    folder = os.fspath(roidir) if roidir else os.getcwd()
    try:
        names = sorted(f for f in os.listdir(folder) if fnmatch(f, "*.mat"))
    except OSError:
        return
    if not names:
        return
    width = max(len(n) for n in names) + 2
    per_row = max(1, 80 // width)
    for i in range(0, len(names), per_row):
        mlr.disp("".join(n.ljust(width) for n in names[i:i + per_row]).rstrip())


def _resolve(v, entry, k, roidir, nrois, matlab=False):
    """One entry of roiname: ('file', {variable: value}, path), ('number', n), ('struct',
    struct) or ('structs', [struct, ...]) (a struct array), or None when it gives nothing (its
    message said). A pathlib.Path is a name."""
    if isinstance(entry, os.PathLike):
        entry = os.fspath(entry)
    if isinstance(entry, str):
        last = view_get(v, "roiNum", get_last_dir(entry))
        if not is_empty(last):                          # (an already loaded ROI: line 111)
            whole = view_get(v, "roiNum", entry)        # (MATLAB looks the name up whole: 112)
            if not is_empty(whole):
                return "number", int(whole)
            # a path whose last part names a loaded ROI: MATLAB's [] then fails (line 122);
            # here the file <path>.mat when MATLAB's checks find it, else the loaded ROI
            _, path = _find_roi_file(entry, roidir, matlab)
            if path is None:
                return "number", int(last)
            return _read_roi_file(path)
        name, path = _find_roi_file(entry, roidir, matlab)
        if path is None:
            mlr.disp(f"(loadROITSeries) Could not find roi {name}")
            _dir_listing(roidir)
            return None
        return _read_roi_file(path)
    if isinstance(entry, MatStruct):
        return "struct", entry
    if isinstance(entry, MatStructArray) and as_list(entry):
        return "structs", as_list(entry)
    if isinstance(entry, (bool, np.bool_)) or entry is None or \
            not isinstance(entry, (int, float, np.integer, np.floating)):
        mlr.disp(f"(loadROITSeries) Entry {k} of the ROI list is no ROI name, number or struct: "
                 "ignored")
        return None
    n = float(entry)
    if not (np.isfinite(n) and n == int(n) and 1 <= n <= nrois):
        mlr.disp("(loadROITSeries) No ROI number %s (number of ROIs = %i)" % (sprintf_i(n), nrois))
        return None
    return "number", int(n)


# ==============================================================================================
# one ROI in one scan
# ==============================================================================================
def _precision_dtype():
    from ..core.prefs import get_pref
    return np.float32 if get_pref("defaultPrecision") == "single" else np.float64


def _load_vox(v, scan, g, x, y, s, inside, old):
    """'vox': each voxel's series read on its own (loadTSeries' precision); NaN rows for the
    voxels outside the scan (matching). ``old`` (matlab=True): the struct's old tSeries, which
    MATLAB's ``tSeries(voxnum,:) = ...`` writes into."""
    rows, frames, dtype = [], None, None
    for i in range(len(x)):
        if inside is not None and not inside[i]:
            rows.append(None)
            continue
        row = np.ravel(load_tseries(v, scan, s[i], None, x[i], y[i], group=g))
        frames, dtype = row.size, row.dtype
        rows.append(row)
    if frames is None:
        frames, dtype = int(view_get(v, "totalFrames", scan, g)), _precision_dtype()
    rows = [np.full(frames, np.nan, dtype=dtype) if r is None else r for r in rows]
    if old is not None and not is_empty(old):
        return _into_old(old, rows)
    return np.stack(rows)


def _into_old(old, rows):
    """MATLAB's ``A(i,:) = row`` for i = 1..n into an existing array A (matlab=True): A keeps
    its class, rows past n stay, a row of another length is MATLAB's error."""
    a = np.array(old, copy=True)
    if a.ndim == 1:
        a = a.reshape(1, -1)
    for i, row in enumerate(rows):
        if a.shape[1] != row.size:
            raise ValueError("Unable to perform assignment because the size of the left side is "
                             f"1-by-{a.shape[1]} and the size of the right side is "
                             f"{row.size}-by-1.")
        if i < a.shape[0]:
            a[i, :] = row
        else:
            a = np.vstack([a, row.reshape(1, -1).astype(a.dtype)])
    return a


def _load_block(v, scan, g, x, y, s, inside):
    """'block': the box around the voxels read once, each voxel's series copied into
    ``nan(n, frames)`` (double); voxels outside the scan (matching) stay NaN and the box is the
    one around the others."""
    n = len(x)
    sel = np.ones(n, dtype=bool) if inside is None else inside
    if not sel.any():
        return np.full((n, int(view_get(v, "totalFrames", scan, g))), np.nan)
    xs, ys, ss = x[sel], y[sel], s[sel]
    blk = load_tseries(v, scan, [ss.min(), ss.max()], None, [xs.min(), xs.max()],
                       [ys.min(), ys.max()], group=g)
    blk = np.asarray(blk).reshape(int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1),
                                  int(ss.max() - ss.min() + 1), -1)
    ts = np.full((n, blk.shape[3]), np.nan)
    ts[sel] = blk[(xs - xs.min()).astype(int), (ys - ys.min()).astype(int),
                  (ss - ss.min()).astype(int), :]
    return ts


def _outside(v, r, coords, scan, c):
    """The matched voxels outside the target scan (port: MATLAB's loadTSeries fails on them --
    except in 'block' when their box has exactly the scan's size, shifted in x or y: cbiReadNifti
    then reads the whole file (its contiguous branch) and the shift is lost, so each voxel gets
    the series of the voxel at x + 1 - min(x), y + 1 - min(y)): a mask of those inside, and the
    message."""
    dims = np.ravel(np.asarray(view_get(v, "scanDims", scan, c.g), dtype=float))[:3]
    inside = np.all((coords[:3] >= 1) & (coords[:3] <= dims[:, None]), axis=0)
    k = int((~inside).sum())
    if k:
        match_group = c.match_group if c.match_group is not None else c.g
        lo, hi = coords[:3].min(axis=1), coords[:3].max(axis=1)
        if c.load_type == "none":
            what = "they stay in scanCoords (loadType=none)"
        elif c.load_type == "block" and np.all(hi - lo + 1 == dims) and lo[2] == 1:
            what = ("their time series are NaN (MATLAB gives every voxel the series of the voxel "
                    "at x%+d, y%+d: a box of the scan's size is read as the whole scan)"
                    % (1 - int(lo[0]), 1 - int(lo[1])))
        else:
            what = "their time series are NaN (MATLAB stops with an error)"
        mlr.disp("(loadROITSeries) %i/%i voxels of ROI %s matched from %s:%s are outside %s:%s "
                 "(%s voxels): %s" % (k, coords.shape[1], _text(r.get("name")),
                                      view_get(v, "groupName", match_group),
                                      sprintf_i(c.match_scan), c.group_name, sprintf_i(scan),
                                      "x".join(str(int(d)) for d in dims), what))
    return inside


def _drop_columns(coords, keep, matlab):
    """``scanCoords(:,~nanVoxels')``: with matlab=True a mask longer than the coordinates (old
    rows of a previous tSeries) is MATLAB's index error where it selects a column past the
    end."""
    if keep.size > coords.shape[1]:
        if keep[coords.shape[1]:].any():
            raise IndexError(f"Index in position 2 exceeds array bounds. Index must not exceed "
                             f"{coords.shape[1]}.")
        keep = keep[:coords.shape[1]]
    return coords[:, keep]


def _nan_rule(r, scan, c):
    """loadROITSeries.m:195-209: voxels with a NaN in any frame removed (or, keepNAN, said)."""
    ts = r.get("tSeries")
    if is_empty(ts):
        return
    a = np.asarray(ts)
    if a.ndim == 1:
        a = a.reshape(1, -1)
    nan_vox = np.isnan(a).any(axis=1) if a.dtype.kind in "fc" else np.zeros(a.shape[0], bool)
    k = int(nan_vox.sum())
    if not k:
        return
    n = float(r.n)
    if c.keep_nan:
        mlr.disp("(loadROITSeries) %s %s:%s has %i/%i (%0.2f%%) voxels with NaNs in timeseries"
                 % (_text(r.get("name")), c.group_name, sprintf_i(scan), k, int(n),
                    100.0 * k / n))
        return
    keep = ~nan_vox
    r.tSeries = a[keep]
    r.scanCoords = _drop_columns(np.asarray(r.scanCoords, dtype=float), keep, c.matlab)
    mlr.disp("(loadROITSeries) Deleted %i/%i (%0.2f%%) voxels with NaNs in timeseries in ROI "
             "%s %s:%s." % (k, int(n), 100.0 * k / n, _text(r.get("name")), c.group_name,
                            sprintf_i(scan)))
    r.n = float(keep.sum())


def _load_one(v, src, scan, c):
    """The ROI struct ``src`` in one scan: loadROITSeries.m:143-209."""
    # (rois{end+1} = roi.(name): a copy, as MATLAB's -- editing the result never changes the
    # view's ROI or the struct passed; a previous result's own fields taken off first, port)
    r = MatStruct({f: x for f, x in src.items()
                   if c.matlab or f not in OUTPUT_FIELDS}).copy(deep=True)
    r.scanNum = float(scan)
    r.groupNum = c.group_value
    if c.match_scan is None:
        coords, scan2roi = get_roi_coordinates(v, r, scan, c.g, straight_xform=c.straight,
                                               messages=True, matlab=c.matlab)
        r.scanCoords = coords
        r.scan2roi = scan2roi
    else:
        coords, _ = get_roi_coordinates_matching(v, r, scan, c.match_scan, c.g, c.match_group,
                                                 matlab=c.matlab)
        r.scanCoords = coords
    if coords is None or is_empty(coords):
        r.n = 0.0
        r.tSeries = None
        return r
    x, y, s = coords[0], coords[1], coords[2]
    r.n = float(coords.shape[1])
    message = "(loadROITSeries) Loading tSeries for %s from %s: %s" % (
        _text(r.get("name")), c.group_name, sprintf_i(scan))
    t0 = time.perf_counter()
    inside = _outside(v, r, coords, scan, c) if c.match_scan is not None else None
    if c.load_type == "vox":
        r.tSeries = _load_vox(v, scan, c.g, x, y, s, inside,
                              r.get("tSeries") if c.matlab else None)
    elif c.load_type == "block":
        r.tSeries = _load_block(v, scan, c.g, x, y, s, inside)
    mlr.disp(f"{message}: took {disppercent_time(time.perf_counter() - t0)}")
    if c.load_type == "none":
        mlr.disp("(loadROITSeries) Not loading time series (loadType=none)")
        return r
    _nan_rule(r, scan, c)
    return r
