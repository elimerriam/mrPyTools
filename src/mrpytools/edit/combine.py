"""Overlays > Combine/Transform Overlays: GLM_v2's ``combineTransformOverlays``.

Applies a function to the selected overlays of the current analysis, scan by scan, and installs
its outputs as new overlays of that analysis (type 'combination', function
'combineTransformOverlays', the parameters stored in ``overlay.params`` as MATLAB stores them, so
MATLAB can read and rerun them). The dialog and every option are MATLAB's:

* combineFunction: one of the combine functions (the 14 ported from
  combineTransformOverlayFunctions, those Python plugins register, and the files in the
  'overlayCombineTransformPaths' preference's folders) or 'User Defined', in which case
  customCombineFunction names a MATLAB built-in (combine/builtins.py: 'max', 'mean', 'abs',
  'norminv', ...) or is a MATLAB anonymous function ('@(x,y)x-y', '@(x)max(0,-norminv(x))').
  MATLAB code cannot run here: these strings are parsed and evaluated with numpy
  (combine/mexpr.py), and anything else is refused with a message saying so.
* inputOutputType: '3D Array' (each overlay a 3-D array), '4D Array' (the overlays concatenated
  along the 4th dimension, one argument), 'Scalar' (the function called on each voxel, cellfun;
  once on whole arrays when it is element-wise -- the same numbers, faster), 'Structure' (the
  overlay structures; Python functions only).
* combinationMode: all overlays at once, each overlay separately, or recursively on pairs
  (``f(x3,f(x2,x1))``).
* nOutputOverlays, additionalArrayArgs, additionalArgs (MATLAB's parseArguments: split at commas,
  each evaluated), passView, clip / alphaClip (mask with the overlays' or their alpha overlays'
  clip ranges, maskOverlay), outputName.
* baseSpace, baseSpaceInterp and exportToNewGroup (flat maps only, as in MATLAB: the checkboxes
  are disabled for any other base; edit/combinebase.py): the overlays are resampled to the flat
  map's pixels at every cortical depth, masked (clip, alphaClip), combined there and put back
  into each scan -- or, with exportToNewGroup, exported as overlays of a new group '<base>Volume'
  (one scan: the flat map as a volume). Params asking for them with another base are refused.

Script use, as MATLAB's::

    v, params = combine_transform_overlays(v, None, just_get_params=True, default_params=True)
    params['combineFunction'] = 'maskAwithB'; params['additionalArgs'] = '@(x)x>0.3'
    params['overlayList'] = [3, 1]                  # ph masked by co
    v, params = combine_transform_overlays(v, params)

MATLAB's 'justGetParams=1', 'defaultParams=1', 'overlayList=[1 2]' strings are accepted too.
``matlab=True`` reproduces MATLAB's arithmetic where the port fixes it (combine/functions.py);
the overlays made by a fixed function record which arithmetic made them in
``params.mrpytoolsStatistics`` ('corrected' or 'matlab'; MATLAB ignores the field). For
coherenceToP on a corAnal the dialog proposes the effective number of frames as n
(combine.functions.coranal_effective_n).
"""

from __future__ import annotations

import functools
import logging

import numpy as np

from ..combine import functions as CF
from ..combine.mexpr import (AnonymousFunction, MatlabExprError, call_function, evalargs,
                             func2str, is_function_handle, mat2str, msize, num2str,
                             parse_arguments, str2func)
from ..core.mlr import check_session_file, mlr
from ..core.mrinit import put_on_top_of_list
from ..core.paramsinfo import defaults_of, parse_params_info
from ..core.prefs import get_pref
from ..core.view import view_get, view_set
from ..io.matfile import MatOpaque, MatStruct, as_list, is_empty
from ..mlab import cell_items
from . import combinebase as CB

__all__ = ["combine_transform_overlays", "combine_transform_overlays_command",
           "INPUT_OUTPUT_TYPES", "COMBINATION_MODES", "BASE_SPACE_INTERP", "mask_overlay_volume"]

log = logging.getLogger("mrpytools")

INPUT_OUTPUT_TYPES = ["3D Array", "4D Array", "Scalar", "Structure"]
COMBINATION_MODES = ["Apply function to all overlays", "Apply function to each overlay",
                     "Recursively apply to overlay pairs"]
BASE_SPACE_INTERP = ["Same as display", "nearest", "linear", "spline", "cubic"]
TITLE = "Overlay Combination parameters"

#: field order of the params struct MATLAB's dialog returns (then overlayList is added)
PARAM_FIELDS = ("combineFunction", "customCombineFunction", "inputOutputType", "combinationMode",
                "nOutputOverlays", "additionalArrayArgs", "additionalArgs", "passView", "clip",
                "alphaClip", "baseSpace", "baseSpaceInterp", "exportToNewGroup", "outputName",
                "printHelp")


# ==============================================================================================
# the dialog
# ==============================================================================================
def _print_help(values, coherence_note=None):
    """The dialog's 'Print combineFunction Help' button (printHelp). ``coherence_note``: what
    :func:`_coherence_n_suggestion` says about the current corAnal, added to coherenceToP's."""
    name = values.get("combineFunction")
    if name == "User Defined":
        mlr.warn("(combineTransformOverlays) Please select a combination function")
        return
    text = CF.combine_function_help(name)
    if not text:
        mlr.warn("(combineTransformOverlays) No help available")
        return
    if name == "coherenceToP" and coherence_note:
        text += f"\n\nFor the current analysis: n = {coherence_note}."
    mlr.ui.text_window(text, title=f"Help: {name}")


def _coherence_n_suggestion(v):
    """coherenceToP's n for the current analysis when it is a corAnal: ``(text, note)`` -- text
    the effective number of frames of its coherence (``'150.6'``, combine.functions.
    coranal_effective_n) when every scan with a coherence has the same frames, cycles and
    detrending, else None; note the explanation for the dialog. None when the analysis is not a
    corAnal (or its params cannot be read)."""
    try:
        a = view_get(v, "analysis")
        if not isinstance(a, MatStruct) or str(a.get("type") or "") != "corAnal":
            return None
        params = a.get("params")
        ncycles = [float(x) for x in np.ravel(np.asarray(params.get("ncycles"), dtype=float))]
        detrend = [str(x) for x in cell_items(params.get("detrend"))] \
            if not isinstance(params.get("detrend"), str) else [params.get("detrend")]
        overlays = as_list(a.get("overlays"))
        co = next((o for o in overlays if str(o.get("name")) == "co"), overlays[0])
        cells = cell_items(co.get("data")) if not is_empty(co.get("data")) else []
        settings = {}
        for s, d in enumerate(cells, start=1):
            if is_empty(d) or s > len(ncycles) or s > len(detrend):
                continue
            nf = int(view_get(v, "nFrames", s))
            settings.setdefault((nf, int(round(ncycles[s - 1])), detrend[s - 1]), []).append(s)
    except Exception:  # noqa: BLE001  (a suggestion; the dialog works without it)
        log.debug("(combineTransformOverlays) no coherenceToP suggestion", exc_info=True)
        return None
    if not settings:
        return None
    described = []
    values = []
    for (nf, nc, det), scans in sorted(settings.items()):
        try:
            n_eff = CF.coranal_effective_n(nf, nc, det)
        except ValueError:
            return None
        values.append(f"{n_eff:.1f}")
        which = f"scan{'s' if len(scans) > 1 else ''} {', '.join(str(s) for s in scans)}: "
        described.append(f"{which if len(settings) > 1 else ''}{n_eff:.1f} ({nf} frames, {nc} "
                         f"cycles, {det} detrending)")
    if len(settings) == 1:
        return values[0], (f"{described[0]}, the effective number of frames of this corAnal's "
                           "coherence")
    return None, ("different for its scans -- " + "; ".join(described) + " -- run "
                  "Combine/Transform once per setting, or give the n of the scans you look at")


def _params_info(functions_menu, io_menu, mode_menu, interp_menu, p, coherence=None,
                 base_space_available=0):
    note = coherence[1] if coherence else None
    args_help = ("constant scalar arguments for functions that take both arrays and scalars. "
                 "These arguments will be input at the end of each function call. They must be "
                 "separated by commas. If using vector argument, do not use commas inside square "
                 "brackets. ")
    if note:
        args_help += f"For coherenceToP on this corAnal: n = {note} (coherenceToP's help)"
        args_help += (", proposed when the field is left empty. " if coherence[0] else ". ")
    help_callback = functools.partial(_print_help, coherence_note=note) if note else _print_help
    return [
        ["combineFunction", functions_menu, "type=popupmenu",
         "name of the function to apply. This is a list of existing combine functions in the "
         "combineFunctions directory. To use another function, select 'User Defined' and type "
         "the function name below"],
        ["customCombineFunction", p["customCombineFunction"],
         "name of the function to apply. You can use any type of matlab function (including "
         "custom) that accepts either scalars or multidimensional arrays. Any string beginning "
         "with an @ will be considered an anonymous function and shoulde be of the form "
         "@(x)func(x), @(x,y)func(x,y) ..., where the number of variables equals the number of "
         "overlay inputs and additional arguments. In mrPyTools: a MATLAB built-in it knows "
         "(max, mean, abs, norminv, ...: docs/differences.md) or an anonymous function made of "
         "them; other MATLAB code cannot run."],
        ["inputOutputType", io_menu, "type=popupmenu",
         "Type of arguments accepted by the combination function. '3D Array' will pass each "
         "input overlay as a 3D array. 'Scalar' will apply the function to each element of the "
         "input overlay(s). '4D Array' wil concatenate overlays on the 4th dimension and pass the "
         "4D array as a single argument to the function. 3D and 4D array are faster that but not "
         "all functions accept multidimensional arrays as inputs. Use '4D Array' for functions "
         "that operate on one dimension of an array (e.g. mean) and specify the dimension as an "
         "additional scalar argument (usually 4). Choose 'Structure' to pass the whole overlay "
         "structure"],
        ["combinationMode", mode_menu, "type=popupmenu",
         "How the selected overlays are input ot the combineFunction. If 'all', all the selected "
         "overlays are given as input at once (the number of inputs expected by the function "
         "must match the number of selected overlays). If 'each', the combine function is run "
         "separately for each overlay and must accept only one input overlay). If 'pair', the "
         "combineFunction is run on pairs of consecutive selected overlays and must accept two "
         "input overlays."],
        ["nOutputOverlays", float(p["nOutputOverlays"]), "incdec=[-1 1]", "round=1",
         "minmax=[0 Inf]", "Number of outputs of the combineFunction"],
        ["additionalArrayArgs", p["additionalArrayArgs"],
         "constant arguments for functions that accept them. Arguments must be separated by "
         "commas. for Array input/output type, each argument will be repeated in a matrix of "
         "same dimensions of the overlay "],
        ["additionalArgs", p["additionalArgs"], args_help],
        ["passView", p["passView"], "type=checkbox",
         "Check this if the function requires the current mrLoadRet view"],
        ["clip", p["clip"], "type=checkbox", "Mask overlays according to clip values"],
        ["alphaClip", p["alphaClip"], "type=checkbox",
         "Mask overlays according to alpha overlay clip values"],
        ["baseSpaceAvailable", int(bool(base_space_available)), "type=checkbox", "visible=0",
         "(mrPyTools: 1 when the current base is a flat map, MATLAB's baseSpaceOption "
         "enable=1/0)"],
        ["baseSpace", p["baseSpace"], "type=checkbox", "contingent=baseSpaceAvailable",
         "Transforms overlays into the current base volume before applying the transform/combine "
         "function, and back into overlay space afterwards. Only implemented for flat maps (all "
         "cortical depths are used)."],
        ["baseSpaceInterp", interp_menu, "type=popupmenu", "contingent=baseSpace",
         "Type of base space interpolation "],
        ["exportToNewGroup", p["exportToNewGroup"], "type=checkbox", "contingent=baseSpace",
         "Exports results in base sapce to new group, scan and analysis. Warning: for flat maps, "
         "the data is exported to a volume in an arbitrary space. ROIs and overlays defined "
         "outside this new group will not be in register."],
        ["outputName", p["outputName"], "radical of the output overlay names"],
        ["printHelp", 0, "type=pushbutton", "callback", help_callback, "passParams=1",
         "buttonString=Print combineFunction Help",
         "Prints combination function help in command window"],
    ]


def _stored_param_info(info):
    """The paramsInfo as it goes into params.paramInfo: MATLAB stores the cell it passed to
    mrParamsDialog, whose printHelp callback is a function handle (written to files as []); the
    port's hidden helper row is left out, and the baseSpace row carries MATLAB's baseSpaceOption
    ('enable=1' for a flat map, else 'enable=0') where the port has its contingent."""
    out = []
    available = next((int(bool(e[1])) for e in info if e[0] == "baseSpaceAvailable"), 0)
    for entry in info:
        if entry[0] == "baseSpaceAvailable":
            continue
        e = [MatOpaque("function_handle") if callable(x) and not isinstance(x, str) else x
             for x in entry]
        e = [f"enable={available}" if x == "contingent=baseSpaceAvailable" else x for x in e]
        out.append(e)
    return out


def _defaults_like_mrparamsdefault(info):
    """mrParamsDefault: the paramsInfo defaults, contingent parameters whose controlling value is
    0 set to [] (None)."""
    params = parse_params_info(info)
    vals = defaults_of(params)
    by_name = {p.name: p for p in params}
    for p in params:
        if p.contingent and p.contingent in vals and not vals[p.contingent]:
            vals[p.name] = None
    return vals, by_name


def _ask_params(v, default_params):
    """The dialog loop of combineTransformOverlays (lines 26-126). Returns the params (dict, with
    overlayList) and the paramsInfo, or (None, None) when cancelled.

    Beyond MATLAB: on a corAnal, coherenceToP chosen with additionalArgs left empty (MATLAB then
    fails: n is required) reopens the dialog once, with the effective number of frames of the
    corAnal's coherence filled in and a message saying so (:func:`_coherence_n_suggestion`)."""
    functions_menu = ["User Defined"] + CF.combine_function_names()
    if default_params and len(functions_menu) > 1:
        functions_menu = put_on_top_of_list(functions_menu[1], functions_menu)
    io_menu = list(INPUT_OUTPUT_TYPES)
    mode_menu = list(COMBINATION_MODES)
    interp_menu = list(BASE_SPACE_INTERP)
    p = {"customCombineFunction": "", "nOutputOverlays": 1.0, "additionalArrayArgs": "",
         "additionalArgs": "", "clip": 0, "alphaClip": 0, "passView": 0, "baseSpace": 0,
         "exportToNewGroup": 0, "outputName": ""}
    coherence = _coherence_n_suggestion(v)
    base_space_available = int(_base_type(v) == 1)      # baseSpaceOption: enable=1 for a flat map
    proposed = False
    last = None
    while True:
        info = _params_info(functions_menu, io_menu, mode_menu, interp_menu, p, coherence,
                            base_space_available)
        if default_params:
            values, _ = _defaults_like_mrparamsdefault(info)
        else:
            values = mlr.ui.params_dialog(TITLE, info, None)
            if values is None:
                return None, None
            values = dict(values)
            # mrParamsGet: a disabled parameter is returned empty
            if not base_space_available:
                values["baseSpace"] = None
            if not values.get("baseSpace"):
                values["baseSpaceInterp"] = None
                values["exportToNewGroup"] = None
        values.pop("baseSpaceAvailable", None)
        if is_empty(values.get("baseSpace")):
            values["baseSpace"] = 0
        if is_empty(values.get("exportToNewGroup")):
            values["exportToNewGroup"] = 0
        # the dialog reopens with the values chosen
        io_menu = put_on_top_of_list(values["inputOutputType"], io_menu)
        mode_menu = put_on_top_of_list(values["combinationMode"], mode_menu)
        functions_menu = put_on_top_of_list(values["combineFunction"], functions_menu)
        interp_menu = put_on_top_of_list(values.get("baseSpaceInterp"), interp_menu)
        for k in p:
            if k in values and values[k] is not None:
                p[k] = values[k]
        effective = values["customCombineFunction"] \
            if values["combineFunction"] == "User Defined" else values["combineFunction"]
        problem = None
        recursive = values["combinationMode"] == COMBINATION_MODES[2]
        if recursive and str(effective).strip()[:1] == "@":
            problem = ("(combineTransformOverlays) Anonymous functions cannot be applied "
                       "recursively.")
        elif not values["combineFunction"] or (values["combineFunction"] == "User Defined"
                                               and not str(values["customCombineFunction"]).strip()):
            problem = ("(combineTransformOverlays) Please choose a combination/transformation "
                       "function.")
        elif (values["clip"] or values["alphaClip"]) and values["baseSpace"] and \
                _base_type(v) != 1:
            problem = ("(combineTransformOverlays) Base space conversion is not yet compatible "
                       "with using (alpha) masking.")
        elif (not proposed and coherence and coherence[0] and str(effective).strip() ==
              "coherenceToP" and not str(values.get("additionalArgs") or "").strip()):
            proposed = True                  # once: an n cleared again goes on (MATLAB's error)
            p["additionalArgs"] = coherence[0]
            problem = (f"(combineTransformOverlays) coherenceToP needs n, the number of time "
                       f"samples: additionalArgs is now {coherence[1]} (coherenceToP's help). "
                       "Press OK to use it, or type another n.")
        if problem is not None:
            mlr.warn(problem)
            key = repr(sorted((k, str(x)) for k, x in values.items()))
            if key == last:            # the same answer again (no GUI to change it): give up
                return None, None
            last = key
            continue
        if default_params:
            values["overlayList"] = view_get(v, "curOverlay")
            return values, info
        names = view_get(v, "overlayNames") or []
        cur = view_get(v, "curOverlay")
        pre = [] if is_empty(cur) else [int(x) for x in np.ravel(cur)]
        chosen = mlr.ui.select_from_list("Choose overlays", names, pre)
        if chosen:
            values["overlayList"] = [int(x) for x in chosen]
            return values, info
        key = repr(sorted((k, str(x)) for k, x in values.items())) + "|noselection"
        if key == last:
            return None, None
        last = key


def _base_type(v):
    if is_empty(view_get(v, "currentBase")):
        return None
    bt = view_get(v, "baseType")
    return None if is_empty(bt) else int(bt)


def _as_params_struct(values, info=None):
    """The params as MATLAB's dialog returns them: a struct with its fields in MATLAB's order,
    paramInfo, then overlayList."""
    s = MatStruct()
    src = dict(values) if not isinstance(values, MatStruct) else dict(values.items())
    for f in PARAM_FIELDS:
        if f in src:
            s[f] = src.pop(f)
    if info is not None:
        s["paramInfo"] = _stored_param_info(info)
        src.pop("paramInfo", None)
    elif "paramInfo" in src:
        s["paramInfo"] = src.pop("paramInfo")
    overlay_list = src.pop("overlayList", None)
    for k, x in src.items():
        s[k] = x
    s["overlayList"] = _store_list(overlay_list)
    for f in ("nOutputOverlays", "passView", "clip", "alphaClip", "baseSpace", "exportToNewGroup",
              "printHelp"):
        if f in s and s[f] is not None and not isinstance(s[f], str):
            s[f] = float(np.ravel(s[f])[0]) if np.size(s[f]) else None
    return s


def _store_list(x):
    if is_empty(x):
        return None
    vals = [float(v) for v in np.ravel(np.asarray(x, dtype=float))]
    return vals[0] if len(vals) == 1 else np.array([vals])


# ==============================================================================================
# maskOverlay without boxInfo (the whole volume of each scan)
# ==============================================================================================
def mask_overlay_volume(v, overlay_list, scan_list):
    """maskOverlay(thisView, overlayList, scanList) without boxInfo: per scan, a boolean array
    (x, y, z, len(overlay_list)) that is true where the overlay passes its clip range -- with
    clipAcrossOverlays, where *every* overlay of the analysis passes its own -- and false where the
    overlay is NaN. An entry 0 of overlay_list (no overlay) gives an all-false mask. Each scan
    uses its own dimensions (MATLAB sizes every scan like the current one and fails on a group
    whose scans differ)."""
    clip_across = view_get(v, "clipAcrossOverlays")
    clip_across = (not is_empty(clip_across)) and bool(np.ravel(clip_across)[0])
    n_in = int(view_get(v, "numberofOverlays") or 0)
    overlay_list = [int(o) for o in overlay_list]
    if clip_across:
        to_get = list(range(1, n_in + 1))
        out_list = overlay_list
    else:
        to_get = list(overlay_list)
        out_list = list(range(1, len(to_get) + 1))
    masks = []
    for scan in scan_list:
        dims = tuple(int(d) for d in np.ravel(view_get(v, "dims", scan))[:3])
        data = []
        for o in to_get:
            d = view_get(v, "overlayData", scan, o) if o else None
            data.append(np.full(dims, np.nan) if is_empty(d)
                        else np.asarray(d, dtype=float).reshape(dims))
        m = []
        for o, d in zip(to_get, data):
            mk = np.ones(dims, dtype=bool)
            if d.size and not np.all(np.isnan(d)):
                clip = np.ravel(np.asarray(view_get(v, "overlayClip", o), dtype=float))
                diff = clip[1] - clip[0]
                with np.errstate(invalid="ignore"):
                    if diff > 0:
                        mk = ((d >= clip[0]) & (d <= clip[1])) | np.isnan(d)
                    elif diff < 0:
                        mk = ((d >= clip[0]) | (d <= clip[1])) | np.isnan(d)
                    else:
                        mk = np.isnan(d)
            m.append(mk)
        if clip_across and m:
            every = np.logical_and.reduce(m)
            m = [every] * len(m)
        out = np.ones(dims + (len(out_list),), dtype=bool)
        for j, o in enumerate(out_list):
            vals = data[o - 1] if o else np.full(dims, np.nan)
            if o:
                out[..., j] = m[o - 1]
            out[..., j] &= ~np.isnan(vals)
        masks.append(out)
    return masks


# ==============================================================================================
# the computation
# ==============================================================================================
def _vec_ints(x):
    if is_empty(x):
        return []
    return [int(round(float(v))) for v in np.ravel(np.asarray(x, dtype=float))]


def _scan_shape(v, scan):
    return tuple(int(d) for d in np.ravel(view_get(v, "dims", scan))[:3])


def _int_vector_str(sz):
    """num2str of an integer row vector (a size): fields as wide as the longest number plus two,
    leading spaces trimmed."""
    s = [str(int(x)) for x in sz]
    w = max(len(t) for t in s) + 2
    return "".join(t.rjust(w) for t in s).lstrip()


def _cat4(arrays):
    """MATLAB cat(4, ...): each array as (x, y, z), stacked along a 4th axis."""
    shaped = [np.asarray(a, dtype=float) for a in arrays]
    shaped = [a.reshape(a.shape + (1,) * (3 - a.ndim)) if a.ndim < 3 else a for a in shaped]
    try:
        return np.stack(shaped, axis=3)
    except ValueError:
        raise MatlabExprError("Dimensions of arrays being concatenated are not consistent.") \
            from None


def _to_overlay_array(out):
    """outputData{...}+0: a numeric or logical result as a double array."""
    if isinstance(out, str) or is_function_handle(out) or isinstance(out, (MatStruct, dict)):
        raise MatlabExprError("the combine function returned "
                              f"{'text' if isinstance(out, str) else type(out).__name__}, "
                              "not an array")
    a = np.asarray(out)
    if a.dtype == object:
        raise MatlabExprError("the combine function returned a cell array, not an array")
    if np.iscomplexobj(a):
        raise MatlabExprError("the combine function returned complex values (not supported)")
    return np.array(a, dtype=float)


def _same_in_every_call(a) -> bool:
    """Whether an argument that every per-voxel call of Scalar mode receives unchanged can be
    passed as it is to a single call on the whole arrays: a numeric or logical scalar, text, a
    function handle, or another object (the view). Not a numeric array of another size: cellfun's
    per-voxel calls would fail on its non-scalar result (or, for max(x,[]), reduce a scalar),
    where the whole-array call would broadcast it (or reduce the volume)."""
    if isinstance(a, str) or is_function_handle(a):
        return True
    if isinstance(a, (np.ndarray, np.generic, bool, int, float)):
        return np.size(a) == 1
    return True


def _scalar_mode(fn, overlays, consts, extra_args, nout):
    """cellfun(fn, C1, C2, ..., extra...) with 'UniformOutput' true: fn on each voxel (column-major
    order) of the ``overlays``, with the ``consts`` (additionalArrayArgs) and ``extra_args``
    (additionalArgs, the view) in every call; each call must return scalars. An element-wise
    function is called once on the whole arrays instead (the same numbers) when every other
    argument can stand in for its per-voxel copies (:func:`_same_in_every_call`). nout = 0
    calls it for nothing but its effects."""
    shape = np.shape(overlays[0])
    rest = list(consts) + list(extra_args)
    if all(_same_in_every_call(a) for a in rest) and \
            CF.is_pointwise(fn, list(overlays) + rest):
        if isinstance(fn, AnonymousFunction):
            outs = fn.mcall(list(overlays) + rest, nout, elementwise=True)
        else:
            outs = call_function(fn, list(overlays) + rest, nout)
        res = []
        for o in outs:
            a = _to_overlay_array(o)
            if a.size == 1 and int(np.prod(shape)) != 1:
                a = np.full(shape, float(a.ravel()[0]))
            res.append(a)
        return res
    n = int(np.prod(shape))
    flats = [np.asarray(a, dtype=float).ravel(order="F") for a in overlays]
    results = [np.empty(n) for _ in range(nout)]
    for i in range(n):
        outs = call_function(fn, [np.array(f[i]) for f in flats] + rest, nout)
        for k, o in enumerate(outs):
            a = np.asarray(o)
            if a.size != 1 or a.dtype == object or isinstance(o, str):
                raise MatlabExprError(f"Non-scalar in Uniform output, at index {i + 1}, output "
                                      f"{k + 1}. Set 'UniformOutput' to false.")
            results[k][i] = float(a.ravel()[0])
    return [r.reshape(shape, order="F") for r in results]


def _recursive_function(name, n_total):
    """MATLAB's combineFunctionString for 'Recursively apply to overlay pairs':
    '@(x1,x2,x3)f(x3,f(x2,x1))'."""
    s = "@(x1" + "".join(f",x{i}" for i in range(2, n_total + 1)) + ")"
    for i in range(n_total, 1, -1):
        s += f"{name}(x{i},"
    s += "x1" + ")" * (n_total - 1)
    return s


def _output_names(params, overlay_names, n_inputs, n_ops, array_args, extra_args):
    nout = int(params["nOutputOverlays"])
    names = [[None] * n_ops for _ in range(nout)]
    for k in range(nout):
        name = f"Ouput {k + 1} - " if nout > 1 else ""     # (sic) MATLAB's name
        out_name = params.get("outputName") or ""
        name += (out_name if out_name else str(params["combineFunction"])) + "("
        for op in range(n_ops):
            if n_ops > 1:
                s = name + overlay_names[op] + ","
            else:
                s = name + "".join(overlay_names[i] + "," for i in range(n_inputs))
            for a in array_args:
                s += (num2str(a) if not isinstance(a, str) and not is_function_handle(a)
                      else (a if isinstance(a, str) else func2str(a))) + ","
            for a in extra_args:
                if is_function_handle(a):
                    s += func2str(a) + ","
                elif isinstance(a, str):
                    s += a + ","
                else:
                    s += mat2str(a) + ","
            names[k][op] = s[:-1] + ")"
    return names


def _combine(v, params, matlab=False):
    """The computation and installation (combineTransformOverlays lines 138-621). Returns the
    names of the overlays installed ([] with nOutputOverlays = 0), or None if it stopped with a
    warning, as MATLAB's returns."""
    export = bool(params.get("exportToNewGroup"))
    if export and not params.get("baseSpace"):
        raise ValueError("(combineTransformOverlays) exportToNewGroup needs baseSpace (the "
                         "results are exported in the base's space): MATLAB's dialog only offers "
                         "it with baseSpace, and its code fails without")
    bs = CB.prepare(v, params, matlab) if params.get("baseSpace") else None
    io_type = str(params["inputOutputType"])
    mode = str(params["combinationMode"])
    if io_type not in INPUT_OUTPUT_TYPES:
        raise ValueError(f"(combineTransformOverlays) unknown inputOutputType {io_type!r}")
    if mode not in COMBINATION_MODES:
        raise ValueError(f"(combineTransformOverlays) unknown combinationMode {mode!r}")
    nout = int(round(float(np.ravel(params["nOutputOverlays"])[0])))
    fn_text = str(params["combineFunction"]).strip()
    n_scans = int(view_get(v, "nScans") or 0)
    all_overlays = view_get(v, "overlays")
    overlay_list = _vec_ints(params.get("overlayList"))
    if is_empty(all_overlays) or not overlay_list:
        mlr.warn("(combineTransformOverlays) No overlays to combine")
        return None
    ovs = as_list(all_overlays)
    for o in overlay_list:
        if o < 1 or o > len(ovs):
            raise IndexError(f"(combineTransformOverlays) overlay {o} does not exist "
                             f"(the analysis has {len(ovs)})")
    selected = [ovs[o - 1] for o in overlay_list]
    data = []
    for o in selected:
        cells = cell_items(o.data) if not is_empty(o.data) else []
        row = []
        for s in range(n_scans):
            d = cells[s] if s < len(cells) else None
            row.append(None if is_empty(d) else np.array(d, dtype=float))   # (a copy)
        data.append(row)

    plan = None
    if export:
        # not in MATLAB: everything that makes exportToNewGroup refuse -- and the questions it
        # asks -- comes before anything is computed or written (edit/combinebase.py)
        try:
            check_session_file("Combine/Transform Overlays")
            plan = CB.export_plan(v, bs, n_scans, matlab, has_data=any(
                d is not None for row in data for d in row))
        except CB.ExportCancelled as e:
            mlr.warn(f"(combineTransformOverlays) {e}")
            return None
    # transform the overlays into the flat's base space (all cortical depths)
    if bs is not None:
        for s in range(n_scans):
            converted = bs.to_base_space(v, s + 1, [data[i][s] for i in range(len(selected))])
            for i in range(len(selected)):
                data[i][s] = converted[i]

    # mask the overlay data if needed
    scans = list(range(1, n_scans + 1))
    if params.get("clip"):
        masks = bs.masks(v, overlay_list, scans) if bs is not None \
            else mask_overlay_volume(v, overlay_list, scans)
        for s in range(n_scans):
            for i in range(len(selected)):
                if data[i][s] is not None:
                    data[i][s][~masks[s][..., i].reshape(data[i][s].shape)] = np.nan
    if params.get("alphaClip"):
        alpha_nums = []
        for o in selected:
            num = None if is_empty(o.get("alphaOverlay")) else \
                view_get(v, "overlayNum", o.get("alphaOverlay"))
            alpha_nums.append(0 if is_empty(num) else int(np.ravel(num)[0]))
        masks = bs.masks(v, alpha_nums, scans) if bs is not None \
            else mask_overlay_volume(v, alpha_nums, scans)
        for s in range(n_scans):
            for i in range(len(selected)):
                if alpha_nums[i] and data[i][s] is not None:
                    data[i][s][~masks[s][..., i].reshape(data[i][s].shape)] = np.nan
    overlay_names = [str(o.name) for o in selected]

    # the function
    try:
        array_args = parse_arguments(params.get("additionalArrayArgs") or "")
        extra_args = parse_arguments(params.get("additionalArgs") or "")
    except MatlabExprError as e:           # MATLAB: mrErrorDlg (the debugger)
        mlr.warn(str(e))
        return None
    if array_args:
        if io_type == "Structure":
            raise MatlabExprError("(combineTransformOverlays) additionalArrayArgs cannot be used "
                                  "with the 'Structure' input type (MATLAB fails on it)")
        numeric = all(not isinstance(a, str) and not is_function_handle(a) for a in array_args)
        if not (numeric and io_type in ("3D Array", "4D Array")):
            io_type = "Scalar"                          # and force scalar (stored, as MATLAB)
            params["inputOutputType"] = "Scalar"
        for a in array_args:
            if not isinstance(a, str) and not is_function_handle(a) and np.size(a) != 1:
                raise MatlabExprError("(combineTransformOverlays) additionalArrayArgs must be "
                                      "single numbers (each is repeated over the overlay)")
    n_ops = len(selected) if mode == COMBINATION_MODES[1] else 1
    n_inputs = 1 if mode == COMBINATION_MODES[1] else len(selected)
    try:
        if mode == COMBINATION_MODES[2]:
            if fn_text.startswith("@"):
                mlr.warn("(combineTransformOverlays) Anonymous functions cannot be applied "
                         "recursively.")
                return None
            n_total = n_inputs + len(array_args)
            fn_string = _recursive_function(fn_text, n_total)
        else:
            fn_string = fn_text
        fn = str2func(fn_string)
    except MatlabExprError as e:
        mlr.warn(f"There was an error evaluating function {fn_text}:\n{e}")
        return None

    def inputs_for(scan, op):
        idx = [op] if mode == COMBINATION_MODES[1] else list(range(len(selected)))
        if io_type == "Structure":
            out = []
            for i in idx:
                o = selected[i].copy(deep=False)
                o["data"] = _to_cell([data[i][s] for s in range(n_scans)])
                out.append(o)
            return out
        return [data[i][scan] for i in idx]

    # evaluate the function
    scan_range = [0] if io_type == "Structure" else list(range(n_scans))
    output = {}                                        # (scan, k, op) -> array or struct
    with CF.matlab_statistics(matlab), CF.record_fixed_functions() as fixed_used:
        for op in range(n_ops):
            for s in scan_range:
                inputs = inputs_for(s, op)
                if io_type != "Structure" and any(x is None for x in inputs):
                    for k in range(nout):
                        output[(s, k, op)] = None
                    continue
                try:
                    outs = _evaluate(fn, io_type, inputs, array_args, extra_args,
                                     v if params.get("passView") else None, nout, s, n_scans)
                except Exception as e:  # noqa: BLE001   (MATLAB's try/catch around eval)
                    log.info("(combineTransformOverlays) %s failed", fn_string, exc_info=True)
                    kind = "Error" if isinstance(e, MatlabExprError) else type(e).__name__
                    mlr.warn(f"There was an error evaluating function {fn_string}:\n{kind}: {e}")
                    return None
                for k in range(nout):
                    out = outs[k]
                    first = inputs[0]
                    if io_type == "Structure":
                        if not isinstance(out, MatStruct):
                            mlr.warn("There was an error evaluating function "
                                     f"{fn_string}:\nthe 'Structure' type needs an overlay "
                                     "structure as output")
                            return None
                        out = out.copy(deep=False)
                        cells = cell_items(out.get("data")) if not is_empty(out.get("data")) else []
                        out["data"] = [None if is_empty(c) else _to_overlay_array(c)
                                       for c in cells]
                    else:
                        out = _to_overlay_array(out)
                        if msize(out) != msize(first):
                            mlr.warn("(combineTransformOverlays) Dimensions of result are not "
                                     f"compatible with overlay ([{_int_vector_str(msize(out))}] vs "
                                     f"[{_int_vector_str(msize(first))}])")
                        else:
                            out = out.reshape(np.shape(first))     # (e.g. 4-D with one volume)
                    output[(s, k, op)] = out

    if not nout:
        return []
    names = _output_names(params, overlay_names, n_inputs, n_ops, array_args, extra_args)
    group_name = plan["name"] if export else view_get(v, "groupName")
    # which arithmetic made the values, when a function the port fixes ran (MATLAB ignores the
    # field; a value copied in with the params of an older overlay is not kept)
    variant = CF.statistics_variant(fixed_used)
    overlay_params = params.copy(deep=False)
    overlay_params.rmfield(CF.STATISTICS_FIELD)
    if variant is not None:
        overlay_params[CF.STATISTICS_FIELD] = variant
    # viewSet newOverlay stores single precision with defaultPrecision 'single': clip and range
    # come from the values as stored, so that the extremes are not clipped away (MATLAB computes
    # in the data's precision)
    single = get_pref("defaultPrecision") == "single"
    new_overlays = []
    for op in range(n_ops):                     # cellReshape: output k of operation op is
        for k in range(nout):                   # column k + nout*op
            o = MatStruct()
            o["groupName"] = group_name
            o["function"] = "combineTransformOverlays"
            o["interrogator"] = ""
            o["type"] = "combination"
            o["params"] = overlay_params.copy(deep=False)  # (MATLAB: each overlay its own copy)
            o["clip"] = None
            o["range"] = None
            o["name"] = None
            o["data"] = None
            if io_type == "Structure":
                ret = output[(0, k, op)]
                for f, val in ret.items():
                    if f not in o:
                        o[f] = val
                per_scan = _scans_of(ret["data"], n_scans)
            else:
                per_scan = [output[(s, k, op)] for s in range(n_scans)]
            scan_data = [d for d in per_scan if d is not None]
            # maxValue = max(allScansData(allScansData<inf)); minValue = min(allScansData(... >
            # -inf)), scan by scan instead of on cell2mat of all scans
            highs, lows = [], []
            with np.errstate(invalid="ignore", over="ignore"):
                for d in scan_data:
                    if single:
                        d = np.asarray(d, dtype=np.float32)
                    below, above = d[d < np.inf], d[d > -np.inf]
                    if below.size:
                        highs.append(float(below.max()))
                    if above.size:
                        lows.append(float(above.min()))
            if highs and lows:
                lo, hi = float(min(lows)), float(max(highs))
                o["clip"] = np.array([[lo, hi]])
                o["range"] = np.array([[lo, hi]])
            # (clip and range above are those of the values in the base's space, as MATLAB
            # takes them before it puts the data back into the scan)
            if bs is not None and not export:      # put back into each scan's space
                per_scan = [None if d is None else bs.project_back(v, s + 1, d)
                            for s, d in enumerate(per_scan)]
            o["data"] = _to_cell(per_scan)
            o["name"] = names[k][op]
            new_overlays.append(o)
    if export:
        try:
            installed = CB.export_to_new_group(v, bs, new_overlays, n_scans, matlab, plan)
        except CB.ExportCancelled as e:
            mlr.warn(f"(combineTransformOverlays) {e}")
            return None
        mlr.refresh_display(view_get(v, "viewNum"))
        return installed
    view_set(v, "newOverlay", new_overlays)
    mlr.refresh_display(view_get(v, "viewNum"))
    return [str(o["name"]) for o in new_overlays]


def _scans_of(cells, n_scans):
    lst = list(cells)
    return (lst + [None] * n_scans)[:max(n_scans, len(lst))]


def _to_cell(items):
    from ..core.view import to_cell
    return to_cell(list(items))


def _evaluate(fn, io_type, inputs, array_args, extra_args, view, nout, scan, n_scans):
    """One call of the combine function (MATLAB's functionString), returning nout outputs."""
    shape = None if io_type == "Structure" else np.shape(inputs[0])
    tail = list(extra_args) + ([view] if view is not None else [])
    if io_type == "Structure":
        return call_function(fn, list(inputs) + tail, nout)
    arrays = [np.full(shape, float(np.ravel(a)[0])) if not isinstance(a, str)
              and not is_function_handle(a) else a for a in array_args]
    if io_type == "4D Array":
        return call_function(fn, [_cat4(list(inputs) + arrays)] + tail, nout)
    if io_type == "3D Array":
        return call_function(fn, list(inputs) + arrays + tail, nout)
    # Scalar: each additional array argument is a constant in every call
    consts = [np.array(float(np.ravel(a)[0])) if not isinstance(a, str)
              and not is_function_handle(a) else a for a in array_args]
    return _scalar_mode(fn, list(inputs), consts, tail, nout)


# ==============================================================================================
# the entry points
# ==============================================================================================
def _run(v, params=None, *args, just_get_params=None, default_params=None, overlay_list=None,
         matlab=False):
    opts = evalargs([a for a in args if isinstance(a, str)])
    if just_get_params is None:
        just_get_params = bool(np.ravel(opts.get("justGetParams", 0))[0]) \
            if "justGetParams" in opts else False
    if default_params is None:
        default_params = bool(np.ravel(opts.get("defaultParams", 0))[0]) \
            if "defaultParams" in opts else False
    if overlay_list is None and "overlayList" in opts:
        overlay_list = opts["overlayList"]
    if is_empty(params):
        if is_empty(view_get(v, "overlays")):
            mlr.warn("(combineTransformOverlays) No overlays in the current analysis")
            return None, None
        values, info = _ask_params(v, default_params)
        if values is None:
            return None, None
        params = _as_params_struct(values, info)
    else:
        params = _as_params_struct(params)
        params.rmfield(CF.STATISTICS_FIELD)         # a record of an overlay, not a parameter
    if overlay_list is not None:
        params["overlayList"] = _store_list(overlay_list)
    if params.get("combineFunction") == "User Defined":
        params["combineFunction"] = params.get("customCombineFunction")
    if just_get_params:
        return params, None
    if is_empty(params.get("combineFunction")):
        raise ValueError("(combineTransformOverlays) params need a combineFunction")
    for f, default in (("customCombineFunction", ""), ("inputOutputType", INPUT_OUTPUT_TYPES[0]),
                       ("combinationMode", COMBINATION_MODES[0]), ("nOutputOverlays", 1.0),
                       ("additionalArrayArgs", ""), ("additionalArgs", ""), ("passView", 0.0),
                       ("clip", 0.0), ("alphaClip", 0.0), ("baseSpace", 0.0),
                       ("baseSpaceInterp", None), ("exportToNewGroup", 0.0), ("outputName", "")):
        if f not in params:
            params[f] = default
    names = _combine(v, params, matlab=matlab)
    return params, names


def combine_transform_overlays(v, params=None, *args, just_get_params=None, default_params=None,
                               overlay_list=None, matlab=False):
    """[thisView,params] = combineTransformOverlays(thisView,params,varargin).

    Without params the dialog asks for them (``default_params=True``: the defaults, the current
    overlay as overlayList), then the overlays to combine. ``just_get_params=True`` returns the
    params without combining. ``overlay_list`` (1-based) overrides params.overlayList. MATLAB's
    'justGetParams=1', 'defaultParams=1', 'overlayList=[1 2]' strings work as positional args.
    ``matlab=True``: the ported functions reproduce MATLAB's arithmetic where the port fixes it.
    Returns ``(v, params)`` -- params None when cancelled -- and installs the new overlays into
    the current analysis."""
    params, _ = _run(v, params, *args, just_get_params=just_get_params,
                     default_params=default_params, overlay_list=overlay_list, matlab=matlab)
    return v, params


def combine_transform_overlays_command(v):
    """Overlays > Combine/Transform Overlays (GLM_v2Plugin's combineOverlaysCallback): the dialog,
    then the combination. Returns the names of the overlays installed, or None."""
    _, names = _run(v)
    return names or None
