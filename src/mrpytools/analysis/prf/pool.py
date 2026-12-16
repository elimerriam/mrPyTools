"""The per-voxel pRF fits and the processes that run them: pRF.m's ``parfor`` body, its broadcast
variables and the worker pool, shared by the pRF driver (driver.py), the cross-validation
(crossval.py) and the tools (tools/prf_*.py).

**The records.**

* :class:`FitStatic` -- what every per-voxel pRFFit call of a scan (or of a fold) shares: the
  stimulus operator (models.prepare_stim's, in double for 'levenberg-marquardt'), pRFFit's
  concatInfo, prefit and paramsInfo of the first call (returnPrefit), the fitTypeParams, the frame
  period and junk frames, the run's choices -- ``matlab``, the model file, pRF_DoG_CSS's power,
  the fit's precision, the lean objective -- and, for the port's own nested start, the circular
  Gaussian's own fitTypeParams, prefit, paramsInfo, concatInfo and model
  (:class:`NestedGaussian`). It also carries a **snapshot of every module switch a fit reads**
  (:data:`FIT_SWITCHES`: optim.MATLAB_QUAD1D, fit.LEAN_OBJECTIVE, fit.MATLAB_LM_SINGLE,
  models.DOG_CSS_LITERAL_POWER, ...), taken in the process that makes the record and set in
  each worker process before its first fit (:func:`apply_switches`): a switch set in the GUI
  process or a script does not reach a spawned process by itself -- optim.MATLAB_QUAD1D did not
  (before 2026-12-15 one worker kept MATLAB's quad1d error while worker processes took the
  port's reflected step) --, so that the results never depend on the number of workers. The
  snapshot says what the fits use (each scan's provenance record is made from it:
  signature.provenance_record, core/provenance.py): the switches behind the record's own choices -- the lean objective,
  pRF_DoG_CSS's power, the precision of a 'levenberg-marquardt' fit (:data:`RESOLVED_SWITCHES`),
  which every fit gets explicitly (:func:`fit_voxel`) -- hold the values the record resolved, a
  caller's explicit choice too. Make the record when the fits start (the driver makes one per
  scan, crossval one per fold, each just before its pool): one worker fits in this process,
  whose switches the fits then read as they are -- and refuses to (RuntimeError, naming the
  switch) where one of them is no longer what the snapshot holds (:meth:`FitPool.collect`).
* :class:`VoxelFit` -- one voxel's result (a NamedTuple): r2, polarAngle, eccentricity, std, the
  parameters and the per-run r as pRFFit reports them, and where the fit has them the library
  HRF (``hrf_index``: hrfType 'GLMsingle library') and which end the nested start kept
  (``nested_start_won``); None for each where the fit has none.

**The fits.** :func:`first_call` is pRF.m's first pRFFit call of a scan (returnPrefit: the
prefit, paramsInfo and concatInfo the voxels' calls get); :func:`fit_voxel` one voxel's pRFFit
with a FitStatic; :func:`fit_task` the default worker function, pRF.m's parfor body for one task
(a few voxels; with the nested start each voxel's Gaussian first, unless the task brings the
voxels' Gaussian fits along). :func:`fit_voxels` runs a scan's voxels in blocks through a pool --
each block's coordinates sorted (``order``), its time series read (``read``), its tasks queued
before the previous block's results are collected -- with callbacks for what a caller does at
each block's turn and with its results (the driver's messages, overlays and canonical model; a
cross-validated fold's results).

**The pool** (:class:`FitPool`): ``n_workers`` 'spawn' processes of a concurrent.futures
ProcessPoolExecutor given the static data -- a FitStatic's stimulus operator arrays and prefits
as memory-mapped files in a temporary folder, its switches set there -- and used for every block
of a scan, or -- one worker -- the calling thread. Their BLAS libraries run one thread each
(``blas_threads``: core/cpus.py worker_start, the processes' initializer, sets
:data:`BLAS_THREAD_VARIABLES` in each process itself before numpy loads there), as the processes
themselves are the parallelism; while processes start, the parent's main script is hidden from
them (:func:`_main_hidden`). Cancel terminates the processes; a worker that dies ends the run
with :data:`BROKEN_POOL_MESSAGE`. Any worker function -- a module-level function
``fn(static, task)``, picklable by reference -- runs through the same pool: ``FitPool(static, n,
worker=fn)`` or ``pool.run(tasks, worker=fn, ...)`` (default :func:`fit_task`); ``static`` may then
be any picklable object (a FitStatic has its arrays memory-mapped and its switches set). The
processes import such a function by its module's name and qualified name: one they cannot
import -- defined in the script run as __main__, which they never run, or a lambda -- is refused
before anything is queued (ValueError: put it in a module of its own); one worker runs it
here.

Every voxel is fitted alone, in the same way, whatever the number of workers -- but one worker
fits in the calling thread with this process' own BLAS threads (several by default on Linux), so
that 1 against N workers could differ at rounding level wherever a BLAS result depends on its
thread count (:class:`FitPool`).
"""

from __future__ import annotations

import concurrent.futures as _cf
import concurrent.futures.process  # noqa: F401  (_cf.process.BrokenProcessPool before any pool)
import contextlib
import dataclasses
import importlib
import multiprocessing
import os
import pickle
import pickletools
import shutil
import sys
import tempfile
from dataclasses import dataclass, field
from typing import Any, NamedTuple, Optional

import numpy as np

from ...core import cpus
from ...core.jobs import Cancelled, check_cancelled
from ...io.matfile import is_empty

__all__ = ["FitStatic", "NestedGaussian", "VoxelFit", "VoxelBlock", "FitPool", "fit_pool",
           "fit_voxel", "fit_task", "first_call", "fit_voxels", "pool_bytes", "FIT_SWITCHES",
           "RESOLVED_SWITCHES", "switch_snapshot", "apply_switches", "changed_switches",
           "BROKEN_POOL_MESSAGE", "BLAS_THREAD_VARIABLES", "NESTED_WON_FIELD"]

#: the environment variables that set the threads of numpy's BLAS library and of numexpr: set in
#: each worker process by the process itself (core/cpus.py worker_start, :class:`FitPool`'s
#: ``blas_threads``)
BLAS_THREAD_VARIABLES = cpus.BLAS_THREAD_VARIABLES
#: the error a worker process that died ends the run with
BROKEN_POOL_MESSAGE = ("(pRF) A worker process of the pRF fits ended unexpectedly (killed, or out "
                       "of memory?): the fits were stopped and nothing was installed")
#: the field of a fit with the port's own nested start (fit.py, "The nested start"): which end
#: the fit kept (1 the nested start's, 0 the usual start's, NaN no nested point)
NESTED_WON_FIELD = "nestedStartWon"
#: Every module switch a pRF fit reads -- (module, name), the module relative to this package --,
#: snapshot by :class:`FitStatic` (:func:`switch_snapshot`) and set in each worker process
#: (:func:`apply_switches`): the switches of MATLAB's behaviour (optim's quad1d sign(0), fit's
#: single-precision 'levenberg-marquardt' and interrogator prefit, models' pRF_DoG_CSS model and
#: power, the stimulus reader's grid), the objective (fit.LEAN_OBJECTIVE), and the tunables whose
#: values can change a fit's path (lean.py's MARGIN and GIVE_UP_AFTER, its cache's size, fit's
#: prefit batch, lsqnonlin's algorithm). Some are never read by a worker's call (the stimulus
#: comes with the static data, the interrogator needs a view): they are carried all the same, so
#: that nobody has to decide which a worker reads. A new module switch of the fits goes here
#: (tests/test_prf_pool.py checks that every uppercase module-level scalar of the package's
#: fitting modules is listed, or named there as a constant) and is classed in
#: analysis/prf/signature.py SWITCH_POLICY (tests/test_prf_signature.py checks). (The settings a
#: scan's provenance record keeps come from its snapshot, as fields 'module_NAME' of a MATLAB
#: struct in d.mrpytoolsProvenance: keep a switch's name plain, without a leading underscore.)
FIT_SWITCHES = (
    (".optim", "MATLAB_QUAD1D"),
    (".optim", "LSQNONLIN_ALGORITHM"),
    (".fit", "LEAN_OBJECTIVE"),
    (".fit", "MATLAB_LM_SINGLE"),
    (".fit", "MATLAB_INTERROGATOR_PREFIT"),
    (".fit", "PREFIT_BATCH"),
    (".models", "DOG_CSS_MODEL"),
    (".models", "DOG_CSS_LITERAL_POWER"),
    (".lean", "MARGIN"),
    (".lean", "GIVE_UP_AFTER"),
    (".lean", "CACHE_ENTRIES"),
    (".stimulus", "MATLAB_STIM_COORDINATES"),
)
_LEAN = __package__ + ".fit.LEAN_OBJECTIVE"
_LM_SINGLE = __package__ + ".fit.MATLAB_LM_SINGLE"
_LITERAL = __package__ + ".models.DOG_CSS_LITERAL_POWER"
#: The switches of :data:`FIT_SWITCHES` behind a :class:`FitStatic`'s own choices -- ``lean``
#: (fit.LEAN_OBJECTIVE), ``literal_power`` (models.DOG_CSS_LITERAL_POWER) and ``double``
#: (fit.MATLAB_LM_SINGLE, which decides the precision of a 'levenberg-marquardt' fit without
#: ``matlab`` only: fit.lm_single_applies) --, keyed as :func:`switch_snapshot` keys them. Every
#: fit gets these choices as values (:func:`fit_voxel`: pRFFit's ``lean``, ``literal_power``,
#: ``double``), so it never reads these switches: the record's snapshot holds its own values in
#: their entries (MATLAB_LM_SINGLE's only where it decides: ``not double``), and one worker does
#: not compare this process' values of them with the snapshot (:meth:`FitPool.collect`).
RESOLVED_SWITCHES = (_LEAN, _LITERAL, _LM_SINGLE)

_NAN_MESSAGE = "(pRFFit) Nan found in tSeries for voxel "


def _quiet(_msg):
    pass


# ==============================================================================================
# the module switches
# ==============================================================================================
def switch_snapshot() -> dict:
    """The current value of every switch of :data:`FIT_SWITCHES` in this process:
    {'<module>.<name>': value} (absolute module names)."""
    out = {}
    for module, name in FIT_SWITCHES:
        mod = importlib.import_module(module, __package__)
        out["%s.%s" % (mod.__name__, name)] = getattr(mod, name)
    return out


def apply_switches(switches):
    """Set the module switches of a snapshot (:func:`switch_snapshot`'s dict) in this process --
    what each worker process does with its FitStatic's before its first fit."""
    for key, value in (switches or {}).items():
        module, _, name = key.rpartition(".")
        setattr(importlib.import_module(module), name, value)


def changed_switches(static) -> list:
    """The module switches whose value in this process is no longer the one ``static``'s snapshot
    holds (a :class:`FitStatic`; anything else: none): (name -- module and switch, as the
    snapshot names them: 'optim.MATLAB_QUAD1D' --, the snapshot's value, this process'
    value), in :data:`FIT_SWITCHES`' order -- leaving out :data:`RESOLVED_SWITCHES`, which no fit
    reads (the record's own values are passed), and any switch the snapshot does not hold. The
    fits in this process (one worker) read this process' switches, worker processes the
    snapshot's: where they differ, 1 and N workers would differ (:meth:`FitPool.collect` refuses
    to fit)."""
    if not isinstance(static, FitStatic):
        return []
    snap = static.switches
    out = []
    for key, value in switch_snapshot().items():
        if key in RESOLVED_SWITCHES or key not in snap:
            continue
        if snap[key] != value:
            out.append((key[len(__package__) + 1:], snap[key], value))
    return out


def _changed_text(changed) -> str:
    """The error of one worker's fits refused (:meth:`FitPool.collect`) for the switches
    :func:`changed_switches` found."""
    which = ", ".join("%s (%r then, %r now)" % c for c in changed)
    return ("(pRF) The module switch%s %s changed after the fits' static data was made "
            "(pool.FitStatic: its snapshot of the switches): with one worker the fits would read "
            "this process' value%s, worker processes the snapshot's -- set %s back, or make the "
            "static data again (run the analysis again)"
            % ("es" if len(changed) > 1 else "", which, "s" if len(changed) > 1 else "",
               "them" if len(changed) > 1 else "it"))


def _worker_problem(fn):
    """Why the worker function ``fn`` cannot run in a pool's worker processes -- or None. Each task
    sends it by reference (pickle: its module's name and its qualified name, imported in the
    process), so a function of the script run as __main__ -- which the processes never import
    (:func:`_main_hidden`) -- or one pickle cannot name (a lambda, a function defined inside
    another) would fail there, the process dying of it: what it is sent with is checked here the
    same way (every object pickle would name, a functools.partial's function included)."""
    try:
        data = pickle.dumps(fn, protocol=2)
    except Exception as e:  # noqa: BLE001  (PicklingError, AttributeError, TypeError)
        return "it cannot be sent to them by reference (%s: %s)" % (type(e).__name__, e)
    for op, arg, _pos in pickletools.genops(data):
        if op.name == "GLOBAL":
            module, _, name = str(arg).partition(" ")
            if module == "__main__":
                return ("%s is defined in the script run as __main__, which they do not import"
                        % name)
    return None


def _check_worker(fn):
    """ValueError where the worker function ``fn`` cannot run in worker processes
    (:func:`_worker_problem`), before anything is queued -- not the broken pool it would end
    in."""
    problem = _worker_problem(fn)
    if problem is not None:
        raise ValueError("(pRF) The worker function %s cannot run in the pool's worker processes: "
                         "%s. Put it in a module of its own that can be imported (a .py file on "
                         "the Python path, imported by the script) and pass it from there -- the "
                         "processes import it by its module's name and qualified name; with one "
                         "worker it runs in this process"
                         % (getattr(fn, "__qualname__", None) or repr(fn), problem))


# ==============================================================================================
# the records
# ==============================================================================================
@dataclass(eq=False)
class NestedGaussian:
    """The port's own nested start (fit.py, "The nested start") in a :class:`FitStatic`: the
    circular Gaussian's fitTypeParams (fit.nested_fit_type_params), its first call's prefit,
    paramsInfo and concatInfo, and its model file, from which each voxel's Gaussian is fitted
    before the model (pRFFit's ``nested``)."""
    fit_type_params: Any
    prefit: Any
    params_info: Any
    concat_info: Any
    model: str = "pRF_gaussian"


@dataclass(eq=False)
class FitStatic:
    """What every per-voxel pRFFit call of a scan or fold shares (pRF.m's parfor broadcast
    variables; module docstring): ``stim`` (a models.StimOperator), ``concat_info``,
    ``prefit`` and ``params_info`` (pRFFit's first call's), ``fit_type_params`` (dispFit off),
    ``frame_period``, ``junk_frames``, ``scan`` (the number pRFFit's messages name),
    ``group_name`` (put into pRFFit's NaN message, which a call without a view leaves without
    it), ``n`` (the voxels of the scan: pRFFit's dispN), ``matlab``, ``model`` (the model file;
    None: the one the parameters name), ``literal_power`` (pRF_DoG_CSS's power as its file writes
    it; None: models.DOG_CSS_LITERAL_POWER now), ``double`` (the fit's model with double
    stimulus products; None: fit.fit_in_double now), ``lean`` (the lean objective; None:
    fit.LEAN_OBJECTIVE now), ``nested`` (a :class:`NestedGaussian`, or None) and ``switches``
    (:func:`switch_snapshot`, taken when the record is made; :func:`apply_switches` sets them in
    each worker process) -- in which the record puts its own ``lean``, ``literal_power`` and
    ``double`` (:data:`RESOLVED_SWITCHES`: fit.LEAN_OBJECTIVE, models.DOG_CSS_LITERAL_POWER and,
    for a 'levenberg-marquardt' fit without ``matlab``, fit.MATLAB_LM_SINGLE = not ``double``),
    so that the snapshot says what the fits use (for a fit of another algorithm, or with
    ``matlab``, MATLAB_LM_SINGLE decides nothing -- its models are single whatever the switch --
    and keeps the switch's value: a ``double=True`` given for such a fit has no switch that
    says it). Picklable; internal (never saved)."""
    stim: Any
    concat_info: Any
    prefit: Any
    params_info: Any
    fit_type_params: Any
    frame_period: Any
    junk_frames: Any = 0.0
    scan: int = 1
    group_name: str = ""
    n: int = 1
    matlab: bool = False
    model: Optional[str] = None
    literal_power: Optional[bool] = None
    double: Optional[bool] = None
    lean: Optional[bool] = None
    nested: Optional[NestedGaussian] = None
    switches: dict = field(default_factory=switch_snapshot)

    def __post_init__(self):
        from . import fit as F
        from . import models as M
        self.matlab = bool(self.matlab)
        self.literal_power = bool(M.DOG_CSS_LITERAL_POWER if self.literal_power is None
                                  else self.literal_power)
        self.double = bool(F.fit_in_double(self.fit_type_params, matlab=self.matlab)
                           if self.double is None else self.double)
        self.lean = bool(F.LEAN_OBJECTIVE if self.lean is None else self.lean)
        # (the snapshot says what the fits use: the choices resolved here -- a caller's explicit
        # value too -- in their switches' entries; a copy: replace() hands the dict on)
        switches = dict(self.switches or {})
        switches[_LEAN] = self.lean
        switches[_LITERAL] = self.literal_power
        if F.lm_single_applies(self.fit_type_params, matlab=self.matlab):
            switches[_LM_SINGLE] = not self.double
        self.switches = switches

    def replace(self, **changes) -> "FitStatic":
        """A copy with ``changes`` (dataclasses.replace: the same switch snapshot -- its entries
        of :data:`RESOLVED_SWITCHES` put again from the copy's own choices)."""
        return dataclasses.replace(self, **changes)

    def gaussian(self) -> "FitStatic":
        """The nested start's circular Gaussian as a FitStatic of its own: its fitTypeParams,
        prefit, paramsInfo, concatInfo and model, everything else this record's (the same
        stimulus operator). ValueError without a nested start."""
        g = self.nested
        if g is None:
            raise ValueError("(pRF) this FitStatic has no nested start (no circular Gaussian)")
        return dataclasses.replace(self, fit_type_params=g.fit_type_params, prefit=g.prefit,
                                   params_info=g.params_info, concat_info=g.concat_info,
                                   model=g.model, nested=None)

    @property
    def prefit_only(self) -> bool:
        """fitTypeParams' prefitOnly (its first value; missing or empty: False)."""
        ftp = self.fit_type_params
        value = None
        if ftp is not None:
            try:
                value = ftp["prefitOnly"] if "prefitOnly" in ftp else None
            except TypeError:
                value = getattr(ftp, "prefitOnly", None)
        if value is None or is_empty(value):
            return False
        a = np.ravel(np.asarray(value, dtype=float))
        return bool(a[0]) if a.size else False


class VoxelFit(NamedTuple):
    """One voxel's fit (:func:`fit_voxel`; pRFFit's fit struct): ``r2``, ``polar_angle``,
    ``eccentricity``, ``std`` (floats, as pRFFit reports them), ``params`` and ``r`` (1-D
    float arrays: the parameters, the per-run correlations), ``hrf_index`` (hrfType
    'GLMsingle library': the voxel's library HRF, 1 to 20, a float; None for the canonical HRF)
    and ``nested_start_won`` (the port's nested start: 1.0 its end kept, 0.0 the usual start's,
    NaN no nested point; None without a nested start). Internal: never saved."""
    r2: float
    polar_angle: float
    eccentricity: float
    std: float
    params: np.ndarray
    r: np.ndarray
    hrf_index: Optional[float] = None
    nested_start_won: Optional[float] = None

    @classmethod
    def of(cls, fit) -> "VoxelFit":
        """The VoxelFit of pRFFit's fit struct ``fit``."""
        return cls(float(fit.r2), float(np.ravel(fit.polarAngle)[0]),
                   float(np.ravel(fit.eccentricity)[0]), float(np.ravel(fit.std)[0]),
                   np.asarray(fit.params, dtype=float).ravel(),
                   np.asarray(fit.r, dtype=float).ravel(),
                   float(np.ravel(fit.hrfIndex)[0]) if "hrfIndex" in fit else None,
                   float(np.ravel(fit[NESTED_WON_FIELD])[0]) if NESTED_WON_FIELD in fit
                   else None)

    def as_nested(self) -> dict:
        """The fit as pRFFit's ``nested`` (the Gaussian's fit of a voxel): its params, hrfIndex
        and r2 (fit.nested_parts)."""
        return {"params": self.params, "hrfIndex": self.hrf_index, "r2": self.r2}


# ==============================================================================================
# the fits
# ==============================================================================================
def first_call(stim, concat_info, fit_type_params, params_info=None, *, scan=1, frame_period,
               junk_frames, matlab=False, model=None, literal_power=None, double=None,
               disp=None, warn=None, progress=None):
    """pRF.m's first pRFFit call of a scan (returnPrefit): the stimulus' extents, the prefit's
    model responses, the paramsInfo and the concatInfo the voxels' calls get -- given the
    concatInfo pRFFit would make itself (``concatInfoIsOwn``: driver.first_fit_concat_info's, or a
    sub-concatenation's: its isConcat kept) and the paramsInfo of the run's constraints. Returns
    pRFFit's fit struct, or None (no stimulus). ``progress``: pRFFit's (called while the prefit
    computes; raise there to cancel)."""
    from .fit import pRFFit
    return pRFFit(None, scan, [], [], [], stim=stim, concatInfo=concat_info,
                  concatInfoIsOwn=True, fitTypeParams=fit_type_params, returnPrefit=True,
                  framePeriod=frame_period, junkFrames=junk_frames, paramsInfo=params_info,
                  matlab=matlab, model=model, literal_power=literal_power, double=double,
                  disp=disp, warn=warn, progress=progress)


def fit_voxel(static, series, x=1.0, y=1.0, z=1.0, *, index=None, nested=None, disp=None,
              warn=None, optim_info=None):
    """One voxel's pRFFit with the static data ``static`` (a :class:`FitStatic`) -- pRF.m's
    per-voxel call: ``series`` the voxel's time series (as read, the frames the static data's
    concatInfo covers), ``x``, ``y``, ``z`` its coordinates (pRFFit's messages), ``index`` its
    place among the scan's voxels (0-based: pRFFit's dispIndex, with dispN the static data's
    ``n``; None: neither), ``nested`` the voxel's circular Gaussian fit for the port's nested
    start (a VoxelFit, pRFFit's fit struct, or a dict with params, hrfIndex and r2; None: the usual
    start only), ``disp`` / ``warn`` pRFFit's messages, ``optim_info`` pRFFit's. Returns a
    :class:`VoxelFit`, or None (pRFFit gave nothing: a NaN in the series)."""
    from .fit import pRFFit
    kw = {}
    if index is not None:
        kw["dispIndex"] = float(index + 1)
        kw["dispN"] = float(static.n)
    if isinstance(nested, VoxelFit):
        nested = nested.as_nested()
    fit = pRFFit(None, static.scan, float(x), float(y), float(z), stim=static.stim,
                 concatInfo=static.concat_info, prefit=static.prefit,
                 fitTypeParams=static.fit_type_params,
                 tSeries=np.asarray(series, dtype=float).reshape(-1, 1),
                 framePeriod=static.frame_period, junkFrames=static.junk_frames,
                 paramsInfo=static.params_info, matlab=static.matlab, model=static.model,
                 literal_power=static.literal_power, double=static.double, lean=static.lean,
                 nested=nested, disp=disp, warn=warn, optim_info=optim_info, **kw)
    return None if fit is None else VoxelFit.of(fit)


def _name_group(msg, group):
    """pRFFit's NaN message names the scan's group -- ``viewGet(v,'groupName')``, which a
    worker's call, without a view, leaves out: put in here."""
    if group and msg.startswith(_NAN_MESSAGE) and " in scan :" in msg:
        return msg.replace(" in scan :", " in scan %s:" % group, 1)
    return msg


def fit_task(static, task):
    """The per-voxel fits of one task (in a worker process or the calling thread): pRF.m's parfor
    body for the voxels ``task`` = (indices (0-based, of the scan's voxels), x, y, z, time series
    rows[, nested]) with the static data ``static`` (a :class:`FitStatic`). Returns (results,
    messages): per voxel None or a :class:`VoxelFit` (only these go back from a worker: a
    prefit-only fit's modelResponse, the whole prefit, stays there), and pRFFit's messages in
    order, ('disp' | 'warn', text) -- the NaN message naming the static data's group. With the
    port's nested start (``static.nested``) each voxel's circular Gaussian is fitted first
    (:meth:`FitStatic.gaussian`) -- quiet: of its warnings only those the model's call for the
    voxel does not give too, before the model's --, then the model from both starts (pRFFit's
    ``nested``); a task's sixth entry, per voxel the Gaussian's fit already made (a dict with
    params, hrfIndex and r2, a VoxelFit, or None), is used instead of fitting it again (the same
    numbers: the same pRFFit call, made once -- crossval's :func:`~.crossval.cross_validate`
    fits each fold's Gaussian once for every model)."""
    if not isinstance(static, FitStatic):
        raise TypeError("(pRF) pool.fit_task fits with static data of the record pool.FitStatic, "
                        "not %s (the static dict of the pRF fits before 2026-12-15 is that "
                        "record now)" % type(static).__name__)
    idx, xs, ys, zs, ts = task[:5]
    given = task[5] if len(task) > 5 else None
    group = static.group_name
    gstatic = static.gaussian() if given is None and static.nested is not None else None
    msgs = []
    out = []
    for k in range(len(idx)):
        series = np.asarray(ts[k], dtype=float).reshape(-1, 1)
        gauss = None
        gauss_warns = []
        if given is not None:
            gauss = given[k]
        elif gstatic is not None:
            gauss = fit_voxel(gstatic, series, xs[k], ys[k], zs[k], index=idx[k], disp=_quiet,
                              warn=gauss_warns.append)
        n_before = len(msgs)
        one = fit_voxel(static, series, xs[k], ys[k], zs[k], index=idx[k], nested=gauss,
                        disp=lambda m: msgs.append(("disp", _name_group(m, group))),
                        warn=lambda m: msgs.append(("warn", m)))
        if gauss_warns:
            # (the Gaussian's warnings before the model's, but only those the model's call for
            # the voxel does not give too -- percentTSeries', the scan-length one --: the voxel's
            # warnings as without the nested start)
            said = {m for kind, m in msgs[n_before:] if kind == "warn"}
            msgs[n_before:n_before] = [("warn", m) for m in dict.fromkeys(gauss_warns)
                                       if m not in said]
        out.append(one)
    return out, msgs


# ==============================================================================================
# the worker processes
# ==============================================================================================
_worker_static = None


def _worker_init(static_file):
    """A worker process' start (after core/cpus.py worker_start, its initializer, set its BLAS
    threads and imported this module): the static data -- a FitStatic's stimulus operator arrays
    and prefits memory-mapped from the pool's files, its module switches set here."""
    global _worker_static
    with open(static_file, "rb") as f:
        static = pickle.load(f)
    if isinstance(static, FitStatic):
        _restore_arrays(static)
        apply_switches(static.switches)
    _worker_static = static


def _call_worker(fn, task):
    """A task in a worker process: ``fn`` (a module-level function, sent by reference) with the
    process' static data."""
    return fn(_worker_static, task)


class _NpyRef:
    """An array saved to a file for the workers (memory-mapped there, read only)."""

    def __init__(self, path):
        self.path = path


class _NpyStim:
    """The stimulus operator (models.StimOperator) saved for the workers: its arrays' files."""

    def __init__(self, paths):
        self.paths = dict(paths)


def _restore_arrays(static):
    from .models import StimOperator
    if isinstance(static.stim, _NpyStim):
        static.stim = StimOperator.from_arrays(
            {name: np.load(path, mmap_mode="r") for name, path in static.stim.paths.items()})
    for pre in (static.prefit, None if static.nested is None else static.nested.prefit):
        if pre is not None and isinstance(pre.get("modelResponse"), _NpyRef):
            pre.modelResponse = np.load(pre.modelResponse.path, mmap_mode="r")


def _static_for_workers(static, folder):
    """A copy of ``static`` (a FitStatic; anything else as it is) whose big arrays are .npy files
    in ``folder``: the stimulus operator's arrays (StimOperator.arrays: the frames, and for a
    double operator the frames in double, written once for all workers; the frames without the
    pixels that are zero in every frame only when the workers' fits use the lean objective -- not
    for a prefit-only run, nor with ``static.lean`` false), the prefit's model responses and, for
    the port's own nested start, the circular Gaussian's prefit's (``static.nested``: as large as
    a 'gaussian' run's prefit -- 0.76 GB with the GLMsingle library's full prefit at 1,244
    frames)."""
    if not isinstance(static, FitStatic):
        return static
    paths = {}
    pruned = static.lean is not False and not static.prefit_only
    for name, arr in static.stim.arrays(pruned=pruned).items():
        path = os.path.join(folder, "stim_%s.npy" % name)
        np.save(path, np.asarray(arr))           # (np.save keeps Fortran order)
        paths[name] = path
    changes = {"stim": _NpyStim(paths)}
    pre = static.prefit
    if pre is not None and "modelResponse" in pre:
        pre2 = pre.copy(deep=False)
        path = os.path.join(folder, "prefitModelResponse.npy")
        np.save(path, np.asarray(pre.modelResponse))
        pre2.modelResponse = _NpyRef(path)
        changes["prefit"] = pre2
    nested = static.nested
    if nested is not None and nested.prefit is not None and "modelResponse" in nested.prefit:
        pre2 = nested.prefit.copy(deep=False)
        path = os.path.join(folder, "nestedPrefitModelResponse.npy")
        np.save(path, np.asarray(nested.prefit.modelResponse))
        pre2.modelResponse = _NpyRef(path)
        changes["nested"] = dataclasses.replace(nested, prefit=pre2)
    return dataclasses.replace(static, **changes)


def pool_bytes(static) -> int:
    """At most the bytes of the arrays a FitPool writes to its temporary folder for ``static`` (a
    FitStatic: :func:`_static_for_workers`), without making any of them: each run's frames and
    its x, y and t, their double copy for a double operator on single frames, for the workers'
    lean objective (not for a prefit-only run, nor with ``static.lean`` false) the indices of the
    pixels kept and the frames without the pixels that are 0 in every frame (at most every
    pixel's, in the operator's precision), the prefit's model responses and the nested start's.
    The files' headers and the pickle of the rest of the static data -- concatInfo, paramsInfo,
    fitTypeParams, the prefit's grid -- add kilobytes (some hundred with the full prefit
    grid)."""
    op = static.stim
    pruned = static.lean is not False and not static.prefit_only
    index_bytes = np.dtype(np.intp).itemsize
    n = 0
    for st in op.stim:
        im = np.asarray(st["im"])
        n += im.nbytes
        for name in ("x", "y", "t"):
            n += int(np.asarray(st[name]).nbytes)
        if op.double and im.dtype == np.float32:
            n += im.size * 8
        if pruned:
            frames = im.shape[-1] if im.ndim else 1
            n += (im.size // max(frames, 1)) * index_bytes
            n += im.size * (8 if op.double else im.itemsize)
    for pre in (static.prefit, None if static.nested is None else static.nested.prefit):
        if pre is not None and "modelResponse" in pre:
            n += int(np.asarray(pre.modelResponse).nbytes)
    return n


@contextlib.contextmanager
def _main_hidden():
    """While worker processes start ('spawn'), keep them from importing the parent's main
    script: an unguarded script would run again in every child (and the GUI's would load Qt
    there), and a script that imports numpy would load it before the child's initializer sets
    its BLAS threads (core/cpus.py worker_start). multiprocessing's spawn preparation reads
    __main__'s __spec__ and __file__ when it starts a process: they are hidden meanwhile.
    ProcessPoolExecutor starts its processes as tasks are submitted, so the submissions run
    inside this (:meth:`FitPool._spawning`)."""
    main = sys.modules.get("__main__")
    saved = {}
    if main is not None:
        for attr in ("__spec__", "__file__"):
            if hasattr(main, attr):
                saved[attr] = getattr(main, attr)
    try:
        if main is not None:
            main.__spec__ = None
            if "__file__" in saved:
                del main.__file__
        yield
    finally:
        if main is not None:
            for k, val in saved.items():
                setattr(main, k, val)


def _spawn_executor(n, static_file, blas_threads=1):
    """A concurrent.futures ProcessPoolExecutor of ``n`` 'spawn' processes (started as tasks
    are submitted). Each starts in core/cpus.py worker_start -- which sets its BLAS threads
    (``blas_threads``; 0 or None: as inherited) in the process itself, before numpy is imported
    there -- and then runs :func:`_worker_init`, named as a string so that this module (and
    numpy) is imported only then. A process that dies breaks it: every pending task then raises
    BrokenProcessPool."""
    return _cf.ProcessPoolExecutor(
        max_workers=n, mp_context=multiprocessing.get_context("spawn"),
        initializer=cpus.worker_start,
        initargs=(blas_threads, "%s:%s" % (__name__, _worker_init.__name__), static_file))


def _end_processes(executor):
    """Terminate an executor's processes now (Cancel, an error) and wait for them to end."""
    terminate = getattr(executor, "terminate_workers", None)    # (Python 3.14)
    procs = list((getattr(executor, "_processes", None) or {}).values())
    executor.shutdown(wait=False, cancel_futures=True)
    if terminate is not None:
        try:
            terminate()
        except Exception:  # noqa: BLE001  (already shut down: the processes below are ended)
            pass
    for p in procs:
        try:
            if p.is_alive():
                p.terminate()
        except Exception:  # noqa: BLE001
            pass
    for p in procs:
        try:
            p.join(5)
            if p.is_alive():
                p.kill()
                p.join(5)
        except Exception:  # noqa: BLE001
            pass


class _Batch:
    """The tasks of one :meth:`FitPool.submit` (a block of voxels) -- their futures, or with one
    worker the tasks themselves, fitted when the batch is collected -- and their results as they
    come in; ``worker`` the function that runs each task (None: :func:`fit_task`)."""

    def __init__(self, tasks, on_done, local, worker=None):
        self.tasks = list(tasks)
        self.on_done = on_done
        self.local = local                  # (one worker: fitted in the collecting thread)
        self.worker = worker
        self.results = [None] * len(self.tasks)
        self.index = {}                     # future -> task number
        self.pending = set()                # futures not taken in yet
        # futures that failed while an earlier batch was collected (the first of them, in task
        # order, raised as soon as this one's collect begins), and the broken pool submit found
        self.failed = []
        self.error = None


class FitPool:
    """The per-voxel fits of one scan (or fold): ``n_workers`` 'spawn' processes (a
    concurrent.futures ProcessPoolExecutor) given the static data -- for a :class:`FitStatic` the
    stimulus operator's arrays and the prefits as memory-mapped files in a temporary folder, and
    its module switches -- and used for every block, or -- one worker -- this thread. ``worker``:
    the function each task runs, ``worker(static, task)`` -- a module-level function (the
    processes import it by its module's name and qualified name: one they cannot import, of the
    script run as __main__ or a lambda, is refused with ValueError before any process starts);
    default :func:`fit_task`; :meth:`submit` and :meth:`run` take one too (refused the same way
    before anything is queued). ``n_tasks_hint``: how many tasks the first block has -- at most
    that many processes start, none for one task (it is fitted in this thread).
    ``blas_threads`` (>= 1): the threads of each process' BLAS library, which each process sets
    itself (core/cpus.py worker_start, its initializer: :data:`BLAS_THREAD_VARIABLES` in its own
    environment before numpy is imported there; this process' environment is never touched); one
    by default: the processes are the parallelism -- with OpenBLAS (Linux; measured in the Claude
    sandbox, 4 CPUs) BLAS threads on top of them made 4 workers ~10x slower, while on the user's
    Mac (Apple M1 Ultra, Accelerate) pinned and default threads were within ~5 % for 1 to 20
    workers --; 0 or None leaves each process' environment as inherited. One worker fits in this
    thread with this process' own BLAS threads (several by default on Linux: OpenBLAS starts one
    per CPU), so 1 against N workers could differ at rounding level wherever a BLAS result
    depends on its thread count: OpenBLAS' float64 dot of 27,456 elements (a 143 x 192 frame's
    pixels) differs between 1 and 4 threads, gemv and gemm at the fits' sizes did not, and the
    fits of 1, 2 and 3 workers in test_pool_gives_the_same_numbers came out equal also with
    OpenBLAS unpinned in the test process (2026-12-03) -- the sandbox's test runs pin
    OPENBLAS_NUM_THREADS=1 in every process, so they cannot show such a difference. :meth:`submit`
    queues a block's tasks and returns at once, :meth:`collect` waits for them -- so the next
    block's tasks can be queued before a block's results are taken in --; :meth:`run` does
    both. A context manager: leaving it ends the processes and removes the folder (so does a
    failure while it starts)."""

    def __init__(self, static, n_workers, n_tasks_hint=None, *, blas_threads=1, worker=None):
        self.static = static
        self.n_workers = int(n_workers)
        self.blas_threads = blas_threads
        self.worker = worker
        self.executor = None
        self.folder = None
        self._n_processes = 0
        self._open = []                     # batches submitted, not collected
        if self.n_workers > 1 and (n_tasks_hint is None or n_tasks_hint > 1):
            n = self.n_workers if n_tasks_hint is None else min(self.n_workers, n_tasks_hint)
            if worker is not None:
                _check_worker(worker)               # (before anything is made or started)
            try:
                self.folder = tempfile.mkdtemp(prefix="mrpy_prf_")
                static_file = os.path.join(self.folder, "static.pkl")
                with open(static_file, "wb") as f:
                    pickle.dump(_static_for_workers(static, self.folder), f,
                                protocol=pickle.HIGHEST_PROTOCOL)
                self.executor = _spawn_executor(n, static_file, blas_threads=blas_threads)
                self._n_processes = n
            except BaseException:
                self.close(terminate=True)
                raise

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close(terminate=exc[0] is not None)
        return False

    def close(self, terminate=False):
        """End the processes -- at once with ``terminate``, else after their tasks --, remove
        the temporary folder and let the static data go (``static``: None -- its prefits, with
        the nested start two of them, 0.76 GB each with the GLMsingle library's full prefit at
        1,244 frames, would stay alive with the pool object until the next scan's pool replaces
        it). A pool is not used after it is closed."""
        executor, self.executor = self.executor, None
        self._open = []
        self.static = None
        try:
            if executor is not None:
                if terminate:
                    _end_processes(executor)
                else:
                    executor.shutdown(wait=True)
        finally:
            if self.folder is not None:
                shutil.rmtree(self.folder, ignore_errors=True)
                self.folder = None

    @contextlib.contextmanager
    def _spawning(self):
        """Around submissions: while the executor may still start processes -- it starts them
        in submit, up to its number --, __main__ hidden (:func:`_main_hidden`); once all have
        started, nothing. (The processes' BLAS threads are set by the processes themselves:
        this process' environment is not touched.)"""
        procs = getattr(self.executor, "_processes", None)
        if isinstance(procs, dict) and len(procs) >= self._n_processes:
            yield
            return
        with _main_hidden():
            yield

    def _worker_of(self, worker):
        """The function a batch's tasks run: ``worker``, else the pool's, else :func:`fit_task`
        (looked up when the batch is made)."""
        if worker is not None:
            return worker
        return self.worker if self.worker is not None else fit_task

    def submit(self, tasks, *, on_done=None, worker=None):
        """Queue ``tasks`` on the processes and return at once: the batch :meth:`collect` takes.
        Each task runs ``worker(static, task)`` (default: the pool's worker, :func:`fit_task`).
        ``on_done(k, result)`` as task k ends -- always in the collecting thread, from
        :meth:`collect` of this batch or of an earlier one (whose last tasks may end after this
        batch's first ones). With one worker the tasks are run when the batch is collected. A
        pool found broken here (a worker died) is reported by collect, where the batch's results
        were awaited. A worker function the processes cannot import (:class:`FitPool`) is refused
        here, before any task is queued (ValueError)."""
        fn = self._worker_of(worker)
        batch = _Batch(tasks, on_done, local=self.executor is None, worker=fn)
        if batch.local:
            return batch
        if fn is not fit_task:
            _check_worker(fn)
        try:
            with self._spawning():
                for k, task in enumerate(batch.tasks):
                    f = self.executor.submit(_call_worker, fn, task)
                    batch.index[f] = k
                    batch.pending.add(f)
        except _cf.process.BrokenProcessPool as e:
            batch.error = e
        self._open.append(batch)
        return batch

    def collect(self, batch, *, cancelled):
        """The results of ``batch``'s tasks in their order, once all have ended. ``cancelled()``
        is polled while waiting (a Cancel terminates the processes and raises
        :class:`~mrpytools.core.jobs.Cancelled`); the ``on_done`` of every batch queued is
        called as its tasks end. A worker's error in one of this batch's tasks is raised here:
        at once when tasks of it failed while an earlier batch was collected (the first of
        them in task order -- the order the tasks are dispatched in --, without waiting for
        the batch's other tasks), else as it comes in; one in a later batch's task when that
        batch is collected: whatever this batch's results lead to comes first, as when the
        batches ran one after the other. A worker that died raises RuntimeError
        (:data:`BROKEN_POOL_MESSAGE`). Either way the processes are terminated. With one worker
        (the tasks run here, reading this process' module switches) a :class:`FitStatic` whose
        snapshot no longer holds this process' switches (:func:`changed_switches`: a switch set
        after the record was made) raises RuntimeError naming them, before any task of the
        batch runs -- worker processes would fit with the snapshot's."""
        if batch.local:
            fn = batch.worker if batch.worker is not None else fit_task
            changed = changed_switches(self.static)
            if changed:
                raise RuntimeError(_changed_text(changed))
            for k, task in enumerate(batch.tasks):
                check_cancelled(cancelled)
                batch.results[k] = fn(self.static, task)
                if batch.on_done is not None:
                    batch.on_done(k, batch.results[k])
            return batch.results
        if self.executor is None:
            raise RuntimeError("(pRF) FitPool.collect: the processes have been ended")
        try:
            if batch.error is not None:
                raise batch.error
            if batch.failed:                # (failed while an earlier batch was collected)
                min(batch.failed, key=batch.index.get).result()
            while batch.pending:
                if cancelled():
                    raise Cancelled()
                watched = set().union(*(b.pending for b in self._open))
                done, _ = _cf.wait(watched, timeout=0.1, return_when=_cf.FIRST_COMPLETED)
                for b in list(self._open):
                    for f in sorted(done & b.pending, key=b.index.get):
                        b.pending.discard(f)
                        if b is not batch and f.exception() is not None:
                            b.failed.append(f)              # (raised by its own collect)
                            continue
                        k = b.index[f]
                        b.results[k] = f.result()           # (this batch's error: raised)
                        if b.on_done is not None:
                            b.on_done(k, b.results[k])
        except _cf.process.BrokenProcessPool as e:
            self.close(terminate=True)
            raise RuntimeError(BROKEN_POOL_MESSAGE) from e
        except BaseException:
            self.close(terminate=True)
            raise
        self._open.remove(batch)
        return batch.results

    def run(self, tasks, *, cancelled, on_done=None, worker=None):
        """The results of ``tasks`` in their order (each ``worker(static, task)``, default the
        pool's: :func:`fit_task`): :meth:`submit`, then :meth:`collect` (Cancel, a worker's
        error, a dead worker: the processes terminated)."""
        try:
            batch = self.submit(tasks, on_done=on_done, worker=worker)
        except BaseException:
            self.close(terminate=True)
            raise
        return self.collect(batch, cancelled=cancelled)


def fit_pool(static, tasks, n_workers, *, cancelled, on_done=None, worker=None):
    """:class:`FitPool` for one list of tasks (the processes end when it returns)."""
    with FitPool(static, n_workers, len(tasks), worker=worker) as pool:
        return pool.run(tasks, cancelled=cancelled, on_done=on_done)


# ==============================================================================================
# a scan's voxels in blocks
# ==============================================================================================
@dataclass(eq=False)
class VoxelBlock:
    """One block of a scan's voxels in :func:`fit_voxels`: its place among the voxels
    (``start``, ``end``: 0-based, ``end`` excluded), its coordinates in the block's order
    (``order``'s; copies: the voxels' own arrays are reordered at the block's turn), its time
    series (``series``: voxels x frames, as ``read`` gave them), its tasks and the batch they
    were queued as; or the error reading or queueing it raised, raised at the block's turn."""
    start: int
    end: int
    x: Any = None
    y: Any = None
    z: Any = None
    series: Any = None
    tasks: Any = None
    batch: Any = None
    error: Any = None


def fit_voxels(pool, x, y, z, read, *, cancelled, block_size, chunk, order=None, rows=None,
               nested=None, on_fitted=None, on_turn=None, on_results=None):
    """A scan's voxels (``x``, ``y``, ``z``: 1-based float arrays, reordered in place block by
    block) fitted in blocks of ``block_size`` through ``pool`` (a :class:`FitPool`), ``chunk``
    voxels a task -- pRF.m's block loop (driver.py's per scan, and per fold of its
    cross-validated mode).

    The processes never wait for a block's turn: block k+1 is read ahead -- its coordinates
    sorted into copies (``order(x, y, z)``: the permutation; None keeps them), its time series
    read (``read(x, y, z)`` -> voxels x frames), its tasks queued (:meth:`FitPool.submit`: (indices,
    x, y, z, series rows)) -- before block k's results are collected, one block ahead (two blocks'
    time series in memory at most). What shows happens in the old order all the same: at block
    k's turn its voxels reordered (``x``, ``y``, ``z`` -- until then a block's voxels are in their
    order before sorting, as a caller may read them meanwhile), ``on_turn(block)`` (a
    :class:`VoxelBlock`), block k+1 read ahead, block k collected, ``on_results(block, results)``
    (per task the worker's (results, messages), in task order), and only then block k+1's turn.
    ``on_fitted(count)`` as tasks end: the voxels whose fits have ended, whatever their block.
    ``cancelled()`` is polled at each block and while waiting (:class:`Cancelled`; a block's
    error -- reading it, queueing it -- is raised at its turn).

    Two hooks change what the tasks carry -- the block's time series as read stays the
    block's ``series`` (for ``on_turn`` / ``on_results``: a cross-validated fold evaluates its
    held-out runs from them): ``rows(series)`` -> the rows the tasks give the workers, one per
    voxel (a fold's training frames: crossval.CVFold.train_series; None: the series as read), and
    ``nested(indices)`` -> per voxel of a task (its 0-based indices among the voxels) its
    circular Gaussian's fit for the port's nested start -- the task's sixth entry, which
    :func:`fit_task` uses instead of fitting the Gaussian again (a fold's Gaussian fits, made
    first: crossval.cross_validate's flow; None: tasks of five entries)."""
    n = x.size
    fitted = [0]

    def on_done(k, _res, tasks):
        fitted[0] += len(tasks[k][0])
        if on_fitted is not None:
            on_fitted(fitted[0])

    def read_ahead(start):
        check_cancelled(cancelled)                  # (Cancel acts at once: not kept)
        blk = VoxelBlock(start, min(start + block_size, n))
        try:
            sl = slice(blk.start, blk.end)
            if order is None:
                blk.x, blk.y, blk.z = x[sl].copy(), y[sl].copy(), z[sl].copy()
            else:
                perm = order(x[sl], y[sl], z[sl])
                blk.x, blk.y, blk.z = x[sl][perm], y[sl][perm], z[sl][perm]
            blk.series = read(blk.x, blk.y, blk.z)
            fit_rows = blk.series if rows is None else rows(blk.series)
            idx = np.arange(blk.start, blk.end)
            blk.tasks = []
            for c in range(0, idx.size, chunk):
                sel = slice(c, min(c + chunk, idx.size))
                task = (idx[sel], blk.x[sel], blk.y[sel], blk.z[sel], fit_rows[sel])
                if nested is not None:
                    task += (list(nested(idx[sel])),)
                blk.tasks.append(task)
            blk.batch = pool.submit(blk.tasks, on_done=lambda k, res, tasks=blk.tasks:
                                    on_done(k, res, tasks))
        except Exception as e:  # noqa: BLE001  (raised at the block's turn)
            blk.error = e
        return blk

    ahead = read_ahead(0) if n else None
    for _block_start in range(0, n, block_size):
        check_cancelled(cancelled)
        blk, ahead = ahead, None
        if blk.error is not None:
            raise blk.error
        x[blk.start:blk.end] = blk.x
        y[blk.start:blk.end] = blk.y
        z[blk.start:blk.end] = blk.z
        if on_turn is not None:
            on_turn(blk)
        if blk.end < n:
            ahead = read_ahead(blk.end)             # (queued before this block is collected)
        results = pool.collect(blk.batch, cancelled=cancelled)
        if on_results is not None:
            on_results(blk, results)
        del blk, results                            # (this block's time series let go)
