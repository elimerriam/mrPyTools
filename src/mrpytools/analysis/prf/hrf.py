"""The hemodynamic response functions of pRFv2's pRFFit.m: ``getCanonicalHRF``, ``getGammaHRF``,
``thisGamma`` (also pRFGUI.m's, for its Display HDR button) and ``rmHrfTwogammas`` (copied
from vistasoft into pRFFit.m) -- transcribed with MATLAB's order of operations, so that the
HRFs equal MATLAB's to rounding (validation/prffit_check.m, part A).

Numbers follow MATLAB's: a time vector is ``0:sampleRate:lengthInSeconds`` (:func:`mlab.mcolon`,
bit for bit), ``round`` is MATLAB's (:func:`mlab.mround`); vectors are 1-D float arrays here
(MATLAB's rows). Pure numpy: no mlr, no view (pRFFit's worker calls use these).
"""

from __future__ import annotations

import math

import numpy as np

from ...io.matfile import MatStruct
from ...mlab import mcolon, mround

__all__ = ["this_gamma", "get_gamma_hrf", "rm_hrf_twogammas", "get_canonical_hrf",
           "thisGamma", "getGammaHRF", "rmHrfTwogammas", "getCanonicalHRF"]


def _field(p, name, default=None):
    """``p.(name)`` of a MatStruct or dict (None/default when missing)."""
    if isinstance(p, dict):
        return p.get(name, default)
    return p.get(name, default) if hasattr(p, "get") else getattr(p, name, default)


def _scalar(x) -> float:
    return float(np.asarray(x, dtype=float).ravel()[0])


def _factorial(n: float) -> float:
    """MATLAB ``factorial(n)`` of a scalar: ``prod(1:n)`` as a double (Inf above 170); MATLAB's
    error for a negative or non-integer n."""
    if n != n or n < 0 or n != math.floor(n):
        raise ValueError("N must be a matrix of non-negative integers.")
    if n > 170:
        return float("inf")
    return float(math.factorial(int(n)))


def this_gamma(time, amplitude, timelag, offset, tau, exponent) -> np.ndarray:
    """``gammafun = thisGamma(time,amplitude,timelag,offset,tau,exponent)`` (pRFFit.m and
    pRFGUI.m): a gamma function of ``round(exponent)``, zero before ``timelag``, scaled to run
    from 0 to 1 (when it is not constant), times ``amplitude`` plus ``offset``."""
    time = np.asarray(time, dtype=float).ravel()
    exponent = float(mround(_scalar(exponent)))
    timelag, tau = _scalar(timelag), _scalar(tau)
    amplitude, offset = _scalar(amplitude), _scalar(offset)
    d = time - timelag
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        # (((time-timelag)/tau).^(exponent-1).*exp(-(time-timelag)/tau))./(tau*factorial(exponent-1))
        gammafun = ((d / tau) ** (exponent - 1) * np.exp(-d / tau)) / (tau * _factorial(exponent - 1))
    # negative values of time are set to zero, so that the function always starts at zero
    gammafun[d < 0] = 0
    # normalize the amplitude (MATLAB's max/min leave NaN out)
    if gammafun.size:
        finite = gammafun[~np.isnan(gammafun)]
        if finite.size:
            mx, mn = finite.max(), finite.min()
            if (mx - mn) != 0:
                gammafun = (gammafun - mn) / (mx - mn)
    return amplitude * gammafun + offset


def get_gamma_hrf(time, p) -> np.ndarray:
    """``fun = getGammaHRF(time,p)``: ``thisGamma(time,1,p.timelag,p.offset,p.tau,p.exponent)/100``,
    minus the second gamma ``thisGamma(time,p.amplitudeRatio,p.timelag2,p.offset2,p.tau2,
    p.exponent2)/100`` when ``p.diffOfGamma`` (MATLAB's ``if``: false for ``[]``, None here; the
    second gamma's fields are then not read, and may be [] as pRFGUI leaves them)."""
    fun = this_gamma(time, 1, _field(p, "timelag"), _field(p, "offset"), _field(p, "tau"),
                     _field(p, "exponent")) / 100
    if _truthy(_field(p, "diffOfGamma", _MISSING)):
        fun = fun - this_gamma(time, _field(p, "amplitudeRatio"), _field(p, "timelag2"),
                               _field(p, "offset2"), _field(p, "tau2"),
                               _field(p, "exponent2")) / 100
    return fun


_MISSING = object()


def _truthy(x) -> bool:
    """MATLAB's ``if x`` for a scalar: an empty value ([], None here) is false; a missing field
    (``_MISSING``) is MATLAB's error."""
    if x is _MISSING:
        raise KeyError("Reference to non-existent field 'diffOfGamma'.")
    if x is None:
        return False
    a = np.asarray(x)
    if a.size == 0:
        return False
    return bool(np.all(a != 0))


def rm_hrf_twogammas(t, params=None) -> np.ndarray:
    """``h = rmHrfTwogammas(t,params)`` (vistasoft, Glover 1999, copied into pRFFit.m):
    ``gamma1 - dip*gamma2`` with ``params = [peak1 fwhm1 peak2 fwhm2 dip]`` (default ``[5.4 5.2
    10.8 7.35 0.35]``). MATLAB returns no value -- an error in the caller -- when peak1 or fwhm1
    is 0: ValueError here."""
    t = np.asarray(t, dtype=float).ravel()
    if params is None or np.size(params) == 0:
        params = [5.4, 5.2, 10.8, 7.35, 0.35]
    params = np.asarray(params, dtype=float).ravel()
    peak1, fwhm1, peak2, fwhm2, dip = (float(v) for v in params[:5])
    if peak1 == 0 or fwhm1 == 0:
        raise ValueError("[rmHrfTwogammas]: zero params (MATLAB: Output argument \"h\" not "
                         "assigned a value)")
    log2 = math.log(2)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        alpha1 = peak1 ** 2 / fwhm1 ** 2 * 8 * log2
        beta1 = fwhm1 ** 2 / peak1 / 8 / log2
        gamma1 = (t / peak1) ** alpha1 * np.exp(-(t - peak1) / beta1)
        if peak2 > 0 and fwhm2 > 0:
            alpha2 = peak2 ** 2 / fwhm2 ** 2 * 8 * log2
            beta2 = fwhm2 ** 2 / peak2 / 8 / log2
            gamma2 = (t / peak2) ** alpha2 * np.exp(-(t - peak2) / beta2)
        else:
            dist = np.abs(t - peak2)
            gamma2 = (dist.min() == dist).astype(float) if dist.size else dist
    return gamma1 - dip * gamma2


def get_canonical_hrf(params, sample_rate) -> MatStruct:
    """``hrf = getCanonicalHRF(params,sampleRate)``: ``hrf.time = 0:sampleRate:
    params.lengthInSeconds`` and ``hrf.hrf`` -- :func:`get_gamma_hrf` normalised to a maximum of
    1 (``params.function`` 'getGammaHRF', the default) or :func:`rm_hrf_twogammas` of
    ``params.params`` ('rmHrfTwoGammas', not normalised). Another function name stops MATLAB in
    the debugger (keyboard): ValueError here. ``time`` and ``hrf`` are (1, n) rows."""
    time = mcolon(0, _scalar(sample_rate), _scalar(_field(params, "lengthInSeconds"))).ravel()
    function = _field(params, "function")
    if function is None:
        function = "getGammaHRF"
    if function == "rmHrfTwoGammas":
        h = rm_hrf_twogammas(time, _field(params, "params"))
    elif function == "getGammaHRF":
        h = get_gamma_hrf(time, params)
        finite = h[~np.isnan(h)]
        with np.errstate(divide="ignore", invalid="ignore"):
            h = h / (finite.max() if finite.size else np.nan)
    else:
        raise ValueError(f"(prFFit:getCanonicalHRF) Unknown canonical function: {function}")
    return MatStruct(time=time.reshape(1, -1), hrf=np.asarray(h, dtype=float).reshape(1, -1))


# MATLAB's names
thisGamma = this_gamma
getGammaHRF = get_gamma_hrf
rmHrfTwogammas = rm_hrf_twogammas
getCanonicalHRF = get_canonical_hrf
