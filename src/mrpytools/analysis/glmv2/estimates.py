"""GLM_v2's estimates of a set of voxels (Plugin/GLM_v2/newGlmAnalysis/getEstimates.m): the
parameter estimates of the stored analysis, their standard errors, the estimated responses
(hdr = model x betas) and, for the contrasts of ``params``, the contrast estimates, responses and
standard errors. glmPlot and the analysis driver use it; it reads ``d`` only (no mlr: messages
go to the ``warn`` callable, or mlr.warn).

Fixed on purpose: with ``componentsCombination`` 'Or', more than one component tested and more
than one contrast, MATLAB reshapes the contrast standard errors twice (getEstimates.m:199 and
208), which interleaves the contrasts' components (contrast 1 gets the standard errors of
contrast 2's components): the error bars no longer belong to the estimates they are drawn on.
The port reshapes them once; ``fix_contrast_ste_order=False`` reproduces MATLAB. The standard
errors of an analysis computed with effective degrees of freedom (getGlmStatistics'
default for a concatenation) use the estimates' covariance it stored (``d.noiseModel``), the
one its s2 belongs to; MATLAB's analyses have none and get MATLAB's (X'X)^-1.
"""

from __future__ import annotations

import numpy as np

from ...io.matfile import MatStruct, is_empty
from .design import compute_normal_equations
from .numerics import as_index_list, mrem, row

__all__ = ["get_estimates"]


def _warn(warn):
    if warn is not None:
        return warn
    from ...core.mlr import mlr
    return mlr.warn


def _not_defined(s, name) -> bool:
    return not isinstance(s, (MatStruct, dict)) or name not in s or is_empty(s[name])


def _scalar(x) -> float:
    return float(np.asarray(x, dtype=float).ravel()[0])


def _flag(s, name) -> bool:
    if _not_defined(s, name):
        return False
    return bool(np.all(np.asarray(s[name], dtype=float) != 0))


def _cls(*arrays):
    """MATLAB's class of a result: single if any operand is single."""
    return np.float32 if any(np.asarray(a).dtype == np.float32 for a in arrays) else np.float64


def _mm(a, b):
    """``a*b`` with MATLAB's class rule (a double matrix times single gives single)."""
    t = _cls(a, b)
    return np.asarray(a, dtype=t) @ np.asarray(b, dtype=t)


def _five_d(a):
    """d.ehdr / ehdrste as (x, y, z, EVs, components): files drop trailing singleton dims."""
    a = np.asarray(a)
    return a.reshape(a.shape + (1,) * (5 - a.ndim)) if a.ndim < 5 else a


def _gather(vol5, lin, dims):
    """``permute(v,[4 5 1 2 3]); v(:,:,indices)``: the voxels at 1-based column-major linear
    indices of the (x, y, z) volume, as (EVs, components, voxels)."""
    idx = np.asarray(lin, dtype=np.int64) - 1
    xs, ys, zs = np.unravel_index(idx, tuple(int(x) for x in dims), order="F")
    return np.transpose(vol5[xs, ys, zs], (1, 2, 0))


def _beta_covariance(d, scm, warn):
    """The covariance of the estimates over s2: MATLAB's ``invCovEVs`` (computeNormalEquations of
    the design without its empty components), or -- for an analysis whose statistics used the
    effective degrees of freedom -- the OLS sandwich (X'X)^-1 X'VX (X'X)^-1 getGlmStatistics
    stored in ``d.noiseModel.betaCovariance``, with which its s2 (RSS/trace(RV)) goes."""
    model = d.get("noiseModel") if "noiseModel" in d else None
    if isinstance(model, (MatStruct, dict)) and "betaCovariance" in model \
            and not is_empty(model["betaCovariance"]):
        cov = np.atleast_2d(np.asarray(model["betaCovariance"], dtype=float))
        if cov.shape == (scm.shape[1], scm.shape[1]):
            return cov
        _warn(warn)(f"(getEstimates) d.noiseModel.betaCovariance is {cov.shape[0]}x"
                    f"{cov.shape[1]} for a design of {scm.shape[1]} columns: using inv(X'X)")
    inv_cov_evs, _ = compute_normal_equations(scm, warn=warn)
    return inv_cov_evs


def get_estimates(d, params=None, indices=None, *, warn=None, fix_contrast_ste_order=True):
    """``[estimates, outputIndices] = getEstimates(d, params, indices)``: estimates at voxels
    given as an n x 3 array of [x y s] subscripts or a vector of linear indices into the volume
    (both 1-based; a 1 x 3 vector is one voxel's subscripts).

    ``d``: the analysis' d (ehdr, s2 -- or ehdrste for older analyses --, scm, hrf / actualhrf,
    nhdr, nHrfComponents, emptyEVcomponents, tr, dim, acquisitionDelay, estimation/design
    supersampling, and ``noiseModel`` when getGlmStatistics used the effective degrees of
    freedom: the standard errors are then sqrt(s2 * diag(c Sigma c')) with Sigma its
    betaCovariance -- the OLS sandwich (X'X)^-1 X'VX (X'X)^-1 that goes with its s2 =
    RSS/trace(RV) -- instead of MATLAB's (X'X)^-1); ``params``: the analysis' params (contrasts,
    componentsToTest, componentsCombination, covCorrection; a ``componentsCombination`` field
    marks GLM_v2 params).

    Returns ``(estimates, outputIndices)``: the voxels that have estimates (non-NaN s2), as
    1-based linear indices, and a MatStruct with ``contrastBetas`` / ``contrastBetaSte``
    (contrasts x components x voxels), ``contrastHdr`` / ``contrastHdrSte`` (samples x contrasts
    x voxels; all None without contrasts), ``betas`` / ``betaSte`` (EVs x components x voxels),
    ``hdr`` / ``hdrSte`` (samples x EVs x voxels, exact zeros set to NaN as MATLAB does), the
    stored bootstrap intervals when the analysis has them, and ``time`` (1 x samples: the
    response's sample times, ``rem(acquisitionDelay,tr) + tr*(0:n-1)`` with tr the frame period
    over the supersampling). ``(None, None)`` for indices in a wrong format (with MATLAB's
    warning). The correlated-noise standard errors (params.covCorrection with
    autoCorrelationParameters) are not ported yet: NotImplementedError."""
    if params is None:
        params = MatStruct()
    elif not isinstance(params, MatStruct):
        params = MatStruct(dict(params))
    else:
        params = params.copy(deep=False)
    d = d.copy(deep=False)
    dims = [int(x) for x in np.asarray(d.dim, dtype=float).ravel()[:3]]

    ind = np.asarray(indices, dtype=float)
    if ind.ndim == 2 and ind.shape[1] == 3:
        subs = ind.astype(np.int64)
        if np.any(subs < 1) or np.any(subs > np.asarray(dims)[None, :]):
            raise IndexError("(getEstimates) Out of range subscript.")
        lin = (subs[:, 0] + dims[0] * (subs[:, 1] - 1)
               + dims[0] * dims[1] * (subs[:, 2] - 1)).astype(np.int64)
    elif ind.ndim <= 1 or (ind.ndim == 2 and 1 in ind.shape):
        lin = ind.ravel().astype(np.int64)
    else:
        _warn(warn)("(getEstimates) Wrong voxel indices format")
        return None, None
    n_voxels = lin.size

    if _not_defined(d, "estimationSupersampling"):
        d.estimationSupersampling = 1.0
    if _not_defined(d, "designSupersampling"):
        d.designSupersampling = 1.0
    if _not_defined(d, "acquisitionDelay"):
        d.acquisitionDelay = _scalar(d.tr) / 2

    ehdr = _five_d(d.ehdr)
    betas = _gather(ehdr, lin, dims)                              # (EVs, components, voxels)
    no_value = np.isnan(betas[0, 0, :]) if betas.size else np.zeros(n_voxels, dtype=bool)

    if _not_defined(d, "actualhrf"):
        if _not_defined(d, "hrf"):
            hrf = np.eye(betas.shape[1])
            params.componentsToTest = np.ones((1, betas.shape[1]))
        else:
            hrf = np.asarray(d.hrf, dtype=float)
    else:
        hrf = np.asarray(d.actualhrf, dtype=float)
    hrf = hrf.reshape(-1, 1) if hrf.ndim == 1 else hrf
    hrf_length = hrf.shape[0]
    if _not_defined(d, "nHrfComponents"):
        d.nHrfComponents = float(hrf.shape[1])
    n_hdr = int(round(_scalar(d.nhdr)))
    d_n_comp = int(round(_scalar(d.nHrfComponents)))
    glm_v2 = "componentsCombination" in params
    if glm_v2:
        n_components = d_n_comp * n_hdr
        n_hrf_components = d_n_comp
    else:
        n_components = n_hdr
        n_hrf_components = 1

    extended_hrf = np.kron(np.eye(n_hdr), hrf)
    betas = np.transpose(betas, (1, 0, 2)).reshape(n_components, n_voxels, order="F")
    empty = None if _not_defined(d, "emptyEVcomponents") else as_index_list(d.emptyEVcomponents)
    if empty is None:
        hdr = _mm(extended_hrf, betas)
        non_empty = None
    else:
        non_empty = [k for k in range(d_n_comp * n_hdr) if k not in set(empty)]
        extended_hrf = extended_hrf[:, non_empty]
        hdr = _mm(extended_hrf, betas[non_empty, :])
    betas = np.transpose(betas.reshape((n_hrf_components, n_hdr, n_voxels), order="F"), (1, 0, 2))
    hdr = hdr.reshape((hrf_length, n_hdr, n_voxels), order="F")

    # estimate std error (see e.g. Seber & Lee, Linear Regression Analysis, 1977, p42,67)
    hdr_ste = np.full(hdr.shape, np.nan)
    beta_ste = None
    s2 = None
    inv_cov_evs = None
    cov_correction = _flag(params, "covCorrection")
    if not _not_defined(d, "s2"):
        scm = np.asarray(d.scm, dtype=float)
        if empty is not None:                         # remove empty components if any
            scm = scm[:, [k for k in range(scm.shape[1]) if k not in set(empty)]]
        inv_cov_evs = _beta_covariance(d, scm, warn)
        s2_vol = np.asarray(d.s2)
        s2_vol = s2_vol.reshape(s2_vol.shape + (1,) * (3 - s2_vol.ndim))
        xs, ys, zs = np.unravel_index(lin - 1, tuple(dims), order="F")
        s2 = s2_vol[xs, ys, zs]                       # permute(d.s2(indices),[2 3 1])
        if cov_correction and not _not_defined(d, "autoCorrelationParameters"):
            raise NotImplementedError("(getEstimates) covCorrection (standard errors corrected "
                                      "for correlated noise) not ported yet")
        # OLS
        diag_inv = np.diag(inv_cov_evs)
        if empty is not None:
            bs = np.full(n_hrf_components * n_hdr, np.nan)
            bs[non_empty] = diag_inv
        else:
            bs = diag_inv
        bs = bs.reshape((n_hrf_components, n_hdr), order="F").T            # (EVs, components)
        beta_ste = np.repeat(bs[:, :, None], n_voxels, axis=2)
        hs = np.diag((extended_hrf @ inv_cov_evs) @ extended_hrf.T)
        hdr_ste = np.repeat(hs.reshape((hrf_length, n_hdr), order="F")[:, :, None], n_voxels,
                            axis=2)
        t = _cls(s2)
        with np.errstate(invalid="ignore"):
            beta_ste = np.sqrt((beta_ste * s2[None, None, :]).astype(t))
            hdr_ste = np.sqrt((hdr_ste * s2[None, None, :]).astype(t))
        no_value = np.isnan(s2)
    elif not _not_defined(d, "ehdrste") and betas.shape[0] == _five_d(d.ehdrste).shape[3] \
            and betas.shape[1] == _five_d(d.ehdrste).shape[4]:
        beta_ste = _gather(_five_d(d.ehdrste), lin, dims)
        for v in range(n_voxels):
            # assuming that components of the HRF are independent
            hdr_ste[:, :, v] = np.sqrt((hrf ** 2) @ (np.asarray(beta_ste[:, :, v],
                                                                dtype=float) ** 2).T)
    if beta_ste is None:
        # MATLAB errors here (betaSte undefined): no standard errors
        beta_ste = np.full(betas.shape, np.nan)

    est = MatStruct()
    est.contrastBetas = None
    est.contrastBetaSte = None
    est.contrastHdr = None
    est.contrastHdrSte = None
    if not _not_defined(params, "contrasts"):
        contrasts = np.atleast_2d(np.asarray(params.contrasts, dtype=float))
        components_to_test = np.asarray(params.componentsToTest, dtype=float).reshape(1, -1) \
            if glm_v2 and not _not_defined(params, "componentsToTest") else None
        if contrasts.shape[1] != betas.shape[0]:
            _warn(warn)(f"(getEstimate) The number of columns in the contrast vector should "
                        f"equal the number of EVs ({betas.shape[0]})")
        elif glm_v2 and (components_to_test is None or components_to_test.size != d_n_comp):
            _warn(warn)("(getEstimate) The number of EV components to test is misspecified")
        else:
            n_contrasts = contrasts.shape[0]
            if glm_v2:
                hdr_contrasts = np.kron(contrasts, hrf @ np.diag(components_to_test.ravel()))
                combination = str(params.componentsCombination)
                if combination == "Add":
                    extended_contrasts = np.kron(contrasts, components_to_test)
                elif combination == "Or":
                    extended_contrasts = np.kron(contrasts, np.diag(components_to_test.ravel()))
                    extended_contrasts = extended_contrasts[np.any(extended_contrasts != 0,
                                                                   axis=1), :]
                else:
                    raise ValueError(f"(getEstimates) unknown componentsCombination "
                                     f"'{combination}'")
            else:
                hdr_contrasts = contrasts
                extended_contrasts = contrasts
            b = np.transpose(betas, (1, 0, 2)).reshape(n_components, n_voxels, order="F")
            if non_empty is not None:
                extended_contrasts = extended_contrasts[:, non_empty]
                hdr_contrasts = hdr_contrasts[:, non_empty]
                contrast_betas = _mm(extended_contrasts, b[non_empty, :])
                contrast_hdr = _mm(hdr_contrasts, b[non_empty, :]).reshape(
                    (hrf_length, n_contrasts, n_voxels), order="F")
            else:
                contrast_betas = _mm(extended_contrasts, b)
                contrast_hdr = _mm(hdr_contrasts, b).reshape((hrf_length, n_contrasts,
                                                              n_voxels), order="F")

            def per_contrast(x):          # permute(reshape(x,[],nContrasts,nVoxels),[2 1 3])
                x = np.asarray(x)
                # ([] cannot be inferred from a size of 0: of no voxel, the leading dimension is
                # the rest of x's -- a contrast's rows, or its components when x is per
                # contrast already -- over the contrasts)
                lead = int(np.prod(x.shape[:-1])) // n_contrasts if n_voxels == 0 else -1
                return np.transpose(x.reshape((lead, n_contrasts, n_voxels), order="F"),
                                    (1, 0, 2))

            contrast_beta_ste = np.full(contrast_betas.shape, np.nan)
            contrast_hdr_ste = np.full(contrast_hdr.shape, np.nan)
            reshaped_already = False
            if s2 is not None:
                cdiag = np.diag((extended_contrasts @ inv_cov_evs) @ extended_contrasts.T)
                hdiag = np.diag((hdr_contrasts @ inv_cov_evs) @ hdr_contrasts.T)
                with np.errstate(invalid="ignore"):
                    contrast_beta_ste = np.sqrt(np.outer(cdiag, s2).astype(_cls(s2)))
                    contrast_hdr_ste = np.sqrt(np.outer(hdiag, s2).astype(_cls(s2)).reshape(
                        (hrf_length, n_contrasts, n_voxels), order="F"))
                contrast_beta_ste = per_contrast(contrast_beta_ste)
                reshaped_already = True
            elif not _not_defined(d, "contrastSte") and extended_contrasts.shape[0] == \
                    _five_d(d.contrastSte).shape[3] * _five_d(d.contrastSte).shape[4]:
                contrast_beta_ste = _gather(_five_d(d.contrastSte), lin, dims)

            contrast_betas = per_contrast(contrast_betas)
            if not (reshaped_already and fix_contrast_ste_order):
                # MATLAB quirk (getEstimates.m:208): the standard errors computed from s2 were
                # reshaped at line 199 already; doing it again interleaves the contrasts'
                # components when there are several of each (fixed by default)
                contrast_beta_ste = per_contrast(contrast_beta_ste)
            keep = ~no_value
            est.contrastBetas = contrast_betas[:, :, keep]
            est.contrastBetaSte = contrast_beta_ste[:, :, keep]
            est.contrastHdr = contrast_hdr[:, :, keep]
            est.contrastHdrSte = contrast_hdr_ste[:, :, keep]

    keep = ~no_value
    output_indices = lin[keep]
    est.betas = betas[:, :, keep]
    est.betaSte = beta_ste[:, :, keep]
    # set any null estimate to NaN
    hdr = np.where(hdr == 0, np.nan, hdr)
    hdr_ste = np.where(hdr_ste == 0, np.nan, hdr_ste)
    est.hdr = hdr[:, :, keep]
    est.hdrSte = hdr_ste[:, :, keep]

    # confidence intervals stored by a bootstrap analysis (made in MATLAB)
    if "ehdrBootstrapCIs" in d:
        cis = _gather(_five_d(d.ehdrBootstrapCIs), output_indices, dims)
        est.bootstrapBetaCIs = cis
        if not _not_defined(d, "contrastBootstrapCIs") and "contrasts" in d \
                and "contrasts" in params and np.array_equal(
                    np.asarray(d.contrasts, dtype=float), np.asarray(params.contrasts,
                                                                     dtype=float)):
            est.bootstrapContrastCIs = _gather(_five_d(d.contrastBootstrapCIs), output_indices,
                                               dims)
        else:
            est.bootstrapContrastCIs = np.full(np.shape(est.contrastBetas) if
                                               est.contrastBetas is not None else (0, 0), np.nan)

    # time vector
    tr = _scalar(d.tr) / max(_scalar(d.estimationSupersampling),
                             _scalar(d.designSupersampling))
    est.time = row(mrem(_scalar(d.acquisitionDelay), tr) + tr * np.arange(hrf_length))
    return est, output_indices
