"""GLM_v2's GLM analysis (mrTools/mrLoadRet/Plugin/GLM_v2/newGlmAnalysis), the computational
core: the HRF models (:mod:`.hrf`), the design matrix and its helpers (:mod:`.design`), the
statistics (:mod:`.statistics`, with the noise model of a concatenation's preprocessing that
gives the effective degrees of freedom -- the default; ``rdf_mode='matlab'`` is MATLAB's), the
multiple-testing adjustments and p-value transforms (:mod:`.adjust`) and the estimates glmPlot
reads (:mod:`.estimates`); MATLAB arithmetic helpers in :mod:`.numerics`.

Everything here runs in an analysis' compute stage (notes/05, "An analysis runs in three
stages") -- no mlr, view_get or Qt when the ``disp`` / ``warn`` callables (and getGlmStatistics'
``precision``) are passed -- except the HRF models' own dialogs, which only open when called
with ``default_params`` off (glmAnalysisGUI's call, in the GUI thread). The dialogs of the
analysis (glmAnalysisGUI and its scan, EV, test and advanced-statistics dialogs) are in
``.dialogs``; the driver (glmAnalysis's prepare / compute / install) is written on top of these
functions.

Not ported yet (each raises NotImplementedError naming the option): correlated-noise correction
(covCorrection), spatial smoothing, the saturation correction (nonLinearityCorrection), the
residual bootstrap, TFCE and hrfFslFlobs (both need FSL); MATLAB's own permutation tests error
(computeRandP is undefined).
"""

from .adjust import (FDR_ASSUMPTIONS, FDR_METHODS, FWE_METHODS, MULTISTAGE_STEP_UP_OUTPUTS,
                     TEST_OUTPUTS, TRUE_NULLS_ESTIMATION_METHODS, convert_statistic,
                     estimate_number_true_h0, fdr_adjust, fwe_adjust, linear_step_up_fdr,
                     transform_statistic)
from .design import (compute_normal_equations, convert_old_glm_params, make_contrast_names,
                     make_design_matrix, stim_cell2mat, test_design_matrix)
from .estimates import get_estimates
from .hrf import (HRF_MODELS, MODEL_HRF_THRESHOLD, disp_model_hrf, feval_hrf, get_model_hrf,
                  hrf_boxcar, hrf_deconvolution, hrf_double_gamma, model_hrf_figure)
from .numerics import mr_downsample, mrem
from .statistics import (OR_T_STATISTICS, RDF_MODES, PreprocessingNoiseModel, f_to_p,
                         get_glm_statistics, noise_model_statistics, preprocessing_noise_model,
                         t_equivalent_of_f, t_to_p, t_upper_quantile)

__all__ = ["hrf_double_gamma", "hrf_boxcar", "hrf_deconvolution", "get_model_hrf",
           "model_hrf_figure", "disp_model_hrf", "feval_hrf", "HRF_MODELS", "MODEL_HRF_THRESHOLD",
           "make_design_matrix", "stim_cell2mat", "test_design_matrix", "make_contrast_names",
           "compute_normal_equations", "convert_old_glm_params", "get_glm_statistics", "t_to_p",
           "f_to_p", "t_equivalent_of_f", "t_upper_quantile", "OR_T_STATISTICS", "RDF_MODES",
           "PreprocessingNoiseModel", "preprocessing_noise_model", "noise_model_statistics",
           "transform_statistic", "convert_statistic", "fdr_adjust", "fwe_adjust",
           "estimate_number_true_h0", "linear_step_up_fdr", "FDR_METHODS", "FWE_METHODS",
           "TRUE_NULLS_ESTIMATION_METHODS", "FDR_ASSUMPTIONS", "TEST_OUTPUTS",
           "MULTISTAGE_STEP_UP_OUTPUTS", "get_estimates", "mr_downsample", "mrem"]
from .rois import get_rois_box, load_scan_rois, read_box_voxels  # noqa: E402,F401
