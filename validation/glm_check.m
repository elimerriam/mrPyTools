function glm_check(sessionPath)
% glm_check.m
%
%   usage: glm_check('~/dataLocal/CB_data/CBPatient4_7T_20240228_scan3/CBPatient4_20240228_scan3')
%  purpose: MATLAB side of the mrpytools GLM validation. Runs the real mrTools functions that
%           eventRelatedGlm runs -- loadScan, getStimvol, hrfDiffGamma, makeglm, getr2 and
%           getGlmContrast -- on the event-related example session and writes
%           <this folder>/reference_glm.mat for tests/test_glm_reference.py.
%
%           It deliberately does NOT call eventRelatedGlm itself, because that would save a
%           glmAnal.mat into your session directory. Everything numeric here still comes from
%           mrTools' own code, so it is a true reference.
%
%           Only a few slices are analysed (SLICES below), which keeps it to a minute or two;
%           that is plenty to catch any discrepancy, since every voxel is independent.
%
%           Needs mrTools and mgl on the path. ref.meta (referenceMeta.m) records the MATLAB
%           version, the mrTools commit, the date and the arguments for
%           validation/reference_manifest.json.
%
%   example:
%     addpath(genpath('~/proj/mrTools')); addpath(genpath('~/proj/mgl'));
%     addpath ~/proj/mrPyTools/validation
%     glm_check('~/dataLocal/CB_data/CBPatient4_7T_20240228_scan3/CBPatient4_20240228_scan3')

if ieNotDefined('sessionPath')
  sessionPath = '~/dataLocal/CB_data/CBPatient4_7T_20240228_scan3/CBPatient4_20240228_scan3';
end

GROUP   = 'Concatenation';
SCAN    = 1;
SLICES  = [13 26 40];          % 1-based; the Python test compares exactly these
HDRLEN  = 25;                  % seconds, as in the stored erAnal
VARNAME = 'location_x_orientation';

thisDir = fileparts(mfilename('fullpath'));
startDir = pwd;
cd(sessionPath);

ref = struct;
ref.meta = referenceMeta(mfilename, {sessionPath});
ref.matlabVersion = version;
ref.date = datestr(now);
ref.sessionPath = sessionPath;
ref.group = GROUP;
ref.scan = SCAN;
ref.slices = SLICES;
ref.hdrlenSeconds = HDRLEN;
ref.varname = VARNAME;

v = newView;
v = viewSet(v, 'curGroup', viewGet(v, 'groupNum', GROUP));
v = viewSet(v, 'curScan', SCAN);

% --- the hrf, exactly as eventRelatedGlm builds it -----------------------------------------
hrfParams.description = 'hrfDiffGamma';
hrfParams.x = 6; hrfParams.y = 16; hrfParams.z = 6;
hrfParams.stimDur = 0.01; hrfParams.incDeriv = 0;
tr = viewGet(v, 'framePeriod', SCAN);
ref.tr = tr;
ref.hrfParams = hrfParams;
ref.hrf = hrfDiffGamma(tr, hrfParams);

hrfParamsD = hrfParams; hrfParamsD.incDeriv = 1;
ref.hrfWithDeriv = hrfDiffGamma(tr, hrfParamsD);

% --- the stimulus variable eventRelatedGlm would pass to getStimvol ------------------------
scanParams.scan = sprintf('%i: %s', SCAN, viewGet(v, 'description', SCAN));
scanParams.description = sprintf('Event related analysis of %s: %i', GROUP, SCAN);
scanParams.hdrlen = HDRLEN;
scanParams.preprocess = '';
scanParams.taskNum = 1;
scanParams.segmentNum = 1;
scanParams.varname = VARNAME;

% --- design matrix (no data loaded: sliceNum = 0) ------------------------------------------
d0 = loadScan(v, SCAN, [], 0);
d0.supersampling = 1;
d0.impulse = 0;
d0 = getStimvol(d0, scanParams);
ref.stimvol = d0.stimvol;
ref.stimNames = d0.stimNames;
d0 = makeglm(d0, ref.hrf);
ref.scm = d0.scm;
ref.nhdr = d0.nhdr;
ref.hdrlen = d0.hdrlen;
ref.simulatedhrf = d0.simulatedhrf;

% --- per-slice fits ------------------------------------------------------------------------
contrast = [1 -1 1 -1];        % orientation, collapsed over location
ref.contrast = contrast;
for i = 1:length(SLICES)
  s = SLICES(i);
  disp(sprintf('(glm_check) slice %i of %i', i, length(SLICES)));
  d = loadScan(v, SCAN, [], [s s], 'double');
  d.supersampling = 1;
  d.impulse = 0;
  d.stimvol = d0.stimvol;
  d.stimNames = d0.stimNames;
  d = makeglm(d, ref.hrf);

  dr = getr2(d, 0);
  ref.ehdr{i}    = dr.ehdr;
  ref.ehdrste{i} = dr.ehdrste;
  ref.r2{i}      = dr.r2;

  % one contrast, expanded over the hrf components exactly as eventRelatedGlm does
  nhr = size(ref.hrf, 2);
  c = zeros(size(contrast) * nhr);
  for h = 1:nhr
    c(h:nhr:end, h:nhr:end) = contrast;
  end
  dc = getGlmContrast(d, c);
  ref.cEhdr{i} = dc.ehdr;
  ref.cEhdrste{i} = dc.ehdrste;
  ref.cR2{i} = dc.r2;
end

cd(startDir);
outName = fullfile(thisDir, 'reference_glm.mat');
% plain save (v7): mrpytools cannot read HDF5/-v7.3 files, and this one is only a few MB
save(outName, 'ref', '-v7');
disp(sprintf('(glm_check) wrote %s', outName));
