function export_check(sessionDir)
% export_check.m
%
%   usage: export_check([sessionDir])
%  purpose: MATLAB side of the validation of mrpytools' File > Import / Export
%           (src/mrpytools/edit/exports.py, edit/imports.py, render/basespace.py, io/tiff.py).
%           Writes <this folder>/reference_export.mat for tests/test_export_reference.py:
%           A. imwrite of a fixed RGB uint8 image ('Compression','none' and the default) and of
%              a double image: the files' bytes, imfinfo and what imread reads back;
%           with the example session, on a view of the Averages group's scan 1 with the group's
%           corAnal.mat loaded (read only) and installed in memory, the current overlay co, the
%           ROI lV1 of mrLastView.mat and the bases anat01_mr_0050 and the left flat:
%           B. mrExport2SR of co into the volume base and into the flat base (header, header
%              bytes, slices / all of the data, NaN count, sum);
%           C. mlrExportROI of lV1 with the volume base and with the flat base (header, the
%              voxels set);
%           D. mrSliceExport (GLM_v2's Export Images) of two axial slices of the volume base,
%              rotated 90 degrees: the per-slice images and the montage MATLAB wrote;
%           E. mlrExportForAnalysis, whose two dialogs are answered by stand-ins put on the path
%              for the call only (mrParamsDialog: the dialog's defaults with fullTimeSeries 0,
%              roi 1, roiFullTimeSeries 1 and pRFAnalysis 0 -- MATLAB's code reads that field
%              whatever the analysis, and only a pRF analysis' dialog has it; uiputfile: a file
%              in the temporary folder): the saved structure and the file's MAT header;
%           F. importOverlay (into the analysis in memory: it saves nothing) of an image in the
%              scan's space (two frames) and of an image on an oblique grid of its own
%              (resampled through its sform): the overlays' names, params, range, clip,
%              colormap, three slices of their data, and the images' headers (the data are a
%              formula the Python test repeats).
%           Read-only for the session: every file goes to a temporary folder, deleted at the end,
%           and nothing is saved into the session (no saveSession, no analysis or ROI file); the
%           figure mrSliceExport opens is closed again. Run it with mrLoadRet not running. Needs
%           the Statistics Toolbox (nanmean: the flat map's voxel size) and the Image Processing
%           Toolbox (montage). A part that fails is recorded with its error message and the
%           Python tests of that part skip with it. ref.meta (referenceMeta.m) records the
%           MATLAB version, the mrTools commit, the date and the arguments for
%           validation/reference_manifest.json. The comparisons need the same corAnal.mat (its
%           size and date are recorded).
%
%   example:
%     addpath(genpath('~/proj/mrTools')); addpath ~/proj/mrPyTools/validation
%     export_check('~/data/s001720171026')

if nargin < 1, sessionDir = '~/data/s001720171026'; end
metaArgs = {sessionDir};
sessionDir = expandHome(sessionDir);
thisDir = fileparts(mfilename('fullpath'));
origDir = pwd;
tmpDir = tempname;
mkdir(tmpDir);
oldFigs = findall(0, 'Type', 'figure');
cleanupObj = onCleanup(@() cleanUp(origDir, tmpDir, oldFigs));

global MLR
if ~isempty(MLR) && isfield(MLR, 'views') && any(~cellfun(@isempty, MLR.views))
  error('(export_check) Please quit mrLoadRet first (mrQuit), then run export_check again.');
end

ref = struct;
ref.meta = referenceMeta(mfilename, metaArgs);
ref.matlabVersion = version;
ref.date = datestr(now);
ref.sessionDir = sessionDir;
ref.prefs = struct;
prefNames = {'interpMethod', 'niftiFileExtension', 'corticalDepthBins', 'defaultPrecision', ...
             'colorBlending', 'baseNaNsColor'};
for i = 1:length(prefNames)
  ref.prefs.(prefNames{i}) = mrGetPref(prefNames{i});
end
niftiExt = ref.prefs.niftiFileExtension;
if isempty(niftiExt), niftiExt = '.img'; end

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% A. imwrite: the tags and bytes of an RGB uint8 TIFF, and im2uint8 of a double image
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
t = struct('error', '');
try
  rng(20261125, 'twister');
  img = uint8(randi([0 255], 37, 361, 3));
  t.img = img;
  f = fullfile(tmpDir, 'none.tif');
  imwrite(img, f, 'tif', 'Compression', 'none');
  t.noneBytes = readBytes(f);
  t.noneInfo = cleanInfo(imfinfo(f));
  f = fullfile(tmpDir, 'default.tif');
  imwrite(img, f, 'tif');
  t.defaultBytes = readBytes(f);
  t.defaultInfo = cleanInfo(imfinfo(f));
  dimg = rand(5, 7, 3);
  dimg(1,1,1) = NaN; dimg(2,2,2) = 1.7; dimg(3,3,3) = -0.2;
  dimg(4,4,1) = 0.5/255; dimg(5,5,2) = 254.5/255; dimg(1,2,3) = 1.5/255;
  f = fullfile(tmpDir, 'double.tif');
  imwrite(dimg, f, 'tif');
  t.doubleIn = dimg;
  t.doubleOut = imread(f);
catch err
  t.error = err.message;
end
ref.tiff = t;

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% the view: Averages scan 1, the stored corAnal (in memory), lV1, the volume and the flat base
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
cd(sessionDir);
v = newView;
viewNum = viewGet(v, 'viewNum');
v = viewSet(v, 'curGroup', viewGet(v, 'groupNum', 'Averages'));
v = viewSet(v, 'curScan', 1);
corAnalFile = fullfile(sessionDir, 'Averages', 'corAnal', 'corAnal.mat');
d = dir(corAnalFile);
ref.corAnalFile = struct('bytes', d.bytes, 'datenum', d.datenum);
s = load(corAnalFile);
v = viewSet(v, 'newAnalysis', s.corAnal);
clear s
v = viewSet(v, 'curOverlay', 1);
l = load(fullfile(sessionDir, 'mrLastView.mat'), 'view');
v = viewSet(v, 'newROI', l.view.ROIs(1));
clear l
v = viewSet(v, 'currentROI', 1);
v = loadAnat(v, 'anat01_mr_0050.nii', fullfile(sessionDir, 'Anatomy'));
volBase = viewGet(v, 'currentBase');
v = loadAnat(v, 'x0017b_left_WM_Flat_77_44_114_Rad45.hdr', fullfile(sessionDir, 'Anatomy'));
flatBase = viewGet(v, 'currentBase');
ref.view = struct;
ref.view.group = 'Averages';
ref.view.scan = 1;
ref.view.overlayName = viewGet(v, 'overlayName');
ref.view.roiName = viewGet(v, 'roiName');
ref.view.volBaseName = viewGet(v, 'baseName', volBase);
ref.view.flatBaseName = viewGet(v, 'baseName', flatBase);
ref.view.flatRotate = viewGet(v, 'rotate');
ref.view.flatCorticalDepth = viewGet(v, 'corticalDepth', flatBase);

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% B. mrExport2SR into the volume base and into the flat base
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
ex = struct;
v = viewSet(viewGet(viewNum, 'view'), 'curBase', volBase);
ex.volRotate = viewGet(v, 'rotate');
ex.vol = exportOverlay(viewNum, fullfile(tmpDir, 'overlay_vol.img'), niftiExt, [80 160 240]);
v = viewSet(viewGet(viewNum, 'view'), 'curBase', flatBase);
ex.flat = exportOverlay(viewNum, fullfile(tmpDir, 'overlay_flat.img'), niftiExt, []);

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% C. mlrExportROI with the volume base and with the flat base
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
v = viewSet(viewGet(viewNum, 'view'), 'curBase', volBase);
ex.roiVol = exportROI(v, fullfile(tmpDir, 'roi_vol.nii'));
v = viewSet(viewGet(viewNum, 'view'), 'curBase', flatBase);
ex.roiFlat = exportROI(v, fullfile(tmpDir, 'roi_flat.nii'));
ref.export = ex;

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% D. mrSliceExport (Export Images) of two axial slices of the volume base, rotated 90 degrees
%    (MATLAB crops with basedims(1) for the columns and basedims(2) for the rows, which fits
%    this 224 x 320 x 320 anatomy's axial slices only when they are rotated by 90)
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
im = struct('error', '');
try
  v = viewSet(viewGet(viewNum, 'view'), 'curBase', volBase);
  v = viewSet(v, 'sliceOrientation', 'axial');
  v = viewSet(v, 'rotate', 90);
  v = viewSet(v, 'curOverlay', 1);
  im.rotate = viewGet(v, 'rotate');
  im.sliceIndex = viewGet(v, 'baseSliceIndex');
  im.sliceOrientation = viewGet(v, 'sliceOrientation');
  im.curSlice = viewGet(v, 'curSlice');
  im.basedims = viewGet(v, 'basedims');
  im.imrange = [0.1 0.9 0 1];
  im.sliceList = [100 160];
  im.scanList = 1;
  im.nRows = 1;
  fname = fullfile(tmpDir, 'Images', 'image.tif');
  mrSliceExport(v, im.imrange, im.sliceList, fname, im.nRows, im.scanList);
  im.images = cell(1, length(im.sliceList));
  for k = 1:length(im.sliceList)
    im.images{k} = imread(fullfile(tmpDir, 'Images', sprintf('im_%02d_%02d.tif', 1, im.sliceList(k))));
  end
  im.montage = imread(fname);
  im.montageInfo = cleanInfo(imfinfo(fname));
catch err
  im.error = err.message;
end
closeNewFigures(oldFigs);
ref.images = im;

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% E. mlrExportForAnalysis, its dialogs answered by stand-ins on the path for the call only
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
fa = struct('error', '');
global gExportCheck
gExportCheck = struct;
gExportCheck.params = struct('fullTimeSeries', 0, 'roi', 1, 'roiFullTimeSeries', 1, ...
                             'pRFAnalysis', 0);
gExportCheck.putFile = fullfile(tmpDir, 'forAnalysis.mat');
fa.params = gExportCheck.params;
shadowDir = fullfile(tmpDir, 'standins');
writeStandIns(shadowDir);
addpath(shadowDir);
clear mrParamsDialog uiputfile
try
  v = viewGet(viewNum, 'view');
  mlrExportForAnalysis(v, []);
  removeStandIns(shadowDir);
  fa.matHeader = readMatHeader(gExportCheck.putFile);
  o = load(gExportCheck.putFile);
  fa.output = o.output;
  clear o
catch err
  removeStandIns(shadowDir);
  fa.error = err.message;
end
clear global gExportCheck
ref.forAnalysis = fa;

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% F. importOverlay (in memory) of an image in scan space and of one on an oblique grid
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
imp = struct;
imp.slices = [10 27 45];
imp.formula = 'single(mod(x + 2*y + 3*z + 5*frame, 17) - 4), x y z 1-based voxel numbers';
try
  v = viewGet(viewNum, 'view');
  h1 = viewGet(v, 'niftiHdr', 1);
  dims = viewGet(v, 'scanDims', 1);
  d1 = cat(4, formulaImage(dims, 1), formulaImage(dims, 2));
  f1 = fullfile(tmpDir, 'scanov.nii');
  cbiWriteNifti(f1, d1, h1);
  imp.scanDims = dims;
  imp.scan = importCase(viewNum, f1, struct('scanlist', 1, 'frameList', [1 2], ...
      'useSform', 0, 'interpMethod', 'nearest', 'nameFrame1', 'Frame 1', ...
      'nameFrame2', 'Frame 2'), imp.slices);
catch err
  imp.scan = struct('error', err.message);
end
try
  v = viewGet(viewNum, 'view');
  M = [3 0.3 0 10; -0.2 3 0 20; 0 0 2.5 5; 0 0 0 1];
  sov = viewGet(v, 'scanSform', 1) * M;
  h2 = cbiCreateNiftiHeader;
  h2 = cbiSetNiftiQform(h2, sov);
  h2 = cbiSetNiftiSform(h2, sov);
  imp.obliqueDims = [50 60 18];
  imp.obliqueM = M;
  d2 = formulaImage(imp.obliqueDims, 1);
  f2 = fullfile(tmpDir, 'sformov.nii');
  cbiWriteNifti(f2, d2, h2, 'float32');
  imp.oblique = importCase(viewNum, f2, struct('scanlist', 1, 'frameList', 1, ...
      'useSform', 1, 'interpMethod', 'nearest', 'nameFrame1', 'resampled'), imp.slices);
catch err
  imp.oblique = struct('error', err.message);
end
ref.importOverlay = imp;

deleteView(viewGet(viewNum, 'view'));
cd(origDir);
outName = fullfile(thisDir, 'reference_export.mat');
% plain save (v7): mrpytools cannot read HDF5/-v7.3 files
save(outName, 'ref', '-v7');
disp(sprintf('(export_check) wrote %s', outName));

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
function r = exportOverlay(viewNum, pathstr, niftiExt, slices)
% mrExport2SR, then what it wrote (all of the data when slices is empty)
r = struct('error', '');
try
  mrExport2SR(viewNum, pathstr);
  fn = sprintf('%s%s', stripext(pathstr), niftiExt);
  [d, h] = cbiReadNifti(fn);
  r.file = fn;
  r.hdr = h;
  r.headerBytes = readHeaderBytes(fn);
  r.dims = size(d);
  r.slices = slices;
  if isempty(slices)
    r.data = d;
  else
    r.data = d(:, :, slices);
  end
  r.nansum = sum(double(d(~isnan(d))));
  r.nnan = nnz(isnan(d));
catch err
  r.error = err.message;
end

function r = exportROI(v, fn)
% mlrExportROI (the cell form: a char file name fails its count check), then what it wrote
r = struct('error', '');
try
  mlrExportROI(v, {fn});
  [d, h] = cbiReadNifti(fn);
  r.hdr = h;
  r.headerBytes = readHeaderBytes(fn);
  r.dims = size(d);
  r.set = find(d(:) > 0.5);
  r.values = unique(d(:));
  r.raw = unique(cbiReadNifti(fn, [], 'native'));
catch err
  r.error = err.message;
end

function r = importCase(viewNum, fn, p, slices)
% importOverlay with the given params (no dialog), then the overlays it installed
r = struct('error', '');
try
  v = viewGet(viewNum, 'view');
  n0 = viewGet(v, 'numberofOverlays');
  [~, name, ext] = fileparts(fn);
  p.pathname = fn;
  p.filename = [name ext];
  [v, pOut] = importOverlay(v, p);
  n1 = viewGet(v, 'numberofOverlays');
  r.niiPrefix = readBytes(fn, 352);
  r.paramsIn = p;
  r.params = pOut;
  r.overlays = {};
  for o = n0+1:n1
    ov = viewGet(v, 'overlay', o);
    q = struct;
    q.name = ov.name;
    q.range = ov.range;
    q.clip = ov.clip;
    q.colormap = ov.colormap;
    q.alpha = ov.alpha;
    q.colormapType = ov.colormapType;
    q.function = ov.function;
    q.interrogator = ov.interrogator;
    q.reconcileFunction = ov.reconcileFunction;
    q.params = ov.params;
    data = double(ov.data{1});
    q.dataSize = size(data);
    q.slices = data(:, :, slices);
    q.nansum = sum(data(~isnan(data)));
    q.nnan = nnz(isnan(data));
    r.overlays{end+1} = q;
  end
catch err
  r.error = err.message;
end

function d = formulaImage(dims, frame)
[x, y, z] = ndgrid(1:dims(1), 1:dims(2), 1:dims(3));
d = single(mod(x + 2*y + 3*z + 5*frame, 17) - 4);

function b = readBytes(f, n)
fid = fopen(f, 'r');
if nargin < 2
  b = fread(fid, inf, 'uint8=>uint8');
else
  b = fread(fid, n, 'uint8=>uint8');
end
fclose(fid);

function b = readHeaderBytes(fn)
% the 348 bytes of the NIfTI header (of the .hdr of a pair)
[p, n, e] = fileparts(fn);
if strcmp(e, '.img'), fn = fullfile(p, [n '.hdr']); end
b = readBytes(fn, 348);

function s = readMatHeader(f)
fid = fopen(f, 'r');
s = fread(fid, 116, 'char=>char')';
fclose(fid);

function info = cleanInfo(info)
info = rmfield(info, intersect(fieldnames(info), {'Filename', 'FileModDate'}));

function writeStandIns(d)
% the stand-ins for mlrExportForAnalysis' two dialogs
mkdir(d);
fid = fopen(fullfile(d, 'mrParamsDialog.m'), 'w');
fprintf(fid, 'function params = mrParamsDialog(paramsInfo, varargin)\n');
fprintf(fid, '%% export_check''s stand-in: the defaults with the answers in gExportCheck.params\n');
fprintf(fid, 'global gExportCheck\n');
fprintf(fid, 'params = mrParamsDefault(paramsInfo);\n');
fprintf(fid, 'f = fieldnames(gExportCheck.params);\n');
fprintf(fid, 'for i = 1:length(f)\n');
fprintf(fid, '  params.(f{i}) = gExportCheck.params.(f{i});\n');
fprintf(fid, 'end\n');
fclose(fid);
fid = fopen(fullfile(d, 'uiputfile.m'), 'w');
fprintf(fid, 'function [filename, pathname, filterindex] = uiputfile(varargin)\n');
fprintf(fid, '%% export_check''s stand-in: the file in gExportCheck.putFile\n');
fprintf(fid, 'global gExportCheck\n');
fprintf(fid, '[p, n, e] = fileparts(gExportCheck.putFile);\n');
fprintf(fid, 'filename = [n e];\n');
fprintf(fid, 'pathname = [p filesep];\n');
fprintf(fid, 'filterindex = 1;\n');
fclose(fid);

function removeStandIns(d)
if ~isempty(strfind(path, d))
  rmpath(d);
end
clear mrParamsDialog uiputfile

function closeNewFigures(oldFigs)
newFigs = setdiff(findall(0, 'Type', 'figure'), oldFigs);
for i = 1:length(newFigs)
  try
    set(newFigs(i), 'CloseRequestFcn', 'closereq');
    delete(newFigs(i));
  catch
  end
end

function cleanUp(origDir, tmpDir, oldFigs)
cd(origDir);
removeStandIns(fullfile(tmpDir, 'standins'));
closeNewFigures(oldFigs);
if exist(tmpDir, 'dir')
  rmdir(tmpDir, 's');
end

function p = expandHome(p)
if ~isempty(p) && p(1) == '~'
  p = fullfile(getenv('HOME'), p(2:end));
end
