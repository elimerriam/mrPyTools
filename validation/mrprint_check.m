function mrprint_check(sessionDir)
% mrprint_check.m
%
%   usage: mrprint_check(sessionDir)
%  purpose: MATLAB side of the validation of mrpytools' File > Print... (src/mrpytools/plot/
%           mrprint.py, the Image Processing Toolbox morphology in render/imgproc.py, upSample
%           and upBlur in io/flat.py). Writes <this folder>/reference_mrprint.mat for
%           tests/test_mrprint_reference.py:
%           A. the pieces mrPrint's smoothed ROI outlines are made of, on fixed images:
%              getnhood and getsequence of strel('disk',R) (R = 3, 4, 5, 8, 32) and
%              strel('square',W) (W = 2, 3, 4); imdilate, imerode, imfill(...,'holes') and bwperim
%              of a fixed binary image; upSample and upBlur of a fixed image (1 and 2 levels);
%              which blur, upConv and corrDn MATLAB runs (MEX or M-file: without a compiled
%              upConv -- none for Apple Silicon -- upSample's 'zero' edges become upConv.m's
%              reflected ones);
%           B. getROIPerimeterRGB -- mrPrint.m's subfunction, copied for the calls into a
%              temporary function file -- on synthetic ROIs on a view of the example session's
%              left flat base: upsampling factors 1, 2 and 4, filledPerimeter 1 and 0, line widths
%              1, 2, 1.5, 0 (with filledPerimeter 0 and 1) and 1.25 (strel('square',2.5): an
%              error), an ROI as mask, a non-square image;
%           C. mrPrint itself, in mrLoadRet's window (opened by mrOpenWindow from the temporary
%              folder, as export_check part D, set up by the script and deleted afterwards), on
%              the left flat base, on the volume base anat01_mr_0050 and on a non-square flat
%              base made in memory from the left flat (all its rows, columns 50-299, not
%              rotated), group Averages scan 1, the stored corAnal (installed in memory),
%              overlay ph, ROI lV1 of mrLastView.mat (selected) and a second ROI made of the
%              half of lV1's voxels with the smaller first coordinate: the default options
%              (mrPrint(v,'useDefault=1')) and options given through a stand-in mrParamsDialog
%              (on the path for those calls only; it records the dialog's rows and answers as
%              if the given values had been entered: they become the rows' defaults before
%              mrParamsDefault, so a row contingent on one follows it) -- upsampled images
%              that are not NaN (maskType 'None', the volume), whichROIisMask cases MATLAB
%              errors on (roiSmooth off, upsampled, a number past the last ROI, the non-square
%              flat) --, each 'Print figure' harvested -- the image's CData, the ROI lines, the
%              labels, the title, the colour bar (Location, Limits, Ticks, TickLabels, Color,
%              Title, the colormap), the figure's colour -- or the error mrPrint stopped with;
%              and the window's showROIs and labelROIs (mrOpenWindow's 'all perimeter', 1).
%           Read-only for the session: nothing is saved into it (no saveSession, no
%           mrLastView.mat: the window is deleted, never closed through mrQuit); a folder
%           mrTools makes in it as a side effect is removed again if it is empty, anything else
%           new there is reported; the figures are closed; ~/.mrDefaults.mat, which
%           mrOpenWindow saves, is put back as it was -- deleted if the check made it -- and
%           MATLAB's preferences in memory (the global mrDEFAULTS) are cleared. mrErrorDlg is a
%           stand-in that raises its error during the script (mrTools' own stops in the
%           debugger when the verbose preference is 'No'). Run it with mrLoadRet not running.
%           Needs the Image Processing Toolbox (mrPrint's roiSmooth). A part that fails is
%           recorded with its error message and its Python tests skip with it. ref.meta
%           (referenceMeta.m) records the MATLAB version and the mrTools commit for
%           validation/reference_manifest.json.
%
%   example (the example session's folder):
%     addpath(genpath('~/proj/mrTools')); addpath ~/proj/mrPyTools/validation
%     mrprint_check('<example session>')

if nargin < 1
  error('(mrprint_check) usage: mrprint_check(sessionDir), the example session''s folder');
end
metaArgs = {sessionDir};
sessionDir = expandHome(sessionDir);
thisDir = fileparts(mfilename('fullpath'));
origDir = pwd;
% an absolute path: the script changes folder and comes back to the session with cd(sessionDir)
cd(sessionDir);
sessionDir = pwd;
cd(origDir);
tmpDir = tempname;
mkdir(tmpDir);
oldFigs = findall(0, 'Type', 'figure');
sessionBefore = dirNames(sessionDir);
prefsFile = mrDefaultsFilename;
prefsExisted = isfile(prefsFile);
prefsBytes = readBytesIfFile(prefsFile);
cleanupObj = onCleanup(@() cleanUp(origDir, tmpDir, oldFigs, sessionDir, sessionBefore, ...
                                   prefsFile, prefsExisted, prefsBytes));

global MLR
if ~isempty(MLR) && isfield(MLR, 'views') && any(~cellfun(@isempty, MLR.views))
  error('(mrprint_check) Please quit mrLoadRet first (mrQuit), then run mrprint_check again.');
end

ref = struct;
ref.meta = referenceMeta(mfilename, metaArgs);
ref.matlabVersion = version;
ref.date = datestr(now);
ref.sessionDir = sessionDir;
ref.prefs = struct;
% (colorNames feeds color2RGB's list, the roiColor popup of mrPrint's dialog)
prefNames = {'interpMethod', 'corticalDepthBins', 'colorBlending', 'baseNaNsColor', ...
             'selectedROIColor', 'roiCorticalDepthDisplayRatio', 'roiContourWidth', ...
             'graphWindow', 'colorNames'};
for i = 1:length(prefNames)
  ref.prefs.(prefNames{i}) = mrGetPref(prefNames{i});
end
ref.which = struct('blur', which('blur'), 'upBlur', which('upBlur'), ...
                   'upSample', which('upSample'), 'upConv', which('upConv'), ...
                   'corrDn', which('corrDn'), 'strel', which('strel'));
ref.exist = struct('upConv', exist('upConv'), 'corrDn', exist('corrDn')); %#ok<EXIST>
ref.computer = computer;

% mrTools' mrErrorDlg stops in the debugger (keyboard) when the verbose preference is 'No', and
% no try/catch catches that: a stand-in that raises the error instead is on the path for the
% whole script, so that a case mrErrorDlg ends is recorded with its message and the rest runs
errorStubDir = fullfile(tmpDir, 'errorstub');
writeErrorStub(errorStubDir);
addpath(errorStubDir);
clear mrErrorDlg
fprintf('(mrprint_check) mrErrorDlg raises an error during this script (stand-in in %s)\n', ...
        errorStubDir);

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% A. strel, imdilate, imerode, imfill, bwperim; upSample, upBlur
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
m = struct('error', '');
try
  m.diskRadii = [3 4 5 8 32];
  m.disks = cell(1, length(m.diskRadii));
  m.diskSequences = cell(1, length(m.diskRadii));
  for k = 1:length(m.diskRadii)
    se = strel('disk', m.diskRadii(k));
    m.disks{k} = double(getnhood(se));
    seq = getsequence(se);
    m.diskSequences{k} = cell(1, length(seq));
    for j = 1:length(seq)
      m.diskSequences{k}{j} = double(getnhood(seq(j)));
    end
  end
  m.squareWidths = [2 3 4];
  m.squares = cell(1, 3);
  for k = 1:3
    m.squares{k} = double(getnhood(strel('square', m.squareWidths(k))));
  end
  rng(20261129, 'twister');
  bw = rand(60, 75) > 0.985;
  bw(20:35, 30:50) = true;                  % a block, with a hole and a notch
  bw(25:28, 38:41) = false;
  bw(20, 40:43) = false;
  m.bw = double(bw);
  m.dilateDisk5 = double(imdilate(bw, strel('disk', 5)));
  m.erodeDisk5 = double(imerode(imdilate(bw, strel('disk', 5)), strel('disk', 5)));
  m.dilateDisk32 = double(imdilate(bw, strel('disk', 32)));
  m.closeDisk32 = double(imerode(imdilate(bw, strel('disk', 32)), strel('disk', 32)));
  m.dilateSquare2 = double(imdilate(bw, strel('square', 2)));
  m.dilateSquare3 = double(imdilate(bw, strel('square', 3)));
  m.erodeSquare2 = double(imerode(bw, strel('square', 2)));
  ring = false(30, 30);
  ring(5:25, 5) = true; ring(5:25, 25) = true; ring(5, 5:25) = true; ring(25, 5:25) = true;
  ring(10, 10:12) = true; ring(11, 12) = true; ring(12, 10:12) = true; ring(11, 10) = true;
  ring(15, 18) = true; ring(16, 19) = true; ring(17, 18) = true; ring(16, 17) = true;  % a diagonal ring
  m.fillIn = double(ring);
  m.fill = double(imfill(ring, 'holes'));
  m.perimIn = double(imdilate(bw, strel('disk', 3)));
  m.perim = double(bwperim(imdilate(bw, strel('disk', 3))));
  img = reshape(mod((1:(9*11))*37, 101) / 100, 9, 11);
  m.upIn = img;
  m.upSample1 = upSample(img, 1);
  m.upSample2 = upSample(img, 2);
  m.upBlur1 = upBlur(img, 1);
  m.upBlur2 = upBlur(img, 2);
  m.blurIn = double(bw);
  m.blur2 = blur(double(bw), 2);
catch err
  m.error = err.message;
  m.errorStack = stackText(err);
end
ref.morph = m;

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% the view (no window): Averages scan 1, the stored corAnal (in memory), overlay ph, lV1 and
% half of it, the volume and the left flat base
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
cd(sessionDir);
corAnalFile = fullfile(sessionDir, 'Averages', 'corAnal', 'corAnal.mat');
d = dir(corAnalFile);
ref.corAnalFile = struct('bytes', d.bytes, 'datenum', d.datenum);
l = load(fullfile(sessionDir, 'mrLastView.mat'), 'view');
roi1 = l.view.ROIs(1);
clear l
roi2 = roi1;
keep = roi2.coords(1, :) < median(roi2.coords(1, :));
roi2.coords = roi2.coords(:, keep);
roi2.name = 'lV1half';
roi2.color = 'cyan';
ref.rois = struct('names', {{roi1.name, roi2.name}}, 'colors', {{roi1.color, roi2.color}}, ...
                  'n', [size(roi1.coords, 2) size(roi2.coords, 2)]);
% the left flat base (found by the part of its name without the subject's ID)
flatName = findOne(fullfile(sessionDir, 'Anatomy'), '*_left_WM_Flat_77_44_114_Rad45.hdr');
volName = 'anat01_mr_0050.nii';
volSlice = 133;

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% B. getROIPerimeterRGB on synthetic ROIs (mrPrint.m's subfunction, copied for the calls)
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
p = struct('error', '');
perimDir = fullfile(tmpDir, 'perimeter');
try
  writePerimeterFunction(perimDir);
  addpath(perimDir);
  clear mrprintCheckPerimeter
  v = newView;
  v = viewSet(v, 'curGroup', viewGet(v, 'groupNum', 'Averages'));
  v = loadAnat(v, flatName, fullfile(sessionDir, 'Anatomy'));
  baseName = fixBadChars(viewGet(v, 'baseName'));
  corticalDepth = sprintf('%0.1g', viewGet(v, 'corticalDepth'));
  fieldName = sprintf('%s%s', baseName, fixBadChars(corticalDepth, {'.', '_'}));
  sliceIndex = viewGet(v, 'baseSliceIndex');
  p.fieldName = fieldName;
  p.sliceIndex = sliceIndex;
  % three ROIs on a 120 x 120 image: a blob with a notch and a hole, a thin diagonal band,
  % a small square near the bottom right corner (x: image rows, y: columns)
  [yy, xx] = meshgrid(1:120, 1:120);
  blob = ((xx - 40).^2 + (yy - 45).^2 < 18^2) & ~(abs(yy - 45) < 3 & xx > 40) & ...
         ~((xx - 38).^2 + (yy - 40).^2 < 4^2);
  band = abs(xx - yy - 10) < 2 & xx > 60 & xx < 110;
  sq = xx >= 105 & xx <= 116 & yy >= 100 & yy <= 117;
  shapes = {blob, band, sq};
  colors = {[1 0 0], [0 1 0], [0 0 1]};
  rois = cell(1, 3);
  for r = 1:3
    [x, y] = find(shapes{r});
    rois{r} = struct('color', colors{r});
    rois{r}.(fieldName){sliceIndex} = struct('x', x', 'y', y', 's', []);
    p.roiX{r} = x';
    p.roiY{r} = y';
    p.roiColor{r} = colors{r};
  end
  % the cases: [imageRows imageCols], factor (2^upSampleFactor), lineWidth, filledPerimeter,
  % whichROIisMask, roiColor -- line width 0: with filledPerimeter 0 the filter
  % exp(-([-0:0]./0).^2) is NaN, so (NaN > .367) = 0 and the outline is minus the ROI; with
  % filledPerimeter 1 strel('square',0); line width 1.25: strel('square',2.5) errors
  cases = {{[120 120], 1, 1, 1, 0, 'default'}, {[120 120], 1, 2, 1, 0, 'default'}, ...
           {[120 120], 1, 1, 0, 0, 'default'}, {[120 120], 1, 2, 0, 0, 'default'}, ...
           {[120 120], 1, 1.5, 0, 0, 'default'}, {[120 120], 1, 1, 1, 2, 'default'}, ...
           {[120 120], 1, 1, 1, 0, 'magenta'}, {[240 240], 2, 1, 1, 0, 'default'}, ...
           {[480 480], 4, 1, 1, 0, 'default'}, {[100 120], 1, 1, 1, 0, 'default'}, ...
           {[120 100], 1, 1, 1, 0, 'default'}, {[120 120], 1, 0, 0, 0, 'default'}, ...
           {[120 120], 1, 0, 1, 0, 'default'}, {[120 120], 1, 1.25, 1, 0, 'default'}};
  p.cases = cell(1, length(cases));
  for k = 1:length(cases)
    c = cases{k};
    params = struct('upSampleFactor', c{2}, 'roiLineWidth', c{3}, 'filledPerimeter', c{4}, ...
                    'whichROIisMask', c{5}, 'roiColor', c{6});
    out = struct('imageSize', c{1}, 'params', params, 'error', '');
    try
      [roiRGB, roiMask, dataMask] = mrprintCheckPerimeter(v, rois, c{1}, params);
      out.roiRGB = roiRGB;
      out.roiMask = double(roiMask);
      out.dataMask = double(dataMask);
    catch err
      out.error = err.message;
    end
    p.cases{k} = out;
  end
  deleteView(v);
catch err
  p.error = err.message;
  p.errorStack = stackText(err);
  % (its view would stay in MLR, and the next run would stop at 'Please quit mrLoadRet first')
  if exist('v', 'var') && isstruct(v) && isfield(v, 'viewNum'), deleteView(v); end
end
if ~isempty(strfind(path, perimDir)), rmpath(perimDir); end
clear mrprintCheckPerimeter
ref.perimeter = p;

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% C. mrPrint in mrLoadRet's window: the flat base and the volume base
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
pr = struct('error', '');
winFig = [];
global gMrprintCheck mrPrintWarning
mrPrintWarning = 1;                 % (its one-time warning dialog: not here)
shadowDir = fullfile(tmpDir, 'standins');
writeDialogStandIn(shadowDir);
try
  % part B deleted its view, the only one, and deleteView then clears MLR ('check to see if
  % there are any valid views, if not, clear MLR'): mrOpenWindow's mrGlobals would load the
  % session from the current folder -- the temporary one, which has none -- and fail ('Dot
  % indexing is not supported for variables of this type', the run of 2026-11-30, which so
  % recorded nothing of this part). MLR is made again from the session first
  cd(sessionDir);
  mrGlobals;
  cd(tmpDir);
  w = mrOpenWindow('Volume', []);
  cd(sessionDir);
  winFig = viewGet(w, 'figNum');
  set(winFig, 'CloseRequestFcn', 'closereq');
  viewNum = viewGet(w, 'viewNum');
  % mrOpenWindow's ROI display (mrOpenWindow.m:74-75; no mrLastView.mat in the temporary
  % folder): the ROI lines and the labels' places depend on it
  pr.showROIs = viewGet(w, 'showROIs');
  pr.labelROIs = viewGet(w, 'labelROIs');
  w = viewSet(w, 'curGroup', viewGet(w, 'groupNum', 'Averages'));
  w = viewSet(w, 'curScan', 1);
  s = load(corAnalFile);
  w = viewSet(w, 'newAnalysis', s.corAnal);
  clear s
  w = viewSet(w, 'curOverlay', 3);
  w = viewSet(w, 'newROI', roi1);
  w = viewSet(w, 'newROI', roi2);
  w = viewSet(w, 'currentROI', 1);
  w = loadAnat(w, volName, fullfile(sessionDir, 'Anatomy'));
  volBase = viewGet(w, 'currentBase');
  w = viewSet(w, 'curSlice', volSlice);
  pr.vol = struct('sliceOrientation', viewGet(w, 'sliceOrientation'), ...
                  'sliceIndex', viewGet(w, 'baseSliceIndex'), 'curSlice', viewGet(w, 'curSlice'), ...
                  'rotate', viewGet(w, 'rotate'), 'baseName', viewGet(w, 'baseName'));
  w = loadAnat(w, flatName, fullfile(sessionDir, 'Anatomy'));
  flatBase = viewGet(w, 'currentBase');
  pr.flat = struct('rotate', viewGet(w, 'rotate'), 'corticalDepth', viewGet(w, 'corticalDepth'), ...
                   'baseName', viewGet(w, 'baseName'));
  pr.overlayName = viewGet(w, 'overlayName');
  pr.visibleROIs = viewGet(w, 'visibleROIs');
  pr.description = viewGet(w, 'description');
  pr.homeDir = MLR.homeDir;
  % a non-square flat base, made in memory from the left flat: all its rows, columns 50-299,
  % not rotated -- lV1 reaches rows past 250, where getROIPerimeterRGB's canvas (rows x
  % columns, indexed column, row) drops its pixels
  b = viewGet(w, 'base', flatBase);
  nsRows = 1:size(b.data, 1);
  nsCols = 50:299;
  b.data = b.data(nsRows, nsCols);
  for f = {'coords', 'innerCoords', 'outerCoords'}
    if isfield(b.coordMap, f{1}) && ~isempty(b.coordMap.(f{1}))
      b.coordMap.(f{1}) = b.coordMap.(f{1})(nsRows, nsCols, :, :);
    end
  end
  if isfield(b, 'hdr') && isfield(b.hdr, 'dim')
    b.hdr.dim(2:3) = size(b.data);
  end
  b.name = 'flatNonSquare';
  b.rotate = 0;
  w = viewSet(w, 'newBase', b);
  clear b
  nsBase = viewGet(w, 'baseNum', 'flatNonSquare');
  w = viewSet(w, 'curBase', nsBase);
  pr.nonSquare = struct('rows', [nsRows(1) nsRows(end)], 'cols', [nsCols(1) nsCols(end)], ...
                        'name', viewGet(w, 'baseName'), 'baseNum', nsBase, ...
                        'rotate', viewGet(w, 'rotate'));
  % the cases: base, options ([] = mrPrint(v,'useDefault=1')); 9-10: upsampled images that
  % are not NaN (no mask applied); 11-13 and 15: whichROIisMask where MATLAB errors (dataMask
  % undefined without roiSmooth; the twice-upsampled canvas; [] for a number past the last ROI;
  % the transposed canvas of a non-square image)
  cases = {{flatBase, []}, ...
           {flatBase, struct('roiSmooth', 0, 'maskType', 'None', 'backgroundColor', 'black', ...
                             'colorbarLoc', 'EastOutside')}, ...
           {flatBase, struct('filledPerimeter', 0, 'roiLineWidth', 2, ...
                             'colorbarLoc', 'NorthOutside', 'roiColor', 'red')}, ...
           {flatBase, struct('upSampleFactor', 1)}, ...
           {flatBase, struct('whichROIisMask', 2, 'maskType', 'Remove black')}, ...
           {flatBase, struct('colorbarLoc', 'None', 'roiLabels', 0, 'maskType', 'None', ...
                             'colorbarTitle', 'phase (rad)', 'title', 'A title')}, ...
           {volBase, []}, ...
           {volBase, struct('colorbarLoc', 'WestOutside', 'roiOutOfBoundsMethod', 'Max radius', ...
                            'backgroundColor', 'black')}, ...
           {flatBase, struct('upSampleFactor', 1, 'maskType', 'None')}, ...
           {volBase, struct('upSampleFactor', 1)}, ...
           {flatBase, struct('whichROIisMask', 2, 'roiSmooth', 0)}, ...
           {flatBase, struct('whichROIisMask', 2, 'upSampleFactor', 1, 'maskType', 'None')}, ...
           {flatBase, struct('whichROIisMask', 3)}, ...
           {nsBase, []}, ...
           {nsBase, struct('whichROIisMask', 2)}};
  pr.cases = cell(1, length(cases));
  for k = 1:length(cases)
    base = cases{k}{1};
    opts = cases{k}{2};
    out = struct('baseNum', base, 'baseType', viewGet(w, 'baseType', base), ...
                 'baseName', viewGet(w, 'baseName', base), 'error', '', ...
                 'useDefault', isempty(opts), 'options', opts);
    try
      w = viewSet(viewGet(viewNum, 'view'), 'curBase', base);
      if base == volBase
        w = viewSet(w, 'curSlice', volSlice);
      end
      refreshMLRDisplay(viewNum);
      w = viewGet(viewNum, 'view');
      if isempty(opts)
        mrPrint(w, 'useDefault=1');
      else
        gMrprintCheck = struct('params', opts, 'paramsInfo', {{}});
        addpath(shadowDir);
        clear mrParamsDialog
        try
          mrPrint(w);
        catch err2
          removeDialogStandIn(shadowDir);
          rethrow(err2);
        end
        removeDialogStandIn(shadowDir);
        out.dialogRows = cellfun(@(r) r{1}, gMrprintCheck.paramsInfo, 'UniformOutput', false);
        out.dialogValues = cellfun(@(r) r{2}, gMrprintCheck.paramsInfo, 'UniformOutput', false);
      end
      out.figure = harvestFigure();
    catch err
      out.error = err.message;
      try
        out.figure = harvestFigure();      % (what was drawn before the error)
      catch
      end
    end
    closePrintFigures();
    pr.cases{k} = out;
  end
catch err
  cd(sessionDir);
  pr.error = err.message;
  pr.errorStack = stackText(err);
end
removeDialogStandIn(shadowDir);
clear global gMrprintCheck
closeWindow(winFig);
closeNewFigures(oldFigs);
ref.print = pr;

cd(origDir);
ref.removedFolders = removeNewEmptyDirs(sessionDir, sessionBefore);
outName = fullfile(thisDir, 'reference_mrprint.mat');
% plain save (v7): mrpytools cannot read HDF5/-v7.3 files
save(outName, 'ref', '-v7');
disp(sprintf('(mrprint_check) wrote %s', outName));

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
function h = harvestFigure()
% what mrPrint drew in its 'Print figure'
f = findall(0, 'Type', 'figure', 'Name', 'Print figure');
if isempty(f)
  error('(mrprint_check) no Print figure');
end
f = f(1);
h = struct;
h.figColor = get(f, 'Color');
ax = findobj(f, 'Type', 'axes');
ax = ax(1);
im = findobj(ax, 'Type', 'image');
if ~isempty(im)
  h.cdata = double(get(im(1), 'CData'));
  h.xdata = get(im(1), 'XData');
  h.ydata = get(im(1), 'YData');
end
p = findobj(ax, 'Type', 'patch');
h.nPatches = length(p);
ln = flipud(findobj(ax, 'Type', 'line'));        % (creation order)
h.nLines = length(ln);
h.lineX = zeros(2, 0); h.lineY = zeros(2, 0); h.lineColor = zeros(3, 0); h.lineWidth = zeros(1, 0);
for i = 1:length(ln)
  x = get(ln(i), 'XData'); y = get(ln(i), 'YData');
  if numel(x) ~= 2, x = [x(1) x(end)]; y = [y(1) y(end)]; end
  h.lineX(:, end+1) = x(:);
  h.lineY(:, end+1) = y(:);
  h.lineColor(:, end+1) = get(ln(i), 'Color')';
  h.lineWidth(end+1) = get(ln(i), 'LineWidth');
end
tx = flipud(findobj(ax, 'Type', 'text'));
h.texts = cell(1, length(tx));
for i = 1:length(tx)
  h.texts{i} = struct('string', get(tx(i), 'String'), 'position', get(tx(i), 'Position'), ...
                      'color', get(tx(i), 'Color'), 'edgeColor', get(tx(i), 'EdgeColor'), ...
                      'backgroundColor', get(tx(i), 'BackgroundColor'), ...
                      'fontSize', get(tx(i), 'FontSize'), ...
                      'horizontalAlignment', get(tx(i), 'HorizontalAlignment'));
end
t = get(ax, 'Title');
h.title = struct('string', get(t, 'String'), 'color', get(t, 'Color'), 'fontSize', get(t, 'FontSize'));
h.axis = struct('xlim', get(ax, 'XLim'), 'ylim', get(ax, 'YLim'), ...
                'visible', char(get(ax, 'Visible')), 'ydir', char(get(ax, 'YDir')));
h.colormap = colormap(ax);
cb = findobj(f, 'Type', 'colorbar');
h.nColorbars = length(cb);
if ~isempty(cb)
  cb = cb(1);
  h.colorbar = struct;
  for name = {'Location', 'Limits', 'Ticks', 'TickLabels', 'Color'}
    try
      val = get(cb, name{1});
      if isa(val, 'matlab.lang.OnOffSwitchState'), val = char(val); end
      h.colorbar.(name{1}) = val;
    catch err
      h.colorbar.(name{1}) = sprintf('error: %s', err.message);
    end
  end
  try
    ct = get(cb, 'Title');
    h.colorbar.titleString = get(ct, 'String');
    h.colorbar.titleColor = get(ct, 'Color');
    h.colorbar.titleFontSize = get(ct, 'FontSize');
  catch err
    h.colorbar.titleString = sprintf('error: %s', err.message);
  end
end

function closePrintFigures()
% delete the 'Print figure' windows and forget them as graph windows
global MLR
f = findall(0, 'Type', 'figure', 'Name', 'Print figure');
for i = 1:length(f)
  if isfield(MLR, 'graphFigure') && ~isempty(MLR.graphFigure)
    MLR.graphFigure = MLR.graphFigure(MLR.graphFigure ~= f(i));
  end
  set(f(i), 'CloseRequestFcn', 'closereq');
  delete(f(i));
end

function writePerimeterFunction(d)
% mrPrint.m's subfunction getROIPerimeterRGB as a function file of its own (renamed), so that
% it can be called with given ROIs and parameters
if ~exist(d, 'dir'), mkdir(d); end
src = fileread(which('mrPrint'));
k = strfind(src, 'function [roiRGB,roiMask,dataMask] = getROIPerimeterRGB');
if isempty(k)
  error('(mrprint_check) mrPrint.m has no getROIPerimeterRGB subfunction');
end
body = src(k(1):end);
body = strrep(body, 'getROIPerimeterRGB', 'mrprintCheckPerimeter');
fid = fopen(fullfile(d, 'mrprintCheckPerimeter.m'), 'w');
fprintf(fid, '%s', body);
fclose(fid);

function writeDialogStandIn(d)
% mrParamsDialog for mrPrint's calls: the dialog answered as if gMrprintCheck.params had been
% entered -- they become the rows' defaults (a popup's on top of its list) before
% mrParamsDefault, so that a row contingent on one follows it, and are set over the answer --
% (the rows recorded as mrPrint gave them)
if ~exist(d, 'dir'), mkdir(d); end
writeLines(fullfile(d, 'mrParamsDialog.m'), {
  'function params = mrParamsDialog(paramsInfo, varargin)'
  '% mrprint_check''s stand-in: the dialog answered with the script''s options entered'
  'global gMrprintCheck'
  'gMrprintCheck.paramsInfo = paramsInfo;'
  'given = gMrprintCheck.params;'
  'for i = 1:length(paramsInfo)'
  '  name = paramsInfo{i}{1};'
  '  if isfield(given, name)'
  '    if iscell(paramsInfo{i}{2})'
  '      paramsInfo{i}{2} = putOnTopOfList(given.(name), paramsInfo{i}{2});'
  '    else'
  '      paramsInfo{i}{2} = given.(name);'
  '    end'
  '  end'
  'end'
  'params = mrParamsDefault(paramsInfo);'
  'f = fieldnames(given);'
  'for i = 1:length(f)'
  '  params.(f{i}) = given.(f{i});'
  'end'});

function writeErrorStub(d)
% mrErrorDlg's stand-in: raises the error (recorded by the case's try/catch)
if ~exist(d, 'dir'), mkdir(d); end
writeLines(fullfile(d, 'mrErrorDlg.m'), {
  'function mrErrorDlg(errstr)'
  '% mrprint_check''s stand-in: an error the case''s try/catch records (mrTools'''
  '% own mrErrorDlg stops in the debugger when the verbose preference is ''No'')'
  'error(''mrprint_check:mrErrorDlg'', ''%s'', errstr);'});

function writeLines(f, lines)
% a text file of the given lines (written as they are: no format characters)
fid = fopen(f, 'w');
if fid == -1
  error('(mrprint_check) Could not write %s', f);
end
for i = 1:numel(lines)
  fprintf(fid, '%s\n', lines{i});
end
fclose(fid);

function removeDialogStandIn(d)
if ~isempty(strfind(path, d))
  rmpath(d);
end
clear mrParamsDialog

function closeWindow(fig)
% delete mrLoadRet's window without its close request (mrQuit, which saves mrLastView.mat into
% the session); mrLoadRetGUI's DeleteFcn deletes the window's view
if ~isempty(fig) && ishandle(fig)
  set(fig, 'CloseRequestFcn', 'closereq');
  delete(fig);
end

function names = dirNames(d)
l = dir(d);
names = {l.name};
names = names(~strncmp(names, '.', 1));

function removed = removeNewEmptyDirs(sessionDir, before)
removed = {};
added = setdiff(dirNames(sessionDir), before);
for i = 1:length(added)
  p = fullfile(sessionDir, added{i});
  if isfolder(p) && isempty(dirNames(p))
    rmdir(p);
    removed{end+1} = added{i};
    disp(sprintf('(mrprint_check) Removed the empty folder %s that mrTools made', p));
  else
    warning('(mrprint_check) %s is new in the session folder', p);
  end
end

function b = readBytesIfFile(f)
b = [];
if isfile(f)
  fid = fopen(f, 'r');
  b = fread(fid, inf, 'uint8=>uint8');
  fclose(fid);
end

function restorePrefs(prefsFile, prefsExisted, prefsBytes)
% ~/.mrDefaults.mat as it was before the script (mrOpenWindow saves it): the bytes it had, or
% no file when there was none before -- one the check made is deleted
if ~prefsExisted
  if isfile(prefsFile)
    delete(prefsFile);
    disp(sprintf('(mrprint_check) Deleted %s, which mrTools made during the check', prefsFile));
  end
  return
end
if ~isequal(readBytesIfFile(prefsFile), prefsBytes)
  fid = fopen(prefsFile, 'w');
  if fid == -1
    warning('(mrprint_check) Could not restore %s', prefsFile);
    return
  end
  fwrite(fid, prefsBytes, 'uint8');
  fclose(fid);
  disp(sprintf('(mrprint_check) Restored %s as it was before', prefsFile));
end

function closeNewFigures(oldFigs)
newFigs = setdiff(findall(0, 'Type', 'figure'), oldFigs);
for i = 1:length(newFigs)
  try
    set(newFigs(i), 'CloseRequestFcn', 'closereq');
    delete(newFigs(i));
  catch
  end
end

function cleanUp(origDir, tmpDir, oldFigs, sessionDir, sessionBefore, prefsFile, prefsExisted, ...
                 prefsBytes)
cd(origDir);
removeDialogStandIn(fullfile(tmpDir, 'standins'));
perimDir = fullfile(tmpDir, 'perimeter');
if ~isempty(strfind(path, perimDir)), rmpath(perimDir); end
errorStubDir = fullfile(tmpDir, 'errorstub');
if ~isempty(strfind(path, errorStubDir)), rmpath(errorStubDir); end
clear mrErrorDlg
closeNewFigures(oldFigs);
removeNewEmptyDirs(sessionDir, sessionBefore);
restorePrefs(prefsFile, prefsExisted, prefsBytes);
% MATLAB keeps the preferences in the global mrDEFAULTS and mrSetPref writes the whole struct
% back: with what mrOpenWindow set still in memory, the next mrSetPref (a later mrLoadRet in this
% MATLAB session) would write it into the file again. Cleared, the next mrGetPref reads the
% restored file.
clear global mrDEFAULTS
% part C makes MLR from the session (mrGlobals); without a live view left (a part that failed
% before its window was made) it is cleared, as deleteView of the last view would
global MLR
if ~isempty(MLR) && (~isfield(MLR, 'views') || all(cellfun(@isempty, MLR.views)))
  clear global MLR
end
if exist(tmpDir, 'dir')
  rmdir(tmpDir, 's');
end

function s = stackText(err)
% where an error of a part was raised, innermost first: 'function (file:line)' -- so that a
% part MATLAB could not run says where (part C's mrOpenWindow on 2026-11-30 said only 'Dot
% indexing is not supported for variables of this type')
s = arrayfun(@(f) sprintf('%s (%s:%d)', f.name, f.file, f.line), err.stack, ...
             'UniformOutput', false);

function p = expandHome(p)
if ~isempty(p) && p(1) == '~'
  p = fullfile(getenv('HOME'), p(2:end));
end

function name = findOne(folder, pattern)
% the name of the one file in folder that matches pattern (a wildcard:
% '*_left_WM_Flat_77_44_114_Rad45.hdr'); an error unless exactly one does
d = dir(fullfile(folder, pattern));
d = d(~[d.isdir]);
if numel(d) ~= 1
  error('(mrprint_check) %d files match %s in %s: exactly one expected', numel(d), pattern, folder);
end
name = d(1).name;
