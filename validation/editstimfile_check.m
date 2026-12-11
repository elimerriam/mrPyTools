function editstimfile_check(erSessionDir)
% editstimfile_check.m
%
%   usage: editstimfile_check(erSessionDir)
%  purpose: MATLAB side of the validation of Edit > Scan > Edit Stimfile (mgl's editStimfile.m),
%           ported on 2026-11-29 (plot/editstimfile.py, plot/editstimfile_car.py, io/varian.py;
%           docs/differences.md, "Edit > Scan > Edit Stimfile"). Writes
%           <this folder>/reference_editstimfile.mat for tests/test_editstimfile_reference.py:
%           A. makeTraces and getedges (jgMatlab's, the same code as editStimfile's subfunction)
%              on a copy of the 7T session's stimfile Etc/*_stim17.mat: the traces, the time
%              of every tick, the events, the volume trace's edges;
%           B. editStimfile on that copy, its figure and dialog harvested by a timer while the
%              dialog waits (mrParamsDialog is modal; the timer polls until gEditStimfile.fig,
%              gParams and the 'Edit Stimfile' dialog with its OK button exist): the figure's
%              position, every axes' limits, title and labels, lines (data and colour) and texts
%              (string, position, colour, alignment), gEditStimfile's short names, title and
%              times (extra), the dialog's rows; then -- through the callbacks the dialog holds --
%              volnum 5, Delete volume (5), Export (the base workspace's 'stimfile') and Save
%              (askuser answered Yes by a stand-in): the figure again, gEditStimfile's myscreen
%              after the deletion, the saved file's variables and myscreen, the backup's name; the
%              timer then ends the dialog as its OK button does;
%           C. the same with a physiology .car file, a procpar and peak files the script writes
%              (the generator of tests/test_editstimfile.py: integer formulas, the same bytes; the
%              procpar fits the car file's 19 acquisition pulses: one slice, a one-shot petable,
%              2 steady-state volumes and 17 image entries) -- when gru/riken's readcar is on the
%              path or found beside mgl (~/proj/gru/riken): the seven axes, gEditStimfile.car{1}
%              and the car rows' titles;
%           D. getSmoothColor(k, n, 'hsv') for n = 1..4 and datenum of a datestr(clock) string (the
%              stimfile's myscreen.endtime).
%           The figure's position is set to 560 x 420 pixels in memory (mrDEFAULTS.figloc, which
%           mlrSmartfig applies) and figures open undocked for the run (R2025a and later dock
%           them by default); MATLAB R2025b nevertheless settles the figure's size itself when it
%           renders it (559 x 481 in the 2026-11-30 run, in both sections). Sections B and C
%           drawing at one size is what the comparison of the automatic y limits needs (the
%           two-row and the seven-row figure's axes heights, tests/test_editstimfile_reference.py).
%           Writes only into a temporary folder (deleted at the end): the session is only read.
%           mlrSmartfig and mrParamsDialog save their figures' positions in ~/.mrDefaults.mat,
%           which is put back as it was (deleted if the check made it), and the preferences in
%           memory are cleared; the default figure window style and a variable 'stimfile' in the
%           base workspace (Export assigns it) are put back too. Every section is in try/catch:
%           one that fails records its error.
%           ref.meta (referenceMeta.m) records the MATLAB version, the mrTools commit and the date
%           for validation/reference_manifest.json. Run it with mrLoadRet not running.
%
%   example (the 7T event-related session's folder; its stimfile *_stim17.mat in Etc is found by
%   that part of its name):
%     addpath(genpath('~/proj/mrTools')); addpath(genpath('~/proj/mgl'));
%     addpath ~/proj/mrPyTools/validation
%     editstimfile_check('<7T event-related session>')

if nargin < 1
  help editstimfile_check
  return
end
thisDir = fileparts(mfilename('fullpath'));
ref = struct;
ref.meta = referenceMeta(mfilename, {erSessionDir});
erSessionDir = mlrReplaceTilde(erSessionDir);
origDir = pwd;

global MLR
if ~isempty(MLR) && isfield(MLR, 'views') && any(~cellfun(@isempty, MLR.views))
  error('(editstimfile_check) Please quit mrLoadRet first (mrQuit), then run it again.');
end
if exist('editStimfile', 'file') ~= 2
  error('(editstimfile_check) mgl is not on the path: addpath(genpath(''~/proj/mgl''))');
end
% jgMatlab's getedges and readbit, gru/riken's readcar: from beside mgl when not on the path
projDir = fileparts(fileparts(fileparts(which('editStimfile'))));
addedPaths = {};
for d = {fullfile(projDir, 'jgMatlab'), fullfile(projDir, 'gru', 'riken')}
  if isfolder(d{1}) && isempty(strfind(path, d{1}))
    addpath(d{1}, '-end');
    addedPaths{end+1} = d{1};
  end
end
tmpDir = tempname;
mkdir(tmpDir);
st = struct;
st.origDir = origDir;
st.tmpDir = tmpDir;
st.oldFigs = findall(0, 'Type', 'figure');
st.prefsFile = mrDefaultsFilename;
st.prefsExisted = isfile(st.prefsFile);
st.prefsBytes = readBytesIfFile(st.prefsFile);
st.addedPaths = addedPaths;
% figures undocked for the run (R2025a and later dock new figures by default)
st.figureStyle = get(groot, 'DefaultFigureWindowStyle');
set(groot, 'DefaultFigureWindowStyle', 'normal');
% the base workspace's 'stimfile', which section B clears and Export replaces
st.baseHadStimfile = evalin('base', 'exist(''stimfile'', ''var'') == 1');
st.baseStimfile = [];
if st.baseHadStimfile
  st.baseStimfile = evalin('base', 'stimfile');
end
% (one onCleanup object: overwriting it would run the first one at once)
cleanupObj = onCleanup(@() cleanUp(st));
ref.matlabVersion = version;
ref.date = datestr(now);
ref.hasGetedges = exist('getedges', 'file') == 2;
ref.hasReadcar = exist('readcar', 'file') == 2;
ref.hasReadbit = exist('readbit', 'file') == 2;

% the stimfile: Etc/<date>_stim17.mat, found by the part of its name without the scan's date
stimName = findOne(fullfile(erSessionDir, 'Etc'), '*_stim17.mat');
src = fullfile(erSessionDir, 'Etc', stimName);
ref.stimfile = stimName;

% the figure at 560 x 420 (in memory only: mrSetFigLoc would save the file); R2025b may draw it at
% another size all the same (the reference records figPosition)
global mrDEFAULTS
if isempty(mrDEFAULTS), mrDEFAULTS = loadMrDefaults; end
mrDEFAULTS.figloc.editStimfile = [100 100 560 420];

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% A. makeTraces and getedges
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
a = struct('error', '');
try
  stimA = fullfile(tmpDir, 'A', stimName);
  mkdir(fileparts(stimA));
  copyfile(src, stimA);
  s = load(stimA);
  m = makeTraces(s.myscreen, 0);
  a.traces = m.traces;
  a.time = m.time;
  a.events = m.events;
  a.endtimeSecs = m.endtimeSecs;
  if ref.hasGetedges
    a.edges = getedges(m.traces(1,:), 0.5);
  end
catch err
  a.error = getReport(err, 'extended', 'hyperlinks', 'off');
end
ref.a = a;

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% B. editStimfile on a copy: the figure, the dialog, volnum 5, Delete volume, Export, Save
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
standIns = fullfile(tmpDir, 'standins');
writeStandIns(standIns);
addpath(standIns);
global gEditStimfileCheck
b = struct('error', '');
try
  stimB = fullfile(tmpDir, 'B', stimName);
  mkdir(fileparts(stimB));
  copyfile(src, stimB);
  gEditStimfileCheck = struct('stimfile', stimB, 'dir', fileparts(stimB), 'car', false, ...
                              'out', struct('error', ''));
  runEditStimfile(stimB, {});
  b = gEditStimfileCheck.out;
catch err
  b.error = getReport(err, 'extended', 'hyperlinks', 'off');
end
ref.b = b;

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% C. with a car file, a procpar and peak files
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
c = struct('error', '', 'skipped', '');
if ~ref.hasReadcar
  c.skipped = 'readcar (gru/riken) is not on the path';
else
  try
    stimC = fullfile(tmpDir, 'C', stimName);
    fid = fullfile(tmpDir, 'C', 'run01.fid');
    mkdir(fid);
    copyfile(src, stimC);
    writeCar(fullfile(fid, 'run01.car'), 3000, 17);
    writeText(fullfile(fid, 'procpar'), procparText);
    writeBytes(fullfile(fid, 'acq.peak.bit'), repmat(uint8([1 16]), 1, 50));
    writeBytes(fullfile(fid, 'cardio.peak.bit'), repmat(uint8([17 1]), 1, 50));
    writeBytes(fullfile(fid, 'respir.peak.bit'), repmat(uint8([1 0]), 1, 50));
    gEditStimfileCheck = struct('stimfile', stimC, 'dir', fileparts(stimC), 'car', true, ...
                                'out', struct('error', ''));
    runEditStimfile(stimC, {['carFilename=' fullfile(fid, 'run01.car')]});
    c = gEditStimfileCheck.out;
    c.skipped = '';
  catch err
    c.error = getReport(err, 'extended', 'hyperlinks', 'off');
  end
end
ref.c = c;
removeStandIns(standIns);

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% D. getSmoothColor and datenum
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
d = struct('error', '');
try
  d.hsv = cell(1, 4);
  for n = 1:4
    d.hsv{n} = zeros(n, 3);
    for k = 1:n
      d.hsv{n}(k,:) = getSmoothColor(k, n, 'hsv');
    end
  end
  d.gray10 = getSmoothColor(10, 10);
  % the stimfile's end time (myscreen.endtime, a datestr(clock) string), from section A's copy
  sD = load(fullfile(tmpDir, 'A', stimName), 'myscreen');
  d.datenum = datenum(sD.myscreen.endtime);
catch err
  d.error = getReport(err, 'extended', 'hyperlinks', 'off');
end
ref.d = d;
clear global gEditStimfileCheck

outName = fullfile(thisDir, 'reference_editstimfile.mat');
% plain save (v7): mrpytools cannot read HDF5/-v7.3 files
save(outName, 'ref', '-v7');
disp(sprintf('(editstimfile_check) wrote %s', outName));

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
function runEditStimfile(stimfile, args)
% editStimfile with a timer that polls (every 0.25 s) until its figure and its dialog are up,
% then harvests them and ends the dialog, and a second one that ends the dialog anyway after two
% minutes (so that a failing harvest cannot hang the run). editStimfile erring before its dialog
% opens (the error recorded) leaves the first timer polling until it is stopped here.
global gEditStimfileCheck
t = timer('Tag', 'editstimfile_check', 'StartDelay', 0.25, 'Period', 0.25, ...
          'ExecutionMode', 'fixedSpacing', 'BusyMode', 'drop', 'TimerFcn', @pollHarvest);
safety = timer('Tag', 'editstimfile_check', 'StartDelay', 120, 'ExecutionMode', 'singleShot', ...
               'TimerFcn', @endDialog);
start(t);
start(safety);
try
  editStimfile(stimfile, args{:});
catch err
  gEditStimfileCheck.out.error = getReport(err, 'extended', 'hyperlinks', 'off');
end
stop([t safety]);
delete([t safety]);

function pollHarvest(t, varargin)
% the dialog is up once mrParamsDialog made its OK button (mrParamsDialog.m:429, the last control
% before its uiwait, :472) in the 'Edit Stimfile' figure, after editStimfile opened its figure
global gEditStimfile gParams
ready = false;
try
  ready = isstruct(gEditStimfile) && isfield(gEditStimfile, 'fig') && ...
          ~isempty(gEditStimfile.fig) && ishandle(gEditStimfile.fig) && ...
          isstruct(gParams) && isfield(gParams, 'fignum') && ~isempty(gParams.fignum) && ...
          ishandle(gParams.fignum(1)) && strcmp(get(gParams.fignum(1), 'Name'), 'Edit Stimfile') && ...
          isfield(gParams, 'okButton') && ishandle(gParams.okButton);
catch
end
if ~ready
  return
end
stop(t);
harvest;

function endDialog(varargin)
% mrParamsDialog's OK: gParams.ok = 1 and uiresume of its figure (also of the current figure, in
% case uiwait took that one)
global gParams
try
  gParams.ok = 1;
  uiresume(gParams.fignum(1));
catch
end
try
  uiresume(gcf);
catch
end

function harvest(varargin)
% the timer: everything section B / C records, then the dialog ends as its OK does
global gEditStimfileCheck gEditStimfile gParams
out = gEditStimfileCheck.out;
try
  drawnow;
  fig = gEditStimfile.fig;
  out.figPosition = get(fig, 'Position');
  out.figure = harvestFigure(fig);
  out.g = harvestGlobal(gEditStimfile);
  out.dialog = harvestDialog(gParams);
  if gEditStimfileCheck.car
    out.car = harvestCar(gEditStimfile);
  else
    % volnum 5 through the dialog's callback (what mrParamsDialog's buttonHandler calls)
    params = mrParamsGet(gParams.vars);
    params.volnum = 5;
    feval(dialogCallback(gParams, 'volnum'), params);
    drawnow;
    out.afterVolnum = struct('figure', harvestFigure(fig), 'volnum', gEditStimfile.volnum);
    % Delete volume
    feval(dialogCallback(gParams, 'remove'));
    drawnow;
    out.afterDelete = struct('figure', harvestFigure(fig), 'g', harvestGlobal(gEditStimfile));
    % Export (into the base workspace: the user's own 'stimfile' there was kept at the start
    % and is put back by cleanUp)
    evalin('base', 'clear stimfile');
    feval(dialogCallback(gParams, 'export'));
    ex = evalin('base', 'stimfile');
    out.export = struct('filename', ex.filename, 'fields', {fieldnames(ex)'}, ...
                        'volnum', ex.myscreen.volnum, 'n', ex.myscreen.events.n);
    % Save (the stand-in askuser answers Yes)
    feval(dialogCallback(gParams, 'save'));
    saved = load(gEditStimfileCheck.stimfile);
    out.saved = struct('variables', {fieldnames(saved)'}, ...
                       'myscreenFields', {fieldnames(saved.myscreen)'}, ...
                       'myscreen', pickMyscreen(saved.myscreen));
    dd = dir(fullfile(gEditStimfileCheck.dir, '*_backup_*.mat'));
    out.backups = {dd.name};
  end
catch err
  out.error = getReport(err, 'extended', 'hyperlinks', 'off');
end
gEditStimfileCheck.out = out;
endDialog;

function cb = dialogCallback(params, name)
cb = [];
for i = 1:length(params.varinfo)
  if strcmp(params.varinfo{i}.name, name)
    cb = params.varinfo{i}.callback;
  end
end

function f = harvestFigure(fig)
% every axes of the figure, top to bottom: limits, title, labels, lines, texts
ax = findobj(fig, 'Type', 'axes');
pos = zeros(numel(ax), 4);
for i = 1:numel(ax), pos(i,:) = get(ax(i), 'Position'); end
[~, order] = sort(pos(:,2), 'descend');
ax = ax(order);
f = struct;
f.axes = cell(1, numel(ax));
for i = 1:numel(ax)
  a = ax(i);
  r = struct;
  r.XLim = get(a, 'XLim');
  r.YLim = get(a, 'YLim');
  r.title = get(get(a, 'Title'), 'String');
  r.xlabel = get(get(a, 'XLabel'), 'String');
  r.ylabel = get(get(a, 'YLabel'), 'String');
  lines = flipud(findobj(a, '-depth', 1, 'Type', 'line'));
  r.lines = cell(1, numel(lines));
  for j = 1:numel(lines)
    r.lines{j} = struct('XData', get(lines(j), 'XData'), 'YData', get(lines(j), 'YData'), ...
                        'Color', get(lines(j), 'Color'));
  end
  texts = flipud(findobj(a, '-depth', 1, 'Type', 'text'));
  n = numel(texts);
  r.textStrings = cell(1, n);
  r.textPositions = zeros(n, 3);
  r.textColors = zeros(n, 3);
  r.textHAlign = cell(1, n);
  r.textVAlign = cell(1, n);
  for j = 1:n
    r.textStrings{j} = get(texts(j), 'String');
    r.textPositions(j,:) = get(texts(j), 'Position');
    r.textColors(j,:) = get(texts(j), 'Color');
    r.textHAlign{j} = get(texts(j), 'HorizontalAlignment');
    r.textVAlign{j} = get(texts(j), 'VerticalAlignment');
  end
  f.axes{i} = r;
end

function r = harvestGlobal(g)
r = struct;
r.n = g.n;
r.index = g.index;
r.volnum = g.volnum;
r.stimFilenameShort = g.stimFilenameShort;
r.dispstr = g.dispstr;
e = g.extra{1};
r.extra = struct('triggerTimes', e.triggerTimes, 'time', e.time, ...
                 'firstTriggerTime', e.firstTriggerTime, 'lastTriggerTime', e.lastTriggerTime, ...
                 'scanEndTime', e.scanEndTime, 'minTime', e.minTime, 'maxTime', e.maxTime);
r.myscreen = pickMyscreen(g.stimfile{1}.myscreen);

function r = pickMyscreen(m)
r = struct;
for f = {'volnum', 'events', 'time', 'traces', 'endtimeSecs'}
  if isfield(m, f{1})
    r.(f{1}) = m.(f{1});
  end
end

function r = harvestDialog(params)
n = length(params.varinfo);
r = struct;
r.names = cell(1, n);
r.types = cell(1, n);
r.values = cell(1, n);
r.buttonStrings = cell(1, n);
r.minmax = cell(1, n);
r.incdec = cell(1, n);
r.editable = zeros(1, n);
for i = 1:n
  v = params.varinfo{i};
  r.names{i} = v.name;
  r.types{i} = fieldOr(v, 'type');
  val = fieldOr(v, 'value');
  if isa(val, 'function_handle'), val = func2str(val); end
  r.values{i} = val;
  r.buttonStrings{i} = fieldOr(v, 'buttonString');
  r.minmax{i} = fieldOr(v, 'minmax');
  r.incdec{i} = fieldOr(v, 'incdec');
  e = fieldOr(v, 'editable');
  if isempty(e), e = 1; end
  r.editable(i) = double(e(1));
end

function r = harvestCar(g)
car = g.car{1};
r = struct;
for f = {'carVersion', 'numChannels', 'time', 'triggerTimes', 'acqTime', 'acqTriggers', ...
         'acqTriggerType', 'acqTriggersPerVol', 'acqVols', 'acqTriggerName', 'trigChannel'}
  if isfield(car, f{1})
    r.(f{1}) = car.(f{1});
  end
end
r.bit = struct('heartrate', car.bit.heartrate, 'respirrate', car.bit.respirrate);
pp = car.procpar;
r.procpar = struct;
for f = {'pss', 'ss', 'image', 'numshots', 'accfactor', 'tSenseAccfactor', 'navecho', ...
         'navechoes', 'petable'}
  if isfield(pp, f{1})
    r.procpar.(f{1}) = pp.(f{1});
  end
end
r.carTrigDispstr = g.carTrigDispstr{1};
r.carAcqDispstr = g.carAcqDispstr{1};
r.carCardioDispstr = g.carCardioDispstr{1};
r.carRespirDispstr = g.carRespirDispstr{1};
r.carFilenameShort = g.carFilenameShort{1};
r.minTime = g.extra{1}.minTime;
r.maxTime = g.extra{1}.maxTime;

function writeCar(f, ns, nch)
% a version-2 car file (tests/test_editstimfile.py write_car: the same formulas, the same bytes)
k = 0:ns-1;
acq = zeros(1, ns);
for j = 0:9
  ms = 10*k + j;
  acq = acq + ((ms - 2000 >= 0) & (mod(ms - 2000, 1500) < 5)) * 2^j;
end
raw = zeros(nch, ns);
raw(1,:) = 32768 + (nch-1)*1024 + acq;
raw(2,:) = mod(k*37, 2001) - 1000;
raw(3,:) = mod(k*11, 801) - 400;
for ch = 1:nch-3
  raw(3+ch,:) = ch*10;
end
if 3+14 <= nch, raw(3+14,:) = 3000 * ((k - 200 >= 0) & (mod(k - 200, 150) < 3)); end
if 3+4 <= nch, raw(3+4,:) = 2000 * ((k >= 500) & (k <= 520)); end
if 3+5 <= nch, raw(3+5,:) = 1500 * ((k >= 900) & (k <= 905)); end
fid = fopen(f, 'w', 'ieee-be');
fwrite(fid, mod(raw(:), 65536), 'uint16');
fclose(fid);

function t = procparText
% tests/test_editstimfile.py PROCPAR: fits writeCar's 19 acquisition pulses -- one slice (pss),
% a one-shot EPI petable (epi64alt1k: one pulse per volume), ss = 2 and 17 image entries (a
% reference and 16 images): editStimfile labels pulses 1 2 3 4 14 19 (:427-429)
nl = char(10);
t = ['pss 1 1 1e+18 -1e+18 0 2 1 8 1 64' nl '1 0' nl '0' nl ...
     'ss 7 1 32767 -32768 1 2 1 0 1 64' nl '1 2' nl '0' nl ...
     'image 7 1 32767 -32768 1 2 1 0 1 64' nl '17 0' repmat(' 1', 1, 16) nl '0' nl ...
     'petable 2 2 1 0 0 2 1 0 1 64' nl '1 "epi64alt1k"' nl '0' nl ...
     'numshots 7 1 32767 -32768 1 2 1 0 1 64' nl '1 1' nl '0' nl];

function v = fieldOr(s, name)
v = [];
if isfield(s, name), v = s.(name); end

function writeText(f, text)
fid = fopen(f, 'w');
fwrite(fid, text, 'char');
fclose(fid);

function writeBytes(f, bytes)
fid = fopen(f, 'w');
fwrite(fid, bytes, 'uint8');
fclose(fid);

function writeLines(f, lines)
fid = fopen(f, 'w');
fprintf(fid, '%s\n', lines{:});
fclose(fid);

function writeStandIns(d)
% askuser answers Yes (editStimfileSave's question), without a dialog
mkdir(d);
writeLines(fullfile(d, 'askuser.m'), {
  'function r = askuser(question, varargin)'
  '% editstimfile_check''s stand-in: Yes to editStimfileSave''s question'
  'r = 1;'});

function removeStandIns(d)
if ~isempty(strfind(path, d))
  rmpath(d);
end
clear askuser

function b = readBytesIfFile(f)
b = [];
if isfile(f)
  fid = fopen(f, 'r');
  b = fread(fid, inf, 'uint8=>uint8');
  fclose(fid);
end

function restorePrefs(prefsFile, prefsExisted, prefsBytes)
% ~/.mrDefaults.mat as it was before the script (the figures' positions are saved into it)
if ~prefsExisted
  if isfile(prefsFile)
    delete(prefsFile);
    disp(sprintf('(editstimfile_check) Deleted %s, which mrTools made during the check', prefsFile));
  end
  return
end
if ~isequal(readBytesIfFile(prefsFile), prefsBytes)
  fid = fopen(prefsFile, 'w');
  if fid == -1
    warning('(editstimfile_check) Could not restore %s', prefsFile);
    return
  end
  fwrite(fid, prefsBytes, 'uint8');
  fclose(fid);
  disp(sprintf('(editstimfile_check) Restored %s as it was before', prefsFile));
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

function restoreBaseStimfile(had, value)
% the base workspace's 'stimfile' as it was before the script (section B clears it, Export
% assigns MATLAB's struct)
try
  if had
    assignin('base', 'stimfile', value);
    disp('(editstimfile_check) Put back the base workspace''s variable stimfile');
  elseif evalin('base', 'exist(''stimfile'', ''var'') == 1')
    evalin('base', 'clear stimfile');
  end
catch err
  warning('(editstimfile_check) Could not restore the base workspace''s stimfile: %s', ...
          err.message);
end

function cleanUp(st)
cd(st.origDir);
removeStandIns(fullfile(st.tmpDir, 'standins'));
timers = timerfindall('Tag', 'editstimfile_check');
for i = 1:numel(timers)
  try
    stop(timers(i));
    delete(timers(i));
  catch
  end
end
closeNewFigures(st.oldFigs);
try
  set(groot, 'DefaultFigureWindowStyle', st.figureStyle);
catch
end
restoreBaseStimfile(st.baseHadStimfile, st.baseStimfile);
restorePrefs(st.prefsFile, st.prefsExisted, st.prefsBytes);
clear global mrDEFAULTS
clear global gEditStimfile
clear global gEditStimfileCheck
for i = 1:numel(st.addedPaths)
  if ~isempty(strfind(path, st.addedPaths{i})), rmpath(st.addedPaths{i}); end
end
if exist(st.tmpDir, 'dir')
  rmdir(st.tmpDir, 's');
end

function name = findOne(folder, pattern)
% the name of the one file in folder that matches pattern (a wildcard: '*_stim17.mat'); an error
% unless exactly one does
d = dir(fullfile(folder, pattern));
d = d(~[d.isdir]);
if numel(d) ~= 1
  error('(editstimfile_check) %d files match %s in %s: exactly one expected', numel(d), pattern, ...
        folder);
end
name = d(1).name;
