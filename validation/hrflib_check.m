function hrflib_check(glmsingleDir)
% hrflib_check.m
%
%   usage: hrflib_check
%          hrflib_check(glmsingleDir)
%  purpose: MATLAB side of the validation of mrpytools' port of GLMsingle's HRF library
%           (src/mrpytools/analysis/prf/hrflibrary.py: getcanonicalhrflibrary, pchip,
%           base_library -- pRF (v2)'s hrfType 'GLMsingle library'). Writes
%           <this folder>/reference_hrflib.mat for tests/test_prf_hrflibrary_reference.py
%           (suite 'hrflib' of tests/_reference.py). Records what MATLAB itself computes --
%           nothing is assumed:
%           A. GLMsingle's own getcanonicalhrflibrary(duration, tr) for every pair of 13
%              durations (0, 0.04, 0.05, 0.06, 0.1, 0.15, 0.25, 1, 1.25, 1.5, 2, 3, 4 s) and
%              9 TRs (0.1, 0.5, 0.8, 1, 1.25, 1.5, 2, 2.5, 3 s), and the pairs (5.1 s, 1.1 s)
%              and (5.1 s, 2.2 s): the output as returned and its size; the boxcar length
%              k = max(1, round(duration/0.1)) and the query times 0:tr:(n-1)*0.1 as the .m
%              computes them; and whether the .m's statements, run here one by one on the
%              library loaded once, give its output bit for bit (stagesEqual). 0.25 s and
%              1.25 s are where MATLAB's round (halves away from zero) and round-half-to-even
%              differ (0.25/0.1 is exactly 2.5 in doubles); at (5.1 s, 1.1 s) and (5.1 s, 2.2 s)
%              MATLAB's colon includes the end point 55 s, which floor(55/1.1) + 1 points would
%              leave out; the TRs 0.8, 1.5 and 3 s do not divide 50 s;
%           A2. the statements' intermediate values for three pairs -- (1.5 s, 1.5 s): the pRF
%              kernel at the user's stimulus time step; (4 s, 0.8 s): the longest boxcar at a TR
%              that does not divide 50 s; (0.25 s, 2.5 s) --: conv2's output, the query times,
%              interp1's output before the normalisation (and pchip.m's), the rows' maxima, the
%              output;
%           B. interp1(x, y, xq, 'pchip') -- and pchip(x, y, xq), the .m its 'pchip' documents --
%              on designed vectors that take every branch of pchip's slopes: monotone data, a
%              local maximum and minimum, flat steps (equal values), slopes changing sign, the
%              end slopes kept, set to zero and clamped to 3*delta (at either end, also with
%              uneven spacing), unevenly spaced x, 2 and 3 points, a matrix y (its columns),
%              tiny and large values; queries at every knot (both ends included) and at a
%              quarter, a half and three quarters of every interval, and beside a knot; and
%              (group 'extra') queries outside the knots, a NaN query, unsorted and repeated
%              queries;
%           C. provenance: which getcanonicalhrflibrary.m ran (its path, its text, every copy on
%              the path), the .tsv it reads (path, size in bytes, SHA-256 -- by Java's
%              MessageDigest, else macOS's shasum), the library as load reads it (20 x 501),
%              which pchip.m and interp1.m; ref.meta (referenceMeta.m: the MATLAB version, the
%              date, the computer, the arguments) for validation/reference_manifest.json.
%           glmsingleDir (default '~/proj/GLMsingle/matlab'): GLMsingle's matlab folder, its
%           utilities folder or the repository's folder -- the folder holding
%           getcanonicalhrflibrary.m and its .tsv is put first on the path for the run, and the
%           path is put back as it was at the end. Every case is in its own try/catch: an error
%           is recorded (message and stack) and the run goes on. Needs neither mrTools nor a
%           session nor a toolbox; writes nothing but the reference; takes a few seconds.
%
%   example:
%     addpath ~/proj/mrPyTools/validation
%     hrflib_check

if nargin < 1 || isempty(glmsingleDir)
  glmsingleDir = '~/proj/GLMsingle/matlab';
  args = {};
else
  args = {glmsingleDir};
end
if isstring(glmsingleDir), glmsingleDir = char(glmsingleDir); end
thisDir = fileparts(mfilename('fullpath'));
ref = struct;
if exist('referenceMeta', 'file') == 2
  try
    ref.meta = referenceMeta(mfilename, args);
  catch err
    ref.metaError = err.message;
  end
end
ref.scriptVersion = 1;
ref.matlabVersion = version;
ref.date = datestr(now);
ref.computer = computer;

% GLMsingle's utilities first on the path for the run; the path is put back at the end (also
% after an error)
utilDir = findUtilities(glmsingleDir);
oldPath = path;
restorePath = onCleanup(@() path(oldPath)); %#ok<NASGU>
addpath(utilDir, '-begin');
clear('getcanonicalhrflibrary');

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% C. provenance: the .m that runs, the .tsv it reads, the library as load reads it
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
g = struct('given', glmsingleDir, 'utilDir', utilDir, 'mfile', '', 'mfileAll', {{}}, ...
           'mfileText', '', 'tsv', '', 'tsvBytes', [], 'tsvSha256', '', 'tsvSha256Method', '', ...
           'tsvSha256Error', '', 'err', '');
try
  g.mfile = which('getcanonicalhrflibrary');
  g.mfileAll = which('getcanonicalhrflibrary', '-all');
  g.mfileText = fileread(g.mfile);
  % the .tsv as getcanonicalhrflibrary finds it (its file0)
  g.tsv = strrep(g.mfile, 'getcanonicalhrflibrary.m', 'getcanonicalhrflibrary.tsv');
  info = dir(g.tsv);
  g.tsvBytes = info.bytes;
  [g.tsvSha256, g.tsvSha256Method, g.tsvSha256Error] = fileSha256(g.tsv);
catch err
  g.err = [err.message ' ' stackText(err)];
end
ref.glmsingle = g;
ref.base = [];
ref.baseErr = '';
try
  ref.base = load(g.tsv)';      % as getcanonicalhrflibrary loads it: 20 HRFs x 501 time points
catch err
  ref.baseErr = [err.message ' ' stackText(err)];
end
ref.pchipFile = which('pchip');
ref.interp1File = which('interp1');

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% A. getcanonicalhrflibrary(duration, tr) for the designed pairs
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
durations = [0 0.04 0.05 0.06 0.1 0.15 0.25 1 1.25 1.5 2 3 4];
trs = [0.1 0.5 0.8 1 1.25 1.5 2 2.5 3];
extraPairs = [5.1 1.1; 5.1 2.2];
ref.durations = durations;
ref.trs = trs;
ref.extraPairs = extraPairs;
pairs = zeros(0, 2);
for iD = 1:numel(durations)
  for iT = 1:numel(trs)
    pairs(end+1, :) = [durations(iD) trs(iT)]; %#ok<AGROW>
  end
end
pairs = [pairs; extraPairs];
lib = newLibraryCase(0, 0);
lib(1) = [];
for i = 1:size(pairs, 1)
  lib(end+1) = libraryCase(pairs(i, 1), pairs(i, 2), ref.base); %#ok<AGROW>
end
ref.library = lib;

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% A2. the intermediate values of three pairs
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
stagePairs = [1.5 1.5; 4 0.8; 0.25 2.5];
ref.stagePairs = stagePairs;
st = newStageCase(0, 0);
st(1) = [];
for i = 1:size(stagePairs, 1)
  s = newStageCase(stagePairs(i, 1), stagePairs(i, 2));
  try
    r = stages(stagePairs(i, 1), stagePairs(i, 2), ref.base);
    s.k = r.k;
    s.conv = r.conv;
    s.tq = r.tq;
    s.raw = r.raw;
    s.rowMax = r.rowMax;
    s.out = r.out;
  catch err
    s.err = err.message;
    s.errStack = stackText(err);
  end
  try
    % pchip.m on the same convolved library (pchip takes the series along the last dimension)
    s.rawPchip = pchip((0:size(s.conv, 2)-1)*0.1, s.conv, s.tq);
  catch err
    s.errPchip = err.message;
  end
  st(end+1) = s; %#ok<AGROW>
end
ref.stages = st;

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% B. interp1(x, y, xq, 'pchip') on designed vectors ([] as xq: every knot, and a quarter, a half
%    and three quarters of every interval -- queryPoints)
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
xLinear = [0 0.5 1.25 2 3.5];
yLinear = 2*xLinear + 1;
yTiny = 1e-9*[0 1 3 2 2.5 -1];
yLarge = 1e6 + [0 1 3 2 2.5 -1];
yFour = [[0 1 2 4 5 9]', [0 2 3 2.5 1 0]', [1 1 2 2 2 3]', [0 1 -1 1 -1 0]'];
yTwo = [1 3; 2 -1];
yThree = [[0 2 1]', [1 1 1]', [5 -1 1]'];
xProducts = (0:30)*0.1;
yProducts = sin(2*xProducts).*exp(-xProducts);
qProducts = 0:0.35:3;
yFive = [0 1 0.5 2 1.5];
qEnds = [0 1e-12 1 2-1e-15 2 2+1e-15 3 4-1e-12 4];
B = {
  'monotone increasing, even spacing', 'core', 0:5, [0 1 3 4 7 8], []
  'monotone decreasing, uneven spacing', 'core', [0 0.3 1 1.2 2.5 4], [10 9.5 6 5.9 2 1.5], []
  'a local maximum and a local minimum', 'core', 0:6, [0 2 3 1 -1 0 2], []
  'flat steps (equal values)', 'core', 0:7, [0 0 1 1 2 2 2 3], []
  'slopes changing sign (oscillation)', 'core', 0:6, [0 1 -1 1 -1 1 0], []
  'end slopes set to zero at both ends', 'core', 0:3, [0 1 5 6], []
  'end slopes clamped to 3*delta at both ends', 'core', 0:4, [0 1 -4 1 0], []
  'uneven spacing: left end zero, right end clamped', 'core', [0 0.5 2.5 3.5 3.75], [0 0.5 14.5 34.5 34.25], []
  'uneven spacing: left end clamped, right end zero', 'core', [0 0.25 1.25 3.25 3.75], [0 0.25 -9.75 -25.75 -26.25], []
  'end slopes kept (no correction)', 'core', 0:4, [0 2 3 3.5 3.7], []
  'flat first and last intervals', 'core', 0:4, [1 1 2 3 3], []
  'two points (linear)', 'core', [1 3], [2 -1], []
  'three points, a maximum in the middle', 'core', [0 1 3], [0 2 1], []
  'three points, monotone, uneven spacing', 'core', [0 2 2.5], [1 2 4], []
  'constant', 'core', 0:4, [2.5 2.5 2.5 2.5 2.5], []
  'linear data (equal deltas), uneven spacing', 'core', xLinear, yLinear, []
  'uneven spacing, every interior branch', 'core', [-2.5 -1 0.25 0.5 3 3.2 6], [1 -2 -2 0.5 4 3.9 -1], []
  'tiny values (1e-9)', 'core', 0:5, yTiny, []
  'large values with an offset (1e6)', 'core', 0:5, yLarge, []
  'matrix y: four columns', 'core', [0 0.5 1.5 2 3.5 4], yFour, []
  'two points, matrix y', 'core', [0 2], yTwo, []
  'three points, matrix y', 'core', [0 1 3], yThree, []
  'knots as products, queries by colon (the library''s pattern)', 'core', xProducts, yProducts, qProducts
  'queries at the ends, at a knot and just beside them', 'core', 0:4, yFive, qEnds
  'queries outside (extrapolation)', 'extra', 0:4, yFive, [-1 -0.25 4.25 5]
  'a NaN query', 'extra', 0:4, yFive, [0.5 NaN 2.5]
  'unsorted and repeated queries', 'extra', 0:4, yFive, [3.5 0.5 2 0.5 4 0 1.25]
  };
pc = newPchipCase('', '', [], [], []);
pc(1) = [];
for i = 1:size(B, 1)
  pc(end+1) = pchipCase(B{i, :}); %#ok<AGROW>
end
ref.pchip = pc;

outFile = fullfile(thisDir, 'reference_hrflib.mat');
% plain save (v7): mrpytools cannot read HDF5/-v7.3 files
save(outFile, 'ref', '-v7');
nLibErr = sum(~cellfun(@isempty, {lib.err}));
nUnequal = sum(~[lib.stagesEqual]);
nPchipErr = sum(~cellfun(@isempty, {pc.err}));
fprintf('(hrflib_check) getcanonicalhrflibrary: %s\n', g.mfile);
fprintf('(hrflib_check) its library: %s, %s bytes, SHA-256 %s (%s)\n', g.tsv, ...
        num2str(g.tsvBytes), g.tsvSha256, g.tsvSha256Method);
fprintf(['(hrflib_check) %d library cases (%d errors, %d differing from the .m''s statements), ' ...
         '%d stage cases, %d pchip cases (%d errors)\n'], numel(lib), nLibErr, nUnequal, ...
        numel(st), numel(pc), nPchipErr);
fprintf('(hrflib_check) wrote %s\n', outFile);

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
function utilDir = findUtilities(d)
% the folder holding getcanonicalhrflibrary.m and getcanonicalhrflibrary.tsv: d itself,
% d/utilities or d/matlab/utilities (d: GLMsingle's matlab folder, its utilities folder or the
% repository's folder; '~' expanded, a relative path taken from the current folder)
if strncmp(d, '~', 1)
  d = [getenv('HOME') d(2:end)];
end
if isempty(regexp(d, '^([A-Za-z]:)?[\\/]', 'once'))
  d = fullfile(pwd, d);
end
candidates = {d, fullfile(d, 'utilities'), fullfile(d, 'matlab', 'utilities')};
for i = 1:numel(candidates)
  if isfile(fullfile(candidates{i}, 'getcanonicalhrflibrary.m')) && ...
     isfile(fullfile(candidates{i}, 'getcanonicalhrflibrary.tsv'))
    utilDir = candidates{i};
    return
  end
end
error(['(hrflib_check) No getcanonicalhrflibrary.m with its getcanonicalhrflibrary.tsv in %s, ' ...
       '%s or %s: give the folder of your GLMsingle copy''s MATLAB code, e.g. ' ...
       'hrflib_check(''~/proj/GLMsingle/matlab'')'], candidates{:});

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
function c = newLibraryCase(duration, tr)
c = struct('duration', duration, 'tr', tr, 'k', [], 'nConv', [], 'tq', [], 'hrfs', [], ...
           'size', [], 'stagesEqual', false, 'err', '', 'errStack', '', 'stagesErr', '');

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
function c = libraryCase(duration, tr, base)
% one call of getcanonicalhrflibrary, and its statements run one by one on the library loaded
% once (stages: the same expressions as the .m)
c = newLibraryCase(duration, tr);
try
  h = getcanonicalhrflibrary(duration, tr);
  c.hrfs = h;
  c.size = size(h);
catch err
  c.err = err.message;
  c.errStack = stackText(err);
end
try
  s = stages(duration, tr, base);
  c.k = s.k;
  c.nConv = size(s.conv, 2);
  c.tq = s.tq;
  c.stagesEqual = isempty(c.err) && isequal(s.out, c.hrfs);
catch err
  c.stagesErr = [err.message ' ' stackText(err)];
end

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
function s = stages(duration, tr, base)
% getcanonicalhrflibrary's statements one by one (GLMsingle's .m, the same expressions), on the
% library loaded once (base = load(tsv)'): the boxcar length, conv2's output, the query times,
% interp1's output, the rows' maxima, the normalised output
if duration == 0
  duration = 0.1;
end
trold = 0.1;
s.k = max(1, round(duration/trold));
s.conv = conv2(base, ones(1, s.k));
s.tq = 0:tr:(size(s.conv, 2)-1)*trold;
s.raw = interp1((0:size(s.conv, 2)-1)*trold, s.conv', s.tq, 'pchip')';
s.rowMax = max(s.raw, [], 2);
s.out = s.raw ./ repmat(s.rowMax, [1 size(s.raw, 2)]);

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
function s = newStageCase(duration, tr)
s = struct('duration', duration, 'tr', tr, 'k', [], 'conv', [], 'tq', [], 'raw', [], ...
           'rowMax', [], 'out', [], 'err', '', 'errStack', '', 'rawPchip', [], 'errPchip', '');

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
function p = newPchipCase(name, group, x, y, xq)
p = struct('name', name, 'group', group, 'x', x, 'y', y, 'xq', xq, 'out', [], 'size', [], ...
           'err', '', 'errStack', '', 'outPchip', [], 'errPchip', '');

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
function p = pchipCase(name, group, x, y, xq)
% interp1(x, y, xq, 'pchip') -- and pchip.m, which interp1's 'pchip' documents -- on one
% designed case ([] as xq: queryPoints(x)); y a row (one series) or a matrix (its columns)
if isempty(xq)
  xq = queryPoints(x);
end
p = newPchipCase(name, group, x, y, xq);
try
  o = interp1(x, y, xq, 'pchip');
  p.out = o;
  p.size = size(o);
catch err
  p.err = err.message;
  p.errStack = stackText(err);
end
try
  if isvector(y)
    p.outPchip = pchip(x, y, xq);
  else
    p.outPchip = pchip(x, y.', xq).';    % pchip takes the series along the last dimension
  end
catch err
  p.errPchip = err.message;
end

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
function xq = queryPoints(x)
% every knot, and a quarter, a half and three quarters of every interval, sorted (a row)
h = diff(x);
inner = x(1:end-1) + [0.25; 0.5; 0.75] .* h;      % 3 x (n-1) (implicit expansion)
xq = sort([x, reshape(inner, 1, [])]);

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
function [hex, method, problem] = fileSha256(f)
% the SHA-256 of a file's bytes, as 64 lower-case hex digits: Java's MessageDigest, else macOS's
% shasum -- '' and why when neither works
hex = '';
method = '';
problem = '';
try
  fid = fopen(f, 'r');
  if fid < 0
    error('cannot open %s', f);
  end
  bytes = fread(fid, inf, '*uint8');
  fclose(fid);
  md = java.security.MessageDigest.getInstance('SHA-256');
  md.update(typecast(bytes(:), 'int8'));
  digest = typecast(int8(md.digest()), 'uint8');
  hex = sprintf('%02x', double(digest));
  method = 'java.security.MessageDigest';
  return
catch err
  problem = ['Java: ' err.message];
end
try
  [status, out] = system(sprintf('shasum -a 256 "%s"', f));
  tok = regexp(out, '[0-9a-f]{64}', 'match', 'once');
  if status == 0 && ~isempty(tok)
    hex = tok;
    method = 'shasum -a 256';
    return
  end
  problem = sprintf('%s; shasum: status %d, %s', problem, status, strtrim(out));
catch err
  problem = sprintf('%s; shasum: %s', problem, err.message);
end

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
function t = stackText(err)
% the first five frames of an error's stack, 'name:line ' each
t = '';
for i = 1:min(5, length(err.stack))
  t = [t sprintf('%s:%i ', err.stack(i).name, err.stack(i).line)]; %#ok<AGROW>
end
