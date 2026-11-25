function meta = referenceMeta(scriptName, args)
% referenceMeta.m
%
%   usage: ref.meta = referenceMeta(mfilename, {arguments as they were passed})
%  purpose: provenance of a validation reference file, kept in ref.meta by every check script
%           (phase0_check ... glm_check): the MATLAB version, the mrTools checkout (its git
%           commit and whether it has local changes), the mrPyTools commit of the check
%           script, the date, the computer, the script and its arguments.
%           tools/reference_manifest.py --update copies them into
%           validation/reference_manifest.json; the end of every pytest run shows them.
%
%           Nothing here may stop a validation run: whatever cannot be found is left empty
%           ('' or []), e.g. the commits when git is not on MATLAB's path or mrTools is not a
%           git checkout.
%
%   example (in a check script, before its arguments are changed):
%     ref = struct;
%     ref.meta = referenceMeta(mfilename, {sessionDir});

if nargin < 1, scriptName = ''; end
if nargin < 2, args = {}; end
if ~iscell(args), args = {args}; end

meta = struct;
meta.matlabVersion = version;
meta.date = datestr(now, 'yyyy-mm-dd HH:MM:SS');
meta.computer = computer;
meta.script = scriptName;
meta.arguments = args;
% mrTools: the checkout that holds mrLoadRet.m (<mrTools>/mrLoadRet/mrLoadRet.m)
meta.mrToolsDir = '';
meta.mrToolsCommit = '';
meta.mrToolsModified = [];
try
  w = which('mrLoadRet');
  if ~isempty(w)
    meta.mrToolsDir = fileparts(fileparts(w));
    [meta.mrToolsCommit, meta.mrToolsModified] = gitState(fileparts(w));
  end
catch
end
meta.mrLoadRetVersion = [];
try
  meta.mrLoadRetVersion = mrLoadRetVersion;
catch
end
% mrPyTools: the checkout this file is in (its steps and probes files decide what is recorded)
meta.mrPyToolsCommit = '';
meta.mrPyToolsModified = [];
try
  [meta.mrPyToolsCommit, meta.mrPyToolsModified] = gitState(fileparts(mfilename('fullpath')));
catch
end

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
function [commit, modified] = gitState(dirName)
% the commit checked out in the git repository holding dirName, and whether tracked files have
% local changes ('' and [] if git cannot tell); the commit is picked out of the output, so that
% a shell that prints something at start-up does no harm
commit = '';
modified = [];
[status, out] = system(sprintf('git -C "%s" rev-parse HEAD', dirName));
if status ~= 0, return, end
hashes = regexp(out, '[0-9a-f]{40}', 'match');
if isempty(hashes), return, end
commit = hashes{end};
[status, out] = system(sprintf('git -C "%s" status --porcelain --untracked-files=no', dirName));
if status == 0
  % porcelain lines start with a two-letter status code; anything else is shell noise
  modified = ~isempty(regexp(out, '(^|\n)[ MTADRCU?!]{2} ', 'once'));
end
