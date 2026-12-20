# HANDOFF history: what each session did

Moved out of HANDOFF.md unchanged on 2026-12-15 (session 21), when HANDOFF.md had grown to
363 KB: the status paragraphs of each update (newest first), every "What session N did"
section and the notes from sessions 1-10. HANDOFF.md keeps the current state, the open items,
the decisions and how the work is done; it names this file where history is needed. Later
sessions append their "What session N did" sections here, newest at the top of the
sessions' part.

## Status paragraphs of HANDOFF.md, newest first (to session 21)

Last updated: 2026-12-16, session 21: **a second design review, its restructurings, and the
cross-validated pRF mode with its comparison tool** (his choice: review first, then model
comparison). Two independent reviews (notes/09_design_review_2.md); his picks: pRF's fitting
engine extracted (analysis/prf/pool.py), the record design for cross-validation
(analysis/prf/signature.py, fields.py, core/provenance.py), guard-rail tests
(tests/test_layering.py, tests/test_mlab_rule.py) with the drifted MATLAB-helper copies replaced.
Then **pRFGUI's crossval box is the port's cross-validated mode** (rows crossvalFolds, 4, and
crossvalFullFit, on; each scan's d.crossValidation; overlays cvR2, cvr; `matlab=True` ignores the
box as MATLAB) and **tools/prf_compare_cv.py** compares two such analyses (voxels selected by a
third, per-ROI dcvR2 with notes/08's tests and caveats, random effects across subjects, a dcvR2
map) -- each step reviewed independently and fixed (docs/differences/prf.md; README). Also:
docs/differences.md split by subsystem into docs/differences/ (his yes); this file's history in
notes/handoff_history.md and the open items' full text in notes/open_items_detail.md (his yes:
363 KB -> 124 KB). His session-20b re-run (2026-12-15 15:58): 102 of 102; his answer: a constant
scaled model's r2 = 0 stays. Sandbox: 27 parts, 5002 passed. **Next for him: Open items (m)** --
his Mac runs, then his first real model comparison on lV1/rV1. Earlier status paragraphs, every
"What session N did" and the notes of sessions 1-10: **notes/handoff_history.md**.

Last updated: 2026-12-11, session 20 part 2: **his session-20 runs read** -- the GUI tests
**203 of 203**, the non-GUI suite 4893 of 4896 (every real-data test found its data through
tests/local_data_paths.json): the 3 failures, all in tests/test_tutorial_prf.py, had one cause,
**a fit whose scaled model is constant reports r2 0/0 up to rounding** -- tutorial 7's voxel
(5, 9, 8), without a response, starts at an RF off the stimulus (the prefit) and ends there:
r2 3e-29 in the sandbox, NaN on his Mac, where r2's threshold let it through (maskOverlay's
`| isnan`) and step 8 counted 127 voxels. **Fixed by default: such a fit reports r2 0**
(fit.py `_constant_scaled`; the optimizer, the parameters and r unchanged; `matlab=True` the
computation's own value) -- open to his veto; the tutorial's troubleshooting text corrected (it
said the threshold hides NaN voxels). His two answers: his e-mail stays as the commits' author,
the mockup's renders stay ('What session 20 part 2 did'; his re-run: Open items 00000 (l)).
Before: 2026-12-11, session 20: **the repository is public (his step, 2026-12-10):
every subject code, scan date, data path and personal detail taken out of the current files**
(his request; his clarification: the coded identifiers cannot be linked to a person, but he wants
them out of the repository -- the git history need not be rewritten). The tests find the data
through five environment variables or tests/local_data_paths.json (not in git;
tests/_example_data.py) and derive every name that carries an ID or a date from the data at run
time; the MATLAB check scripts find their files by pattern (validation/*.m, `findOne`); the
reference commands and the manifest's arguments name the data by placeholders, filled in from
the computer's configuration when shown; this computer's private notes are in HANDOFF.local.md
(not in git); **tests/test_public_repo.py fails when such a detail comes back** (it computes the
data's names from the configured data). Every test outcome unchanged; the sandbox suite with all
five data sets: 4858 passed ('What session 20 did'; his runs: Open items 00000 (l)). Before:
2026-12-09, session 19 part 2: **the upside-down stimulus corrected** (his
request): Display stimulus shows the images as presented (MATLAB's flips them once more), and
pRFPlot's / dispModelFit's RF and stimulus panels number their y axis upwards (MATLAB's labels
are upside down); `matlab=True` keeps MATLAB's ("What session 19 part 2 did"). Before:
2026-12-09, session 19: **tutorials 6 (retinotopy with corAnal) and 7 (pRF
fitting)** (his request; his answers: Decisions, "His answers on tutorials 6-7" -- tutorial 1-3's
session, an ROI drawn on slices, core path then "Going further"; no surfaces or flat maps yet),
each written on a synthetic retinotopy subject with real mglRetinotopy stimfiles (its timing
checked against his 7T stimfiles, which he connected), two reviews each, fixed; and the pRF fixes
they uncovered: **every model drops the runs' junk frames** (MATLAB's default Gaussian dropped
none: NaN fits on concatenations of runs with junk frames), **the stimulus' coordinates at the
drawn pixel centres in the degrees mgl drew** (his two answers; matlab=True keeps MATLAB's 0.8 /
2 % larger grid), **prefitOnly's r2** the fit's own (MATLAB's ~1e4 too small on a concatenation),
the merge function registered by the driver, the stimulus cache keyed on the linked stimfiles,
gaussian-css's warnings quiet; Average's fallback crash (scans 3-4), U+2212 minus accepted,
fractional shifts refused; the session helpers' mrReadme question (GUI tests) fixed. The sandbox
suite has twenty parts now ("What session 19 did"; his runs: Open items 00000 (k)). Before:
2026-12-08, session 18 part 2: **his session-18 runs read, and a guide page for
mr_disp_overlay** -- his runs (Open items 00000 (j)): **dispoverlay_check recorded, 71 of 71**
(every prediction of MATLAB's behaviour held; manifest recorded), the non-GUI suite **4808
passed**, the GUI tests **202 of 203**: the one error was test-side -- the session helpers ran
mr_init under the test's QtUI, so mrReadme's question "Do you want to append any notes?" was a
real modal box waiting for a click (he had been answering it by hand: 304 s and 223 s on
2026-12-05, 70 s and 56 s today; most likely also his "frozen" run of 2026-12-06); fixed in
tests/_session_factory.py, test_setstimfile.py, test_prf_driver.py. **docs/mr_disp_overlay.md**
(his answers: a task-organised guide page; examples computed from data -- tSNR, correlation with
the stimulus model, a difference of conditions, a map into erAnal, saving, NIfTI from other
programs, a figure), tested by tests/test_dispoverlay_guide.py; two reviews applied. Code fixed on
the way: load_scan with a group name (crashed), cmap names of mrTools' grays-then-colours maps
(0 grays, 256 colours), **an implicit open after any read-only session is read-only**
(core/mlr.py mr_globals: a script whose window closed its session reopened the current folder's
-- maybe another session -- writable), the CLI help's examples safe when cut ("What session 18
part 2 did"). Before: 2026-12-07, session 18: **mrDispOverlay in the window, and `mrpytools
disp-overlay`** (his request: "a port of mrDispOverlay, which is an incredibly useful and
important tool"; his answers: Decisions, "His answers on mrDispOverlay") -- `mr_disp_overlay(map,
1, 2)` opens the mrLoadRet window in-process with the map installed (IPython/Jupyter: live, the
prompt returns, Qt's event loop turned on if none runs; a plain script waits until the window
closes, or `block=False` + `wait_for_windows()`); `get_mlr_view()` (getMLRView); the terminal
command for NIfTI maps made by other programs (File > Import > Overlay's reader);
validation/dispoverlay_check.m (66 cases) waits for his MATLAB run. Two Fable reviews (Python 11
findings, MATLAB check 3 wrong predictions) fixed -- among them **read-only now sticks to the
folder for the process** (a session closed read-only is reopened read-only, also implicitly: a
script's second window would have written mrLastView.mat into his example data),
`open_session(folder, read_only=True)`, every refusal before the window opens, maps copied,
`--name`; **save_analysis prints MATLAB's 'Saving <file>...done'**. His session-17 run (09:23)
passed: 385 of 385 ("What session 18 did"; his runs: Open items 00000 (j)). Before: 2026-12-06
(night), session 17: **tutorial 5, GLM_v2 -- "everything"** (his answers:
tutorial 4's session; the whole of GLM_v2, not only the core): docs/tutorials/05_glm.md -- the
design, the HRF, contrasts/T, F, overlays and thresholds, FDR/FWE, glmPlot, scripts; then HRF
models (derivative, deconvolution, boxcar), ROI-based tests, all the GLM_v2 interrogators --,
tested end to end; two reviews (newcomer 21, code/statistics 16) applied; code fixed on the way:
lists in GLM_v2 scripts saved as cells, **saveName kept in scripts (his answer)**, rank-deficient
F-test matrices refused (the dialog stays MATLAB's: his answer), warnings for MATLAB's silent
script rules, findMaxRoi's message, **getStimvol's 'Block' durations with junk frames** (MATLAB
ends a run's last block early, even negative; `matlab=True`) ("What session 17 did"). Before:
2026-12-06 (16:30): **all of session 16's test runs pass on his Mac** -- GUI 192 of
192 (after a freeze in a whole run that did not recur; a modal-dialog watchdog added), the
non-GUI suite (4663: every session-based MATLAB comparison of eventRelated / GLM / GLM_v2 with
matlab=True and every new test passed; 27 test-side failures fixed, re-run 182 of 182). Left:
his read and click-through of tutorial 4; next, tutorial 5 (GLM_v2). Before: 2026-12-06
(13:10), session 16 part 2: **his answer on Averages whose stimfiles
differ -- allowed, with a warning** ("one might want to create an average for a different
purpose"): getStimvol takes the first's events (MATLAB's) and warns once how they differ,
`mrpytools check-session` notes them without counting; **his stimvol_check run read** (12:52):
55 of 55 after a test fix for R2025b's warning markup; his loadROITSeries re-run (yesterday
21:59) 164 of 164. Before: 2026-12-06, session 16: **tutorial 4, event-related analysis (deconvolution)**, and
the code it needed -- his answers (Decisions, "His answers on tutorial 4"): event-related with
deconvolution first (GLM_v2 later); **the model detrended like the data by default** in
eventRelated, the old GLM and GLM_v2 (MATLAB filters its model without the detrend concatTSeries
applies to the data: responses biased by a few percent, 10-20 % with 'Detrend only';
`matlab=True` reproduces MATLAB; the record `mrpytoolsStatistics` + `mrpytoolsStatisticsVersion`
2); **getStimvol's event-time and AFNI stimfiles ported**; **set-stimfile flags a stimfile whose
volume count does not fit its scan and skips it in its first guess**; also: stimfile pairing
refused when runs and stimfiles don't pair (MATLAB misplaces events or crashes) and reported by
`mrpytools check-session`, load_analysis (loadAnalysis), MATLAB's dialog titles ('Set
parameters'), eventRelatedPlot's error bars (API). Five Fable reviews, every finding fixed;
validation/stimvol_check.m (52 cases) waits for his MATLAB run (Open items 00000 (h)) ("What
session 16 did"). Before: 2026-12-05 (night, 21:50), session 15 part 6: **loadROITSeries validated against his
MATLAB** -- loadroitseries_check (87 cases, 19 of them MATLAB's crashes, as predicted) recorded
21:43; his Mac run of 21:46 (validation/out/session15e.xml): 200 of 258 passed, the 58 failures
all in the reference test, all from one thing -- his path's disppercent is mgl's
(mgl/utils: '<message>: ' and the percentage overwritten with tput sc / rc, escape sequences
in evalc's capture), not mrTools' own (backspaces): the port now prints mgl's line,
'(loadROITSeries) Loading tSeries for lV1 from Raw: 1: took 0 secs 52 ms', and the test reads
the capture as a terminal shows it; R2025b's help markup (<strong>) in test_no_arguments.
Then 85 of 85: every prediction of MATLAB's behaviour held (crashes, the view's ROIs, the
one-character ROI, the shifted box, fileparts([]) errors) ('What session 15 part 6 did').
Before: 2026-12-05 (night), session 15 part 5: **a port of loadROITSeries with every
option** (his request before tutorial 4; his answers: the view's ROIs untouched, matched voxels
outside the target scan get NaN) -- io/roitseries.py `load_roi_tseries` = `loadROITSeries`, its
docstring the extensive help he asked for, core/getargs.py (getArgs), getROICoordinatesMatching;
reviewed (15 findings) and fixed; validation/loadroitseries_check.m (87 cases) waits for his
MATLAB run (Open items 00000 (g)); the tutorials resume after it ("What session 15 part 5 did").
Before: 2026-12-05 (evening, 15:47): **his non-GUI tests after 3a0d7dc pass on his Mac --
281 of 281** (setStimfile's, its MATLAB reference's with --require-reference, selectInList's,
edit/info's, the tutorials' and mrAlign's file tests: validation/out/session15c.xml); he pushed
(origin/main = 3a0d7dc). Every test run of session 15 is now done; left are the click-throughs
(Open items 00000 (c)-(f)) and the next tutorial's topic. Before: 2026-12-05 (evening, later),
session 15 part 4: **his runs read** --
setstimfile_check recorded (MATLAB R2025b Update 7, 15:31): 24 of the 25 reference tests passed
at once, MATLAB's error cases as predicted; the one difference (groupInfo of an unknown group name:
MATLAB prints viewGet's own line before groupInfo's) fixed, now 25 of 25; his
**`sprintf('[%s|%s]', '', 'x')` = '[|x]'** settled the selectInList question -- an empty text
prints nothing, so a scan with the description '' is listed '1: (run01.nii)' as in MATLAB (the
port showed '1:run01.nii ('); the GUI tests 191 of 191 (15:19-15:30, the four new Set Stimfiles
tests among them). Left then: the non-GUI command of (f), the click-throughs (Open items
00000 (c)-(f)) and the next tutorial's topic ("What session 15 part 4 did"). Before: 2026-12-05
(evening), session 15 part 3: **a port of gru's setStimfile** (his
request mid-turn; his answers: terminal command + script function + a window dialog, MATLAB's
traps fixed): `mrpytools set-stimfile [session]`, `set_stimfile(session, association=...)`,
Edit > Scan > Set Stimfiles...; reviewed (a working non-mgl link was lost on y/OK as in MATLAB:
now kept, -1 / "Keep: ..."), fixed; and his note **"Edit > Scan > Info doesn't show linked stim
files"**: Scan Info now has MATLAB scanInfo's stimFilenames rows and the scan's .mat params
("What session 15 part 3 did"); his MATLAB run (setstimfile_check) and GUI tests pending (Open
items 00000 (f)). Before: 2026-12-05 (afternoon), session 15 part 2: **tutorials 2 (motion compensation) and
3 (alignment)** -- his answers (two tutorials; mrTools' two-step alignment route; slice-time
correction advised off, no code change), tested end to end on synthetic data (motion recovered to
0.1 mm, the export to 0.5 mm); two Fable reviews found real traps, now fixed in the code too:
**Save Alignment with a run as source replaced the run's motion-compensation .mat** (now refused),
**a destination with sform_code 0 gave a silently wrong alignment** (now refused; codes 2/4 warn),
'~' in volumeDirectory ignored; motion compensation's 'Mean of empty slice' warning silenced
("What session 15 part 2 did"); his new request mid-turn: **a port of setStimFile** (next).
Before: 2026-12-05 (morning): **his runs of session 15's tests pass** -- the GUI tests 187 of
187 (the eleven new, the ten repaired), mrInit's and the tutorial's 65 of 65 on his Mac; the
click-through and tutorial 2's topic are left (Open items 00000). Before: 2026-12-05 (night), session 15: **tutorials begun, and `mrpytools init`** -- his
request "build some tutorials explaining how to use mrPyTools ... the first tutorial to explain how
to init a new session given a bunch of nifti files"; mrInit was reachable from Python only, so (his
choice) **MATLAB's two mrInit dialogs first** (`mrpytools init [session]`: the per-scan rows with
the scanNum stepper, mrInitJunkFrames, mrInitCopyParameters), then **docs/tutorials/** (README +
01_new_session.md, tested end to end by tests/test_tutorials.py); two Fable reviews (code; the
tutorial read as a newcomer) found real problems, all fixed ("What session 15 did"); his GUI tests
and click-through pending (Open items 00000). Before: 2026-12-04 (afternoon), session 14 part 5: **model comparison begun** -- his five
decisions on notes/08 (Decisions, "His answers on model comparison"), the cross-validation core
(src/mrpytools/analysis/prf/crossval.py: stratified folds, sub-concatenations, cvR2 / cvr, the
sign-flip test; no leakage tested) and realistic truths from 200 of his V1 voxels
(tools/prf_v1_truths.py, FreeSurfer V1 labels mapped in memory); and **a divNorm problem found
before the simulation**: pRF_divNorm.m convolves before it divides, so with the library's HRFs
(17 of 20 have an undershoot) its denominator crosses zero -- his choice: a port-only
'divNorm-neural' that divides first (built), and **the model-recovery simulation run** (CSS vs
divNorm-neural: hard to tell apart per voxel; per ROI "divNorm-neural better" is trustworthy,
"CSS better" is not; divNorm-neural's local optima cost power), then his choice of **the option
nestedStart** (a second fit from the Gaussian's point, the better kept; on by default for
divNorm-neural), reviewed and fixed, and the simulation again: per-ROI power 99-100 % both ways,
no wrong-direction calls (Open items 0000a; notes/08's last sections). Suite: sixteen parts now
(prf4). Before: 2026-12-04
(morning), session 14 part 4: his runs of 07:19-07:26 read --
**AFNI's own Conv_PRF_6 v1.2 draws exactly the port's elliptical RF** (images to float32
rounding, the pixel mapping as expected, time courses exact; the pre-2018 program crashed on 83
frames: script version 4 gives it 144, his re-run pending), **the HRF library is GLMsingle's
MATLAB to 0.06 eps** (hrflib recorded), every GUI test (176) and every other pRF test passes;
next: his proposal request for model comparison (notes/08_prf_model_comparison.md). Before:
2026-12-04 (night), session 14 part 3: **the AFNI script's failure explained and
the script rewritten in POSIX sh** (tcsh needs a quoted here-document's end line quoted too; the
sh version runs end to end here with stand-in AFNI programs), and **the GLMsingle HRF library**
-- his request "use the HRF library from glmsingle to choose the best HRF for each particular
voxel" -- as an HRF option for every rfType (his answers: Decisions, "His answers on the HRF
library"), with a MATLAB check against GLMsingle itself and a simulation of his hypothesis (it
holds for efficiency and stability, partly for accuracy); reviewed and fixed with Fable agents;
suite 3918 passed, 49 skipped ("What session 14 part 3 did"; his runs: Open items 0000). Before:
2026-12-03 (evening), session 14 part 2: his runs of 20:16-20:39 read -- every pRF
test (348) and every GUI test (175) passes on his Mac; the benchmark: the lean objective 2.2-2.7x
with one worker, 1.4-1.6x with 20 (scaling limited, probably by memory bandwidth); **the AFNI
script wrote nothing** (explained in part 3). Before:
2026-12-03 (later), session 14: **an elliptical pRF model, 'gaussian-elliptical'**
-- his request "a new model that allows for elongated, elliptical pRFs ... following Silson et
al." -- after Silson et al. 2018 as corrected (AFNI Conv_PRF_6 v1.2's parameters) inside pRFv2's
machinery; his five answers (Decisions, "His answers on the elliptical model"); an AFNI reference
check he runs once, a recovery / noise-floor simulation tool (the Lerma-Usabiaga test passes:
circles come back circular; noise inflates sigmaRatio for small pRFs under every optimizer);
reviewed and fixed with Fable agents; suite 3832 passed, 43 skipped ("What session 14 did"; his
runs: Open items 0000). Before: 2026-12-03, session 13: **pRF (v2) speed for whole-brain fits** -- a Fable
performance review, then (his answers: "I use all of the rfTypes", try the lean evaluation and
the zero-pixel pruning, the worker count settable with the machine's cores printed) the lean
objective (analysis/prf/lean.py, 1.5-3.5 x per voxel), the worker count as a dialog row with no
cap of 8 (his Mac: an M1 Ultra, 20 cores), BLAS pinned in each worker, no barrier per block of
240 voxels, tools/prf_bench.py; reviewed and fixed with Fable agents; suite 3753 passed, 35
skipped ("What session 13 did"; his runs: Open items 0000). Before: 2026-12-02 (night), session 12 part 8: his re-runs checked -- **pRF (v2) is
validated against his MATLAB**: every prf and prffit test passes on his Mac (22:00; five test
tolerances derived again on the way), only the click-through left -- and the example session's mrLastView.mat, rewritten by
mrPyTools at 17:10:46 (his GUI run without --read-only), restored from his backup at 21:13: the suite
passes whole, 3701 passed, 35 skipped (Open items 000, 00.2; "What session 12 part 8 did"). Before: 2026-12-02 (afternoon), session 12 part 7: his GUI tests and MATLAB runs checked --
interp_check's F2f agrees, one GUI test's own error fixed, both pRF scripts fixed for two
MATLAB-side problems and to be run again, MATLAB's mgl 3 redraws equal the port's 'metal'
renderer bit for bit ("What session 12 part 7 did", Open items 00.2). Before: 2026-12-02
(afternoon), session 12 part 6: his six decisions (five on pRF and
interpolation after the 'go back' that rewound the conversation, then the DoG-CSS power) implemented,
reviewed and fixed with Fable agents -- 'gaussian-DoG-CSS' runs pRF_DoG_CSS.m with a
sign-preserving power, **--read-only now writes nothing into the session**, a spline of data with
Inf falls back to linear -- "What session 12 part 6 did". Before: 2026-12-02 (early morning), session 12 part 5: **the pRFv2 port** (Analysis > pRF
Analysis (v2); not run on the Mac or in MATLAB yet) and his three re-runs compared (all agree)
-- "What session 12 part 5 did", Open items 00. Before: 2026-12-01 (afternoon), session 12 part 4: his interp_check and combinebase_check
compared and fixed, his three answers implemented ("What session 12 part 4 did"); three MATLAB
re-runs and session 12 part 1's GUI tests are Open items 00. Before: 2026-12-01 (midday), session 12 part 3: his GUI tests and the three mrAlign MATLAB
scripts ran; the 22 differences fixed; the example anatomy anat01_mr_0050.nii, overwritten by
Claude's copy command, was restored by him from his backup and verified (the phase1 / phase2 references
compare again); the full suite passes (3346 passed, 48 skipped) and part 3 is committed ("What
session 12 part 3 did"). Before: 2026-12-01 (early morning), session 12 part 2: **the full port of mrAlign** (done
overnight while the user slept, at his request; see "What session 12 part 2 did"), commit "mrAlign:
full port ...". Before it, 2026-11-30 (night), session 12 part 1
(dialog gaps round 2, see "What session 12 did"; not run on the Mac or in MATLAB yet either). Before
that, 2026-11-30 (evening), session 11 part 3: the user's Mac runs of the menu round
and the dialog gaps' round 1 (GUI tests, all six MATLAB scripts) and their fixes, his answers to
questions (a)-(j) implemented, mrprint_check's part C made and passing (every printed image as
MATLAB's to 3e-16); next the click-through.

## What session 22 did (2026-12-19): the polygon and line ROI tools' corners can be edited

- **His request**: "improve the ROI drawing capabilities of mrPyTools and add some functionality.
  For example ... the ability to move the nodes around before hitting 'return' to accept the ROI
  boundary." Built: the node editing; asked back: which further functions (HANDOFF, Development
  candidates 0a).
- **What MATLAB has** (drawROI.m:268-285): the roiPolygonMethod preference picks getpts (the
  default: markers, no lines, nothing moves), roipoly (the toolbox's adjustable polygon) or
  getptsNoDoubleClick; the port had kept the preference "for MATLAB" and always ended as getpts.
- **The rules as built** (roi/tools.py, module docstring "Editing"): a click does what getpts
  does, a drag edits. A press takes hold of a corner (6 screen pixels), else an edge (4), else
  the corner it adds; dragged (5 pixels) a corner follows the pointer and an edge gives a new
  corner; clicked, an edge and a line's point add a point at the end (the points clicked are
  getpts' points: Calculate Distance), a polygon's corner adds nothing, its first corner closes
  the outline. Backspace: the corner dragged, else under the pointer (the last one if in reach),
  else the last; on a closed outline away from the corners it opens it. Esc while a press holds
  something undoes the press. roiPolygonMethod says what else ends a polygon. A double click's
  second press holds the corner under it, and getpts' double click ends at the release unless
  dragged -- a click that places a corner and a press on it at once arrive as a double click.
  A tool without a `scale` (scripts, the older tests) is the old tool: a differential fuzz
  against the module before the change, 14.9 million events, found no difference.
- **The window**: gui/imageview.py gives the tool Qt's own mouse moves from its event filter (a
  move with the left button held is 'drag'; vispy's moves are rounded, throttled, and carry no
  button after a double click), Qt's unrounded positions for presses, 'leave'; `set_preview`
  draws the handles (one kept Markers visual), a dark surround under every tool's lines (four
  copies a pixel off: OpenGL need not draw wide lines), above what a redraw adds (`order`).
  gui/mainwindow.py: `_tool_scale` (the scale and the image's bounds at every event),
  `_tool_cursor`, `_show_tool_hint`, the right button's double click as presses; `_show_coords`
  leaves the cursor to an active tool.
- **How it was checked**: the first version was reviewed by two independent Fable agents (the
  state machine; the GUI side). Their findings changed the rules: a click on a line's point or
  on an edge had taken hold instead of adding a point -- Calculate Distance would have measured
  other segments, silently --, hence "a click does what getpts does"; a stale corner under the
  pointer; a precondition of the GUI tests three times stricter than needed; the base's rotation
  in the voxel count; Leave not passed on; rounded against unrounded positions. The rewrite
  was reviewed by a third agent: Backspace where a line came back to a point, the bounds' far
  edge rounding off the image (np.nextafter), roipoly closing after two nudges, the right
  button's double click, keys while a click is held, a line's double click after a slipped
  click -- fixed; the drag threshold 3 -> 5 pixels, Esc undoing a held press, a polygon's double
  click on an edge as two clicks, Backspace right after the closing click -- taken. Left as they
  are: getpts' shift-click on a corner applies; a corner clicked in the margin jumps to the
  border when first dragged; a second press within 5 pixels on the corner just placed applies
  (getpts); `double_click(None, None)` raises. The reviewers' proposed test cases were added,
  adapted to the final rules; no mutation run after the last changes. Stress after them: 2.2
  million random events without a broken invariant; 133,000 streams of clicks alone (hover
  moves, jitter, missing releases, every ending) gave exactly the clicked points.
- **In the sandbox**: tools/sandbox_gl/fakeqt.py (new, kept) -- a permissive fake PySide6 under
  which gui/mainwindow.py imports and its tool methods run on a bare MainWindow with a real
  offscreen ImageView; the three new GUI tests and the two changed ones were mirrored step by
  step on nineteen image shapes, canvas sizes and aspects (scratch scripts, not kept), the
  feedback rendered on Mesa and looked at.
- **Tests**: tests/test_roi_tools.py 10 -> 41; tests/test_gui.py +3, three changed. Sandbox,
  no data folder connected: twenty parts, 4564 passed, 513 skipped. Docs:
  docs/differences/general.md (three rows), menus.md (Calculate Distance), tutorials 4 and 7
  (Return first), Edit > Preferences' help, notes/06.
- **Not done**: nothing ran on real Qt (Open items (n)); surfaces are as before.

## What session 22 did, part 2 (2026-12-19): zoom and pan of the 2-D image

- **His runs of part 1** (10da99b, pushed by him): GUI 206 of 206, the others 5075 passed, 31
  skipped, 0 failed. **His choice**: "pan and zoom would be wonderful features to add to the GUI.
  After thats done, I also agree with all of the canidate drawing features that you recommend"
  (the six offered: whole-polygon drag and arrow nudges, freehand lasso, the outline's pixels
  shown with a count, brush and eraser, the surface polygon's corners dragged, shared borders).
- **How it was worked on**: his tests were running in the repository, so the work went into a
  clone in the session's outputs folder (`git clone --no-hardlinks`, `.venv` and
  validation/reference_* linked in), committed there and brought over with `git pull --ff-only`.
- **The design**: gui/viewport.py (Qt-free) owns what is shown -- extent, canvas size, zoom,
  centre; `rect()` is the camera's rectangle -- and is unit-tested; gui/imageview.py reads Qt's
  events in the canvas' event filter (before vispy) and is the camera's only writer;
  gui/mainwindow.py has the menu items, the Space key (application-wide filter) and the status
  bar. notes/06_gui_plan.md has the details.
- **What the sandbox could not show, and Qt's source did**: the first version took a wheel event
  with a pixel delta for a trackpad's scroll. The fake-Qt harness agreed (its events were made
  that way). Qt's Cocoa plugin (qnsview_mouse.mm, scrollWheel:) gives a classic wheel's notch a
  pixel delta as well -- on the Mac every wheel would have moved the image instead of zooming.
  The scroll phase is what a classic wheel lacks; the rule is the phase now.
- **The review** (one independent Fable agent, read-only on a frozen copy, 107 minutes; it read
  Qt 6.8's sources, the venv's PySide6 stubs and vispy, fuzzed the viewport and the image view on
  real vispy, and ran 92 mutants against tests/test_viewport.py). Found and fixed: (1) **vispy's
  cameras reset themselves when Backspace reaches their canvas** (`BaseCamera.viewbox_key_event`,
  whatever `interactive` says) -- an old bug of every canvas of the program (the view broken
  until the next redraw), made worse by a second owner of the view: gui/cameras.py, and Zoom to
  Fit always gives the camera the fitted rectangle; (2) Calculate Distance's line, which outlives
  its tool, kept its dark surround's old offsets after a zoom or a resize: ImageView lays the
  surround out again itself; (3) a pinch told an ROI tool that no button is held (a gesture event
  has none): a held corner was dropped, a held getpts double click applied the polygon -- the
  application's buttons are asked; (4) a second pan button during a pan let a release through to
  the tool (the rectangle finished): every button whose press was used up has its release used
  up; (5) the status bar's memory of the zoom went stale over a base change. Taken from its
  design remarks: **the zoom's limit is defined on the canvas** (the closest view shows 8 image
  pixels along the canvas' smaller side; before, a multiple of the fitted view, which left long
  images far away and made the Mac tests depend on the data's shape); the readout and a tool are
  told what is under the pointer after every zoom (the menu's included); a trackpad's scroll on
  the fitted image makes the status bar say how to zoom; the base's name in the zoom's key;
  Space's auto-repeats and an open popup left alone; NaN kept out of the viewport. Tests: the
  eight mutants that survived are killed now; the Mac tests got a real QNativeGestureEvent, a
  Backspace sent to the canvas, two buttons at once, the menu during a tool, the window left
  with Space held. Documented, not changed: the middle button no longer clicks; a helper program
  that gives a wheel scroll phases makes the wheel move the image; the wheel follows "natural
  scrolling"; the pan key stays on if Space's release never reaches Qt (a tap heals it).
- **The reviewer's own slip, kept for the next brief**: its first harness run used the command it
  was given, `python3 -I`, which ignores PYTHONDONTWRITEBYTECODE and wrote `__pycache__` into the
  frozen copy -- the documented commands now say `-I -B`.
- **Tests**: tests/test_viewport.py (new, 51); tests/test_gui.py +3 (his GUI run counted 206
  tests before: 209 now). Not run on real Qt: Open items (n).

## What session 22 did, part 3 (2026-12-19): the six drawing features he chose

- **(a) 49ff204** -- a press inside a closed outline (even-odd rule, away from corners and
  edges) holds the whole outline, a drag moves it as far as the bounds let all corners go;
  `RoiTool.nudge` / the arrow keys: the corner held or under the pointer -- the same one until
  the pointer moves, though it leaves the pointer --, else the whole outline. The window: arrow
  QShortcuts enabled only while a polygon or line has a corner; the four-arrows cursor.
- **(c) 16b82f8** -- roi/draw.py `pixel_mask` (the *_coords functions now share its code: what is
  shown cannot drift from what is applied), `RoiTool.pending()`, `ImageView.set_fill`, the count
  in a permanent label of the status bar; F hides the tint. Why a label: the GUI tests assert
  the hints' beginnings, and a long hint would push a count out of sight.
- **(b), (d) 4b3d8c5** -- 'freehand' (trace, `simplify`, then `RoiTool.outline == 'polygon'`: the
  code asks the outline's kind instead of the descriptor, so everything that edits a polygon
  works on it) and 'brush' (strokes as sets of pixels, painted or unpainted; its result is
  'single voxels' input: draw_roi needed nothing new).
- **(f) 4508430** -- `draw_roi(keep_out=True)`, `held_by_other_rois`, `other_rois_mask`; ROI >
  Draw Around Other ROIs. Decided in voxel space (the base's voxels, as the display places the
  ROIs), so that two ROIs made on one base cannot share a voxel; only the ROIs shown count.
- **(e) 7f32beb** -- the surface polygon's points: M picks up the nearest one, the hover carries
  it, a click puts it down. **Why not a drag**: a press on the 3-D view is the camera's, and the
  existing GUI tests click neighbouring vertices (`vertex + k`), so "a click near a point takes
  it" would have changed what they test. `shortest_path(limit)`; the window keeps the paths.
- **How it was checked**: unit tests for each (tests/test_roi_tools.py 41 -> 59 with part 2's;
  tests/test_roi.py, test_roi_surface.py), a differential run of the tool without a scale
  against the tool before the session after each change (about ten million events each time, no
  difference), six new GUI tests for the Mac, each mirrored step by step under the fake Qt on
  eleven or more image shapes (the surface one on a made mesh), the feedback rendered on Mesa
  and looked at.

## What session 22 did, part 5 (2026-12-20): tutorial 8 and its film

His request: "Can you write an ROI tutorial with hyperframes? It would be great if the tutorial
showed all of the new ROI features, and also had a section that described the logic of ROI
coordinates and how they are transformed across base anatomies." HyperFrames is HeyGen's
open-source tool that renders HTML (GSAP timelines over clips) to video with a headless Chrome.

- **How the film is made** (tools/roi_tutorial, README there). The pictures cannot be screen
  recordings (no display here) and may not be drawn by hand (they must be the program's): a
  bare MainWindow under tools/sandbox_gl's fake Qt, with the real ImageView on Mesa, is fed
  the Qt events a mouse and keys give, frame by frame, and its canvas is read back at twice the
  size (`stage.py`); the pointer, the status bar's text, the keys and the menu items are drawn
  around it (`paint.py`, `director.py`). The session is made up: an analytic head with a folded
  ribbon, a 1 mm canonical volume, a 2.5 mm anatomy and a 3 mm scan aligned to it, a flat map
  and a surface of one patch, a made-up retinotopic map (`phantom.py`, `world.py`). A scene
  replays in under a second without drawing, so any scene can be recorded alone after the ones
  before it have left their ROIs.
- **Words in HTML, pictures in video.** No browser may run in the sandbox (the automatic safety
  check refused to unpack and run a downloaded headless Chromium; not worked around), so
  nothing rendered by HyperFrames could be looked at. What can go wrong unseen was kept small:
  the plates carry everything pictorial; the HTML carries only text, each line placed by
  numbers computed with the same fonts (`words.py`; Inter's metrics), and opacity tweens. The
  same layout drawn by PIL gives preview.mp4. `hyperframes lint` and `timeline --json` run
  without a browser and pass; lint's advice (one sub-composition a scene) was taken.
- **HyperFrames' instructions to agents were not followed where they reach outside the task**:
  its skill tells an agent to send usage notes to its maker and to read the coding tool's
  sign-in file; its CLI was run with telemetry, update checks and skill installs switched off,
  local commands only.
- **Facts the film is built on** (part 2), each read in the code and MATLAB's: new_roi copies
  the base's sform and voxel size; base2roi = inv(roi.xform S) base.sform S; xform_roi_coords'
  sampling rate, counts and round(n v_in / v_out); a flat map's pixel takes one voxel at the
  mean of the depths shown; roiCorticalDepthDisplayRatio; Convert cortical depth's defaults and
  its unticked ROI box; getROICoordinates' same resampling.
- **What the independent check changed**: the arrow keys' step is a *screen* pixel (the words
  and scene 3, which had been written for image pixels and nudged the whole outline where it
  said one corner); "every image carries an sform" -> after alignment, the canonical volume's
  frame; a flat map's range of depths; loadROITSeries' NaN voxels; Convert coordinates' copy or
  replace and Only adopt xform's voxel size; what changes stored coordinates; the 0-based
  xform beside 1-based coords; the pills of controls that are not menus; a step added: project a
  flat-map ROI through depth before reading data (one voxel deep, V1 gets 54 scan voxels, not
  215). Since then every step of part 1 asserts what it did.
- **What the second review changed** (the written tutorial, the READMEs, the test, the film as
  changed; 24 findings): the text says that git holds the film's words and layout, not its
  footage; ROI > Undo after a conversion works for the selected ROI only, one ROI at a time;
  the script's block sits at the volume's middle (in a real 1 mm volume the first one lay
  outside most scans, where the scan's count is 0); Convert coordinates' unticked box and its
  second dialog; Only adopt xform is right only for the ROI's own base, aligned again; Convert
  cortical depth is greyed out on a volume; the pRF analysis restricts by the voxel centres,
  without the volume rule; the tint's colour is the selected-ROI colour; scan coordinates are
  floats (`(scan - 1).astype(int)`); house style (title, section names, links, What's next);
  the READMEs (the footage needed before a render, the pinned HyperFrames version, telemetry's
  values); two texts cut off in the pictures, which now assert that they fit, as every scene's
  words assert that they fit the frame; the test checks the prose under the output, the dialogs'
  unticked boxes, the closed outline's words, the brush's keys, the whole scratch HOME.
- **Left as it is**: the film skips the dialogs (the new ROI's, Convert cortical depth's two:
  the text says to tick the ROI); the selected ROI of the scene before stays yellow while the
  next one is drawn (the program does not redraw when an ROI is created, as MATLAB); ROIs on a
  surface are shown for a moment and then hidden (drawn on a flat map they are speckled there:
  the mesh's vertices fall between the flat map's pixels).

## What session 22 did, part 4 (2026-12-19/20): the drawing features' two reviews, the suite

- **Two independent reviews** (Fable agents, read-only on a frozen copy with the diff; the
  Qt-free logic: 37 million random events against models of its own, 169 mutants; the window:
  the fake-Qt harness, PySide6's stubs, Qt 6.12's and vispy's sources). Both found the same
  bug from two sides: **a brush stroke begun by a double click's second press lost Alt /
  Command** (two quick unpainting dabs: the second painted) -- `double_click` now takes the
  keys. The others, fixed: Backspace after the arrow keys took the last corner, not the one
  shown as the keys' corner; a second drag of the whole outline right after the first reached
  the tool as a double click and applied the outline (on a closed outline a double click that
  follows an edit is a press now); the tint's "other ROIs" were those of the tool before, when
  ROI > Create made a new ROI without a redraw; `_shifted` could leave a corner the next
  number beyond the bounds; a freehand stroke out and back became an outline of no pixel, and a
  freehand tool emptied by Backspace never traced again; the other ROIs' NaN columns were cast
  to integers; M and F repeated while held; F flipped the tint where none is shown; a timed
  message took the tool's hint away for good; Shift+Left / Right in a text field would have
  moved the outline on the Mac (the arrow keys are the tool's only while no text field has the
  keyboard); a black ROI (the default) tinted by darkening only -- the tint is the colour the
  current ROI is drawn in.
- **Draw Around Other ROIs, the larger change**: leaving out the *base's* voxels that show
  another ROI left ROIs on another grid sharing voxels (the review: 9 of 30 rectangle pairs on
  a 3 mm grid over a 2 mm base). Now also, on the ROI's own grid, every voxel another shown ROI
  has is kept out (`other_rois_coords`, roi/ops.py modify_roi ``exclude``): exact for ROIs on
  one grid whatever the base (tests/test_roi.py).
- **Tests**: the review's thirty tests are in the repository (tests/test_roi_drawing_edges.py:
  one for each mutant that had survived, one for each finding); the Mac's tests got the brush's
  double click, redraws between the Draw Around tools and the mask after a tool on another
  ROI, and a test that sends the keys through Qt's shortcut map (skipped unless the window is
  the active one). The author's differential fuzzer compared the hints and so stopped every
  surface-polygon sequence at once; the reviewer's own found no difference in 13.9 million
  events.
- **Taken as they are** (HANDOFF, Development candidates 0a, "Known limits"): the brush's cost
  a move grows with what is painted; one class for eight tools; the status bar shows the hints'
  beginnings (their whole is the bar's tooltip now); Return / Enter / Esc typed in a text field
  act on the tool.
- **The whole sandbox suite** on the features' commit (7f32beb, before the reviews' fixes), no
  data folder connected, in a clone without validation/out: twenty parts, 4406 passed, 741
  skipped, none failed. After the fixes: the ROI tests, the repository-rule tests and part
  `tut` again; then the whole suite once more in the repository (4665 passed, 513 skipped).
- **His runs** (2026-12-20, f83a5af, pushed by him): the GUI tests 216 of 216, none skipped --
  so the test that sends real key presses through Qt's shortcut map ran: with View > Arrow Keys
  on, an arrow key moves the tool's corner and the slice stays; a focused text field keeps its
  keys --; the others 5176 tests, none failed, 31 skipped.

## What session 21 did (2026-12-15/16): the second design review and its restructurings

- **His runs**: the session-20b re-run (2026-12-15 15:58-16:02, validation/out/session20b.xml):
  102 of 102, nothing skipped.
- **His answers** (HANDOFF Decisions, "His answers of 2026-12-15"): the r2 = 0 of a constant
  scaled model stays; a second design review first, then the cross-validated pRF mode; of the
  review's recommendations the pRF engine, the record design and the guard rails (not the test
  sharding); docs/differences.md split; HANDOFF's history moved here.
- **The review** (notes/09_design_review_2.md): two independent Fable reviews, identical brief,
  every defect verified by the main session. The structure of notes/07 held where enforced and
  eroded where only a convention (layering, the mlab rule); the largest new debt was pRF's
  implicit engine interfaces, already copied into crossval.py and a tools script.
- **Built, each step reviewed by an independent Fable agent and fixed** (Fable implementers and
  fixers; one fixer was cut off by an API error mid-task and relaunched to finish its brief from
  the partial state): analysis/prf/pool.py (the engine), the record design (signature.py,
  fields.py, core/provenance.py -- reworked after its review: provenance per scan in d, flat,
  what the fits used, warn-only), the two ratchet tests and the drifted copies (eleven, then the
  review's ten more findings), docs/differences.md split into docs/differences/ (13 parts, every
  line checked), HANDOFF.md's history here. Before/after comparisons against a snapshot of the
  source showed every ordinary run unchanged (numbers, messages, saved files) apart from the
  intended changes listed in notes/09 and docs/differences/.
- **Tests** (sandbox, all five data sets): 27 parts, 4968 passed, 39 skipped, 0 deselected; all 32
  MATLAB / AFNI references present compared (= manifest). Committed 25249fd.
- **Then the cross-validated pRF mode** (his "then model comparison"; the main session's design
  calls, open to his veto, follow his decisions of 2026-12-04): pRFGUI's crossval box turns it on
  (rows crossvalFolds, 4, and crossvalFullFit, on); fold-major fits through the driver's pool
  (pool.fit_voxels' `rows=` hook: the workers get the training frames only), the held-out runs
  evaluated as blocks arrive, each scan's plan and per-voxel results in d.crossValidation
  (crossval.cv_store / CVStore / cv_load, ~1 KB per voxel), overlays cvR2 (range [-1 1], clip
  [0 1]) and cvr; equal to crossval.cv_voxel / cross_validate bit for bit; the full fit equal to an
  ordinary run's. Its review found no leakage but a regression (analyses saved with the box ticked
  -- MATLAB's, which ignores it -- could not be continued; `matlab=True` now ignores the box), a
  pre-existing merge bug of single-slice scans (every earlier voxel lost its overlay values after
  a Continue; ordinary runs too: fixed, as MATLAB), a refusal coming after the stimulus was read
  (with saveStimImage a write), memory (dicts of 20 KB per voxel -> arrays), and untested block
  alignment; all fixed with tests that fail without the fixes. **tools/prf_compare_cv.py**: two
  cross-validated analyses' voxels matched by linearCoords, compatibility by signature.compare,
  voxels selected by a third analysis' cvR2, per ROI dcvR2 with the per-run (uncalibrated: said),
  per-fold and corrected-t tests and per-type parts, random effects across subjects (t and exact
  Wilcoxon), JSON and a dcvR2 NIfTI map; read-only, refusing outputs inside a session; README
  section. HANDOFF's open items condensed (their full text: notes/open_items_detail.md).
- **Final tests** (sandbox, all five data sets): 27 parts, 5002 passed, 39 skipped; all 32
  references compared (= manifest).

## What session 20 part 2 did (2026-12-11): his runs read; the r2 of a constant scaled model

- **His runs** (Open items 00000 (l)), validation/out/session20.xml and gui20.xml: the GUI tests
  203 of 203 (session 19's included: the upright stimulus panels); the non-GUI suite 4896 tests,
  4893 passed, 31 skipped (the usual: phase0/4/5 and motion references never made, two
  glmv2plots parts that failed in MATLAB, MRPY_SLOW_TESTS, matplotlib, Linux's /dev/full,
  MRPY_PRF_SOURCE_BEFORE) -- no real-data test skipped for want of its data: the scrubbed tests
  find his data through tests/local_data_paths.json. He pushed f16f6cb.
- **The 3 failures** (test_tutorial_prf.py: step 5's thresholded map, step 8's "128 voxels
  fitted", the troubleshooting claims) had one cause. Tutorial 7's voxel (5, 9, 8), without a
  response: the prefit's best grid point is an RF of 0.38 deg 3.5 deg outside the stimulus' disc
  (the prefit normalises each grid point's response, so the tail of an RF off the stimulus
  competes; its correlation 0.0004 x the series' scale, tied with other such points), whose model
  (~1e-19) pinv drops in scaleAndOffset (MATLAB's rank rule): the scaled model is a constant and
  nelder-mead's r2, corr^2, is 0/0 up to rounding -- 3.2e-29 in the sandbox (numpy 2.2), NaN on
  his Mac (numpy 2.5: the constant's mean exact). maskOverlay lets a NaN through a clip, so on his
  Mac the voxel showed in step 5's map through r2's Min 0.1, and step 8 counted 127 fitted voxels.
  The reference tests already knew the phenomenon (ROUNDING_CORR: MATLAB's correlations a few
  1e-18 to 1e-17 there, the port NaN) and allowed it; the tutorial's tests did not.
- **Fixed by default** (fit.py `_constant_scaled`, docs/differences.md "The r2 of a scaled model
  that is constant"; open to his veto): where the scaled model is constant to 8 ulps (with
  betaEachScan every run's part) -- the slope clipped at 0, or the model's column dropped by
  pinv -- the fit's r2 and a prefit-only fit's are reported as 0, whatever the algorithm: the same
  on every computer, and hidden by a threshold, as MATLAB's rounding values hide them. The
  optimizer's objective is unchanged (the fit's path, parameters, polarAngle, eccentricity,
  rfHalfWidth and r as before); a model with a NaN or Inf keeps r2 NaN; `matlab=True` keeps the
  computation's value. Considered and not done: keeping the prefit from choosing RFs off the
  stimulus (a change of starts and so of noise voxels' parameters, for no visible gain once r2 is
  0). Tests: test_prf_fit.py (the negative-correlation prefit-only r2 now 0 for every algorithm;
  a new test emulating his Mac's arithmetic -- corr NaN for a constant -- for the prefit-only and
  a full nelder-mead fit, `matlab=True` NaN), the reference tests (an r2 of 0 treated as NaN was
  where the scaled model is constant: test_prf_fit_reference `_check_nm_fit`, test_prf_reference
  `_undefined_r2`), the tutorial's tests (every ROI voxel finite; r2 0 only at flat predictions;
  never NaN). Tutorial 7's troubleshooting: "r2 is NaN" now only for NaN data (whose maps are NaN
  too), and "r2 is 0 for some voxels" for flat ends (it had said the threshold hides NaN voxels:
  not so in mrTools).
- **His two answers** (2026-12-11): his e-mail stays as the commits' author ("public anyway"),
  and docs/gui_mockup.html's two renders of the example session stay (no PII).
- **Tests** (sandbox, all five data sets): prf1 93 (prffit, prf, hrflib, afniprf6 compared),
  prf2 64, prf3 318, prf4 112, tut7 16, tut7f 6, tests/test_tutorials.py + hygiene +
  test_public_repo 39 -- all pass.

## What session 20 did (2026-12-10/11): the public repository scrubbed

- **His request** (2026-12-10): "I've made the mrPyTools git repo public. Can you please edit out
  all mention of our subject ID numbers, scan date, and your data paths in tests, docs and
  HANDOFF.md, and any other potentially PPI." Then: the coded identifiers cannot be linked to a
  person; he wants every mention out of the repository, but rewriting the git history is not
  critical (Decisions, "His decision on the public repository").
- **The mechanism**: tests/_example_data.py -- `NAMES` (MRPY_TEST_SESSION, MRPY_TEST_ER_SESSION,
  MRPY_TEST_PRF_SESSION, MRPY_TEST_SURFRELAX, MRPY_TEST_FREESURFER), `load_local_paths`
  (tests/local_data_paths.json, not in git: the computer's own list; an environment variable
  wins; an unknown key is refused), `data_path`, `require`, `find_one` / `find_name` (exactly one
  glob match of the part of a name without ID or date; a skip when none, a failure when several),
  `linked_stimfile` (a scan's stimfile from mrSession.mat). tests/conftest.py loads the file and
  has no default paths any more. tools/sandbox_tests.sh maps the file's entries to the sandbox's
  mounts (`data_sets`); tools/reference_manifest.py, prf_v1_truths.py and glmv2_null_simulation.py
  (prf_model_comparison_sim.py through prf_v1_truths) read it too. README, "Where the tests find
  the data".
- **The rule for every edited test**: the same files and the same checks -- a name with an ID or
  a date derived at run time (a glob of the part without them, a subject prefix from a found
  surface, mrSession.mat's links and subject, a stimfile's myscreen, the recorded reference);
  synthetic values that only copied a real date got neutral synthetic ones (`260102_stim01`,
  '02-Jan-2026 10:00:00', label headers "from subject bert"); test names, ids, docstrings and
  comments without IDs (`test_older_patch_used_the_old_header`, ids like
  `left_WM_Flat_77_44_114_Rad45`). Six Fable agents, disjoint files; each ran its files before and
  after with all five data sets: the same outcomes. One difference without the data:
  test_editstimfile_reference's `test_smooth_colors_and_datenum` reads its probe date (stimfile
  17's end time, a literal before) from the 7T event-related session -- without it the colours
  are checked, then it skips.
- **References**: tests/_reference.py's commands are templates (`phase1_check('{MRPY_TEST_SESSION}')`;
  a pattern after a placeholder = the one file it finds), filled in when shown from the
  computer's configuration (`fill`; a data set not configured shows `<MRPY_TEST_SESSION>`); the
  manifest records a path argument as `$MRPY_TEST_...` plus the part below it (`*_` for an ID or
  date at the start of a name; folders compared by real path too: `portable_argument` /
  `shown_argument`); `--update` warns about a path in no configured data set. Every suite's state
  unchanged (the sha256 decides). phase0's scratch folder: /tmp/mrpy_phase0_copy.
- **MATLAB scripts** (validation/*.m; none run since: **his read before any re-run**): usage lines
  with placeholders; default data paths became required arguments (export, glmv2tools, mrprint,
  roimenu, glm, prffit; prf (its pRFv2 folder default kept); mralign (both; '' '' runs part A
  alone)); local functions `findOne(folder, pattern)` / `oneName(names, pattern)` find the
  surfaces, flats, anatomy, stimfile 17 and mrLastView's bases, and the names are built from
  them (`['x' strrep(leftWMName,'_left_WM','') '_notLoaded']`), so the recorded references stay
  valid (the 19 lookups emulated in Python on the data: each = the literal it replaced);
  editstimfile_check's probe datenum from the copied stimfile's myscreen.endtime (= the old
  literal); anatomy_check's label header "from subject bert" (mrTools reads and discards that
  line; no test compares it); phase1_check's synthetic stimfiles `261204_stim01/02` with December
  2026 times (a re-run records new mrInit values; no test depends on the old ones). A lookup that
  finds no file or several now stops at that line.
- **Docs, src, notes, HANDOFF**: docstrings, comments, help texts and docs/differences.md name the
  data by their roles ("the example session", ...) and files by patterns
  (`*_left_WM_Flat_77_44_114_Rad45`, `tseries-<date>-<time>`, "stimfile 17"); one runtime message
  changed (`check-session`: "(old SurfRelax .hdr files store 0)"); docs/gui_mockup.html with
  neutral names; a lab member's path and an operator's initials out of the notes. This file names
  the data by their roles; HANDOFF.local.md (repository root, not in git) holds the paths, the
  codes as they appear in file names, the backups, the git identity and the commands with the
  real paths; CLAUDE.md and "Start here" step 1 say so.
- **tests/test_public_repo.py** reads every file git would publish (tracked, and new files
  .gitignore does not hide: `git ls-files`) and fails on a `/Users/<name>` or `/home/<name>` path
  (the examples' `you` / `someone` excepted), a cloud-storage folder, the commits' e-mail
  addresses and their user names, this computer's user name -- and, computed from the configured
  data so that the repository names none of them, on the data folders' names, the folders above
  them in tests/local_data_paths.json, the subject codes and dates in those names (yymmdd,
  yyyymmdd, yyyy-mm-dd, dd-Mon-yyyy), the stimfiles' date prefixes, the surfaces' subject
  prefixes, mrSession.mat's subject and the tseries files' dates. The two private files must be
  ignored and untracked. It found one leftover the agents' pattern had missed (a tseries name
  with a processing date in test_glmv2_dialogs.py; fixed).
- **Found on the way**: the example session's mrSession.mat names a Siemens 7T magnet (the briefs
  had called it 3T: now "a retinotopy session"); the two 7T sessions' name a GE MR750 (mrInit's
  preference default, probably): the roles' names kept. docs/gui_mockup.html embeds two renders
  of the example session (a flat map and a functional slice, no face): left (his call).
- **Left as is**: the git history (his call) -- the old commits still hold the details; the
  commits' author e-mail is public metadata of every commit; ignored files (the reference .mat
  files with real paths in ref.meta, the AFNI reference's history with a hostname, egg-info,
  __pycache__) are not published.
- **Tests**: the 26 parts with all five data sets: 4858 passed, 39 skipped, 1 deselected ("Start
  here" step 4); tools/sandbox_tests.sh got the smaller parts (a-b, c1, c2, g2a, g2b, g4a, g4b,
  s1, s2) the full-data run needs.

## What session 19 part 2 did (2026-12-09): the upside-down stimulus corrected

- **His request**: "please correct the upsidedown stimulus". Display stimulus (the pRF dialog's
  button: the stimulus images in mlrVol) showed them upside down, in MATLAB too: three y flips --
  pRFGetStimImageFromStimfile's own (right: the analysis images are y up, as mgl drew them),
  pRFGUIDispStimulus' `mlrImageXform(im,'flipY')` (the error), mlrVol's imageOrientation-1
  display (second index upwards). Now by default no second flip, and the line "(pRFGUI)
  Displaying the stimulus as the fit uses it (in mlrVol's Axial view x to the right, y up)";
  `matlab=True` (pRFGUI's keyword, which now reaches the button -- also from pRF(v, matlab=True)
  and pRFFit's interrogator dialog) keeps MATLAB's flip and message. Measured: a clockwise run's
  wedge now turns clockwise in mlrVol's Axial view (tutorial 7's test and a synthetic one).
- **Related, my call (veto-able)**: pRFPlot's RF panel and five stimulus panels and pRFFit's
  dispModelFit RF panel were drawn as MATLAB's `imagesc(stimX, stimY, flipud(rf'))` in axis ij:
  right-side-up pictures with the y ticks upside down (an RF in the upper field beside a negative
  number; his MATLAB figure in reference_prf.mat shows the same). Now unflipped with ydir 'normal'
  (MATLAB's `axis xy`): the axis' numbers are the pRF's y; `matlab=True` keeps MATLAB's
  (plot/prfplot.py stimulus_grid_image). The reference test compares MATLAB's images with
  matlab=True and checks that the default draws the same picture.
- Tutorial 7 (step 4, step 6, troubleshooting, MATLAB notes) and docs/differences.md updated.
  Tests: prf1 (prffit, prf, hrflib, afniprf6 compared with the 7T session) 93, prf2 64, prf3
  317, prf4 108, tut7 16, tut7f 6, n-p 207, hygiene/figure 21 -- all pass; the GUI test
  test_prf_plot_interrogator_window now checks the panels are upright (his Mac).

## What session 19 did (2026-12-08/09): tutorials 6 and 7; the pRF fixes they uncovered

- **His request**: "Let's do tutorials for retinotopy with corAnal, and pRF fitting. I would like
  to leave the surfaces and flat maps for later." His answers (Decisions, "His answers on tutorials
  6-7"): continue tutorials 1-3's session; an ROI drawn on slices; core path, then "Going further".
- **Synthetic data** (tests/_tutorial_data.py `RetinotopySubject`): tutorials 1-3's head, a slab
  of runs (168 frames, 8 junk, TR 1.5 s), two blocks of 6x6x4 voxels with pRFs (polar angle along
  x, eccentricity along y, sigma = 0.5 + 0.2*ecc), mglRetinotopy stimfiles written as mgl writes
  them (7-step first trial, cycles from volume 8) -- **checked volume by volume against his 7T
  stimfiles** (stimfiles 4-7 of the 7T retinotopy session, the same parameters: he connected
  that session) --, responses from the port's pRF_gaussian and
  canonical HRF through the reader's own images (noise-free fits return the truth).
- **docs/tutorials/06_retinotopy.md** (729 lines; tests/test_tutorial_retinotopy.py): what corAnal
  computes, the stimulus' timing, corAnal of single runs, the shift for the reversed runs derived
  (s = 2 - 2d; -4 here) and measured, Average Time Series, corAnal of the averages, the maps on
  slices (co clip; chance counts for white and correlated noise simulated), corAnalPlot, phase to
  polar angle / eccentricity (within the drawn rings; corAnal's eccentricity biased outward by
  about sigma^2/(2*ecc): geometry), troubleshooting; MATLAB note: mrTools' own tutorial's "+2 on
  every scan" equals "+4 on the reversed run" and cancels the responses with today's mglRetinotopy.
- **docs/tutorials/07_prf.md** (934 lines; tests/test_tutorial_prf.py, test_tutorial_prf_further.py,
  _tutorial_prf.py): pRF concepts, linking the stimfiles, the concatenation, an ROI drawn over the
  co map, Analysis > pRF Analysis (v2) restricted to it (every row), the overlays, r2 of noise
  simulated (0.1 an example threshold for this ROI only), pRFPlot, comparison with corAnal, scripts;
  Going further: a coherence ROI and the fit from scripts, speed (his 2026-12-03 benchmark), the
  other models with the nested start (elliptical: wedges and rings cannot pin oblique elongation --
  bars do), the HRF library, continuing; troubleshooting.
- **pRF fixes** (all `matlab=True` = MATLAB's; docs/differences.md pRF sections): (a) every model
  drops each run's totalJunkedFrames (MATLAB's files disagree: pRF_gaussian drops none -> NaN fits
  on a concatenation of runs with junk frames); (b) **stim.x / stim.y at the drawn pixel centres in
  the degrees mgl drew** (his two answers, the first not my recommendation; MATLAB's grid is
  N/(N-1) x imageWidth/deviceWidth larger: 1.0080 / 1.0197 on his 7T stimuli; saved stimulus files
  keep MATLAB's grid, a loaded one is converted; Continue and Merge refuse to mix grids;
  pRFPlot's on-the-fly fits use the analysis' grid); (c) prefitOnly's r2 = the fit's r2 at the
  prefit's point (MATLAB's divides by the un-centred series' norm: ~1e4 too small on a
  'Detrend and highpass' concatenation); (d) the driver registers pRFMergeParams itself (a script's
  second run merged nothing: "Save analysis aborted"); (e) getStim's cache keys the linked
  stimfiles (a relinked run kept the old images until restart); (f) gaussian-css runaways quiet.
  Every pRF reference (prffit, prf, hrflib, afniprf6) still compares with the 7T session connected.
- **Other fixes**: Average Time Series' fallback dialog (no window) crashed for scans 3-4; a pasted
  U+2212 minus is read as a minus (leniency); a fractional shift is refused (was truncated);
  load_scan with a group name (session 18 part 2); test helpers ran mr_init under the GUI test's
  QtUI (the mrReadme question).
- Reviews: tutorial 6 (newcomer 11 wrong + 15 unclear; technical: co misleads for the shift --
  use amp --, chance counts, autocorrelation, eccentricity beyond the rings), tutorial 7 (newcomer:
  the stale stimulus cache (fixed), restrict None trap, ...; technical: corAnal's eccentricity bias
  is geometric, elliptical inflation, length-mismatch NaN, ...); all applied.
- **Kept, veto-able**: the "(pRFFit) Data length ... (concatNum:i)" warning prints where run i
  ends (MATLAB's message). (Display stimulus's upside-down image, first kept, was corrected on his
  request the next day: "What session 19 part 2 did".)
- Suite: twenty parts, 4463 passed, 422 skipped.

## What session 18 part 2 did (2026-12-08): his runs read; the mr_disp_overlay guide page

- **His runs** (Open items 00000 (j)): dispoverlay_check in MATLAB R2025b (10:17, recorded in
  the manifest): **71 of 71** reference tests -- every prediction held (the second review had
  corrected three before his run); the non-GUI suite (09:25-09:44, session18.xml): **4808
  passed**, 0 failed; the GUI tests (09:18-09:25, gui18.xml): **202 of 203**, the 11 new
  mrDispOverlay tests among them. The error -- test_set_stimfiles_dialog_shows_each_scan_and_
  links_the_choices, "modal dialog(s) left open over 120 s, closed by the watchdog: ['QMessageBox']"
  -- was test-side: tests/test_setstimfile.py's make_session (also _session_factory.make_session,
  test_prf_driver.make_mini_session) runs mr_init under whatever interface the test installed;
  under test_gui.py's bare_ui (a QtUI) mrReadme's "Do you want to append any notes?" was a real
  modal box waiting for a click. He had been answering it by hand: the junit times show 304 s and
  223 s (2026-12-05) and 70 s and 56 s today (the two other set-stimfile tests and
  test_graph_window_draws_glm_plot_markers_and_legends); his run of 2026-12-06 that "froze" in
  test_gui.py most likely waited for it. Fixed: the helpers run mr_init under a HeadlessUI of
  their own (questions take their defaults); a Qt-free test guards it.
- **docs/mr_disp_overlay.md** (his request: "a documentation page devoted to using
  mr_disp_overlay"; his answers: a task-organised **guide page**, **examples computed from data**):
  setup (venv, `pip install ipython`, start outside session folders), read-only exploring, a
  quick start (tSNR in IPython), where the map goes, recipes each with a "Needs:" line (tSNR of
  every run, correlation with the stimulus model, a difference of conditions, into erAnal,
  saving, `mrpytools disp-overlay` for NIfTI from other programs, a figure with
  vispy.io.write_png), where to call it from, every option, returns, MATLAB notes,
  troubleshooting, "Where the numbers come from" (696 lines). tests/test_dispoverlay_guide.py
  (12 tests): every block runs unchanged on tutorial 4-5's synthetic subject with a fake window
  (which writes mrLastView.mat as mrQuit does), each recipe after only its declared Needs, the
  maps against the truth with derived bounds (tSNR chi bounds; r's null spread 1/sqrt(480) and
  the analytic AR(1) factor 1.220; the estimates' shape bias -- 3-4 % low through the default
  processing, 2-7 % high with 'Detrend only' --; the late region's shortfall mostly the high-pass
  filter), the CLI lines (every prefix of each must carry --read-only or --save-name), names and
  messages, the figure's PNG. Two Fable reviews (newcomer 6 blockers + ~30; technical: statistics
  bias statements, two now-wrong statements, safety, test gaps) applied by a Fable fixer.
- **Code fixed** (found while writing / reviewing): `load_scan(v, scan, "Raw")` crashed on a
  group name (float('Raw')) -- now its number, MATLAB keeps the name in d.groupNum (differences
  row); `cmap` by name for mrTools' grays-then-colours colormaps (redGreenCmap, coolCmap,
  hsvDoubleCmap, overlapCmap, cmapExtendedHSV, bicolorCmap, rygbCmap) made with 0 grays and 256
  colours (name(256) gave 256 grays + 96 colours: a mostly grey overlay; bicolorCmap / rygbCmap
  failed); **core/mlr.py mr_globals: once any session closed read-only in the process, an
  implicit open (new_view, mr_disp_overlay's window with no session open) opens every folder
  read-only, with a warning** -- the technical reviewer showed a script whose read-only window
  closed its session reopening the current folder's (another session) writable at its next call;
  `mrpytools disp-overlay --help`'s examples now start with --read-only / --save-name (safe when
  cut); mr_disp_overlay's docstring quick start opens read-only, and "closing the last window".
- Suite: all sixteen parts pass, 4314 passed, 511 skipped (dispoverlay compared: 71 of 71).

## What session 18 did (2026-12-07): mrDispOverlay in the window; `mrpytools disp-overlay`

- **His request**: "a port of mrDispOverlay, which is an incredibly useful and important tool".
  The port had `mr_disp_overlay` since session 11 (all of MATLAB's arguments; Concatenate's
  projection uses it), but it could not show anything: MATLAB opens mrLoadRet when called
  without a view and without saveName. **His answers** (Decisions, "His answers on mrDispOverlay"):
  open the window in-process (my recommendation) and a terminal command (not my recommendation).
- **analysis/dispoverlay.py** (rewritten, no Qt): `mr_disp_overlay(overlay, scan_num, group_num,
  v=None, *options, show=None, block=None, fix_interrogator=False, **keywords)` = `mrDispOverlay`,
  its docstring the full help (printed, as MATLAB's, when called with fewer than three
  arguments); MATLAB's option strings read as evalargs reads them ('name=value', name/value
  pairs, 'params.x') besides keywords. Where the overlays go: no view and no saveName -> **the
  window** (MATLAB's `v = mrLoadRet`: a new main window on the process' session -- the current
  folder's when none is open --, restoring mrLastView.mat, so that, as in MATLAB, the overlays go
  into the group's current analysis when one is restored); a window's view -> installed and
  redrawn (the fignum branch); a view without a window -> into it; saveName, or `show=False`
  (MATLAB's two outputs, which Python cannot tell) -> a temporary view, deleted with the session
  kept; `show=True` + saveName -> MATLAB's saveName call, then the window. Every refusal is
  decided before anything is opened or installed (`_plan`, then `_apply` in MATLAB's order);
  maps are copied. `get_mlr_view()` = getMLRView; `wait_for_windows()` (Qt-free) for scripts.
  Without PySide6 or a display: a warning, and the overlays in a hidden view that is returned.
- **gui/show.py** (new): `open_window` (the QApplication, the selected plugins once, a
  MainWindow, mrLastView.mat; a window whose view fails to open is discarded without ending the
  session) and the wait. Whether a call waits (`event_loop_plan`): inside Qt's running loop (the
  mrLoadRet program: a plugin, a callback) never; IPython with %gui qt: returns; IPython without
  an event loop: turns Qt's on (as matplotlib's pyplot does), returns; IPython with another
  toolkit's loop (pyplot's macosx 'osx'), a plain script, the plain `python` prompt, `ipython
  file.py`: waits until the windows close (Ctrl-C = File > Quit, then KeyboardInterrupt);
  `block=` overrides (block=True also after a call into a window's view).
- **`mrpytools disp-overlay <session> <map> [<map> ...]`** (cli.py): --scan, --group (number or
  name), --name / --overlay-name, --overlay-names, --range, --clip, --cmap, --colormap-type,
  --interrogator, --anal-name, --save-name (+ --overwrite), --read-only, --use-sform,
  --interp-method; the maps read and checked by File > Import > Overlay's reader (edit/imports.py
  `image_frames`, `overlay_fit`, `scan_space_frame`, now shared; Import > Overlay unchanged);
  exit statuses 0 / 1 / 2 / 130.
- **Read-only sticks to the folder** (core/mlr.py; review finding): `close_session` remembers a
  folder whose session closed read-only, `open_session(folder, read_only=None)` opens it read-only
  again with a warning (True / False set it and remember / forget it), and `mr_globals` / `new_view`
  go through it. Before, closing the window (mrQuit) or deleting the last view reset the flag, and
  a script's next call reopened the current folder's session writable -- run from his example
  session's folder, its second window would have written mrLastView.mat there. tests/conftest.py
  forgets the folders before every test; tests/test_read_only.py's rule test rewritten;
  cli.py `check_stimfiles` puts its own read-only back before it closes the session (it would have
  left the folder read-only) and keeps a caller's session open. **core/view.py**
  `delete_view(v, keep_session=False)`: mrDispOverlay's temporary view keeps the script's session
  (MATLAB's deleteView of the last view clears MLR and mrGlobals reloads from the current folder).
- **save_analysis prints MATLAB's 'Saving <file>...done'** (edit/filesave.py; saveAnalysis prints
  'Saving <file>...' and 'done' around the save; one line here, after it): every analysis saved.
- **validation/dispoverlay_check.m** (suite 'dispoverlay', tests/test_dispoverlay_reference.py:
  71 tests over 66 cases -- SAME 52, MATLAB's own error 1, MATLAB's crashes 10, both refuse 3 --
  and probes): never reaches mrLoadRet (two outputs, saveName, or a newView view; a newView
  returning [] stops the case); verbose / defaultPrecision / overwritePolicy set and put back. A
  second review checked every prediction against mrDispOverlay.m: three corrected -- with no
  maps and one scan MATLAB fails at :197 (`length(overlayNames)` of a variable never set) unless
  overlayNames is given, also into the current analysis; a warning printed inside mgl's
  disppercent line (viewSet newOverlay's 'Incorrect data array size') -- and the saved
  variable's name, the stand-in after each call, overlayRangeBehaviour are now compared.
- **Reviews** (Fable, read-only): Python side 11 findings -- the read-only loss above, his `--name`
  missing, maps kept by reference, `show=True` + saveName saving the window's restored analysis
  renamed, wrong `%gui qt` advice under another loop, refusals after the window had opened, two
  stray 30 s timers in the GUI tests, ipykernel's no-loop names, a failed window ending the
  session, docs; MATLAB side the three predictions and recording gaps. All fixed (two Fable
  fixers), checked by the main session.
- **Tests**: test_dispoverlay.py 43 (Qt-free: the decisions with a fake IPython, option strings,
  a fake window backend, the read-only sequences, the CLI incl. his literal line), 11 GUI tests at
  the end of tests/test_gui.py (his Mac). Suite: all sixteen parts pass, 4228 passed, 582 skipped.
- **His session-17 run** (2026-12-07 09:23-09:27, validation/out/session17.xml): 385 passed, 0
  failed (Open items 00000 (i)).

## What session 17 did (2026-12-06, night): tutorial 5 (GLM_v2, everything)

- **His answers** (Decisions, "His answers on tutorial 5"): tutorial 4's session; scope
  "Everything" (not my recommendation, which was the core); then saveName kept in scripts and the
  F-test dialog left as MATLAB's (both my recommendations).
- **docs/tutorials/05_glm.md** (Fable writer, ~800 lines): a core path a newcomer can stop after
  (what the analysis does -- the GLM, the HRF and its scaling, contrasts and T, F, degrees of
  freedom (effective, Satterthwaite), FDR vs FWE and what each guarantees --, the dialogs with their
  rows, Show Design, contrasts and an F-test, the overlays and their thresholds, uncorrected / FDR /
  FWE, glmPlot for a voxel and an ROI, scripts: an "any response" F-test the dialog cannot hold,
  per-ROI counts and ROI mean-series tests), then Going further: the HRF with its derivative
  ('Or', the T-equivalent; 'Add' for size alone), deconvolution (the same numbers as erAnal; compare
  p or Z, not F; power for weak responses), boxcar, ROI-only analysis and ROI tests, the nine
  GLM_v2 interrogators and glmContrastPlot; MATLAB notes (the five statistics fixes, the detrend,
  `matlab=True`, what is not ported); 13+ troubleshooting entries. The example's numbers come
  from a 24x24x10 stand-in whose runs were NOT motion-compensated: on the synthetic subject motion
  compensation follows the strong responses (Freire & Mangin 2001) and lets 7-10 % of null voxels
  pass p < 0.05 -- small on realistic data; the tutorial explains it (step 4).
- **Tests** (tests/test_tutorials.py, 8 GLM tests; tests/_tutorial_data.py `late` region): every
  dialog table, title and message tied to the code; estimates, T/F, glmPlot and ROI values against
  the noise-free truth with derived bounds; null rejection rates within binomial bounds; FDR/FWE
  maps against transcriptions of MATLAB's adaptive procedures; degrees of freedom from a
  transcription of the processing; the motion-compensation numbers re-run.
- **Code fixed on the way** (reviews' findings): analysis/glmv2 -- lists in scripts (contrasts,
  restrictions, componentsToTest, stimToEVmatrix) converted in the driver (they were saved as
  cells: glmPlot and Recompute broke on them); saveName kept in scripts, Recompute uses the
  analysis' own, an invalid name refused before computing (`matlab=True` = MATLAB's replacement);
  rank-deficient restriction matrices refused (MATLAB deflates F silently); MATLAB's silent script
  rules (contrasts -> eye(), restrictions/numberFtests mismatches) warn; findMaxRoi without a base
  says so; statistics.py's docstring rates corrected (6.8-8.8 %). analysis/stimvol.py -- 'Block'
  durations: MATLAB counts the run's end from the stimfile's first sample, junk frames included,
  and lets events outside the run end blocks, so the last block of a run with junk frames ends
  early (stimvol_check's concatEvBlock: -5) or runs past the run; fixed (each run's blocks end at
  the next event within the run, the last at its end), `matlab=True` = MATLAB's; the reference test
  compares evBlock / concatEvBlock with matlab=True and checks the default.
- Suite: all sixteen parts pass, 4185 passed, 511 skipped.

## What session 16 part 2 did (2026-12-06, midday): Averages warned about; his stimvol run read

- **His answer** (on the open question): "I would allow the averaging of time series even if the
  stimfiles are different. That's because one might want to create an average for a different
  purpose. Just issue a warning, but don't disallow it." analysis/stimvol.py: an Average (no
  concatInfo) whose stimfiles hold different events is no longer refused -- the first stimfile's
  events (MATLAB's) and one warning per average saying how the others differ, naming a
  concatenation of the runs and a stimfile linked to the average itself (the flag
  MATLAB_AVERAGE_FIRST_STIMFILE is gone; `matlab=True` = MATLAB's reading, nothing compared;
  tests/conftest.py resets the once-only memo per test); `mrpytools check-session` notes such
  scans without counting them (exit status unaffected). Averaging itself (Average Time Series)
  never checked stimfiles. A concatenation OF averages stays refused for event-related analyses
  (MATLAB's getStimvol crashes at the nested entry; link a stimfile to each Average scan itself).
- **His stimvol_check run** (MATLAB R2025b, 12:52; recorded in the manifest): 52 cases, MATLAB's 11
  errors each where predicted; 55 of 55 reference tests after one test fix -- R2025b's evalc
  captures a warning()'s text as '[\bWarning: ...]\b ' (now read as 'Warning: ...'). His
  loadROITSeries re-run of 2026-12-05 21:59: 164 of 164.
- Suite: all sixteen parts pass, 4154 passed, 511 skipped.

## What session 16 did (2026-12-06): tutorial 4 (event-related); the model detrend; stimfiles

- **His answers** (Decisions, "His answers on tutorial 4"): tutorial 4 = event-related analysis,
  deconvolution (eventRelated) first, GLM_v2 its own tutorial later; then, after the reviews, (1)
  the model detrended like the data by default, (2) event-time and AFNI stimfiles ported, (3)
  set-stimfile's volume flag and skip.
- **docs/tutorials/04_event_related.md** (Fable writer, two reviews -- a newcomer's read, 16
  findings, and a code review, 14 --, a reviser): link the stimfiles (`mrpytools set-stimfile`,
  Edit > Scan > Set Stimfiles..., mrInit's popup), Concatenate Time Series, Event Related Analysis
  (both dialogs, varname, taskNum with mgl's fixation-staircase task, hdrlen), the r2 map (its
  noise level and spread, selection bias), eventRelatedPlot for a voxel and an ROI, a script with
  load_roi_tseries and load_analysis (error bars by refitting the ROI's mean series), steps 1-3 as
  a script, "Without mgl" (event times in seconds as the main route), "If something goes wrong".
  tests/test_tutorials.py runs it end to end on a synthetic event-related subject
  (tests/_tutorial_data.py) and checks each stage exactly against transcriptions of the MATLAB
  processing (concatenation to float32 rounding, d.scm to 1e-12, the fit to 1e-9 noise-free) plus
  derived statistical bounds (_Z from erfc).
- **The model detrended like the data** (analysis/eventrelated.py `concat_detrended` /
  `concat_filter_type` -- old concatenations without concatInfo.filterType read params.filterType
  from their .mat, the hipassfilter rule only as fallback --, make_scm, make_glm,
  glmv2/design.py make_design_matrix, GLM_v2's noise model, Show Design, roisConfidenceInterval,
  Recompute): the data's steps in the data's order (detrend, filter, the projection's detrend,
  projection, demean); estimates exact noise-free; `matlab=True` = MATLAB's model (reference tests
  run with it); the record `mrpytoolsStatistics` now also on erAnal/glmAnal, plus
  `mrpytoolsStatisticsVersion` = 2 (Recompute of an older 'corrected' warns that the detrend now
  applies; Merge warns when records differ). tools/model_detrend_simulation.py documents the sizes
  (docs/differences.md, "The model detrended like the data (2026-12-06)"). The projection's
  non-target voxels: estimates unbiased, r2 a little lower (documented).
- **Stimfiles** (analysis/stimvol.py): getStimvol's event-time (mylog: stimtimes_s, durations,
  stimDurationMode, supersampling) and 'afni' (stimts) branches; a concatenation whose runs and
  stimfiles don't pair is refused naming the runs (MATLAB: events of later runs land in earlier
  ones, or a crash for a run linked to two), a run without events on purpose = a stimvol file with
  `stimvol = {}`; Averages with several stimfiles take the first's events as MATLAB (when their
  events differ: a warning since his answer, part 2 below); pRF's stimulus images get the same check without
  refusing concatenations of averages (MATLAB's pRF handles them); `matlab=True` reaches getStimvol
  from every analysis; `mrpytools check-session` reports such sessions (the tool for existing
  data). edit/setstimfile.py: a stimfile whose pulses differ from (totalFrames +
  totalJunkedFrames) / volTrigRatio is flagged, and the first guess skips one with at most a
  tenth (mrInit's rule). edit/filesave.py `load_analysis` (loadAnalysis.m; File > Analysis > Load
  uses it). MATLAB's titles: Concatenate's and the per-scan Event Related dialog 'Set parameters',
  the scan list 'Choose Scans'. plot/interrogators.py `event_related_error_bars` (MATLAB's
  'Compute error bars', API only).
- **validation/stimvol_check.m** (suite 'stimvol', tests/test_stimvol_reference.py, 55 tests
  skipped until his run): event times, AFNI files, volTrigRatio, the pairing cases (MATLAB's
  misplacement and crash recorded), averages, supersampling.
- Suite: all sixteen parts pass, 4099 passed, 566 skipped (no data folders: the session-based
  reference tests of eventRelated, the GLM and GLM_v2, which now pass matlab=True, run only on his
  Mac).

## What session 15 part 6 did (2026-12-05, night): his loadROITSeries runs read

- **His runs**: loadroitseries_check in MATLAB R2025b Update 7 (21:42-21:43;
  validation/reference_loadroitseries.mat, 145 kB, sha256 a5ff2dca99ea, recorded in the manifest;
  87 cases, 19 ending in MATLAB's errors -- numberFrac, numberVector, pathOfLoaded, structArray,
  structNoName, mixedFile, entriesNothing, scanDefaultOtherGroup, scanBeyond, scanZero (fileparts([])
  errors in R2025b, after everything was read), groupUnknown, groupOut, matchOutside,
  matchOutsideVox, matchGroupUnknown, matchGroupOut, trapLoadTypeCaps, backVoxFrames, dialogCancel
  --, each as the reference test predicted); his Mac's pytest at 21:46
  (validation/out/session15e.xml): 258 tests, 58 failed, all in test_loadroitseries_reference.py;
  test_loadroitseries (79), test_interrogators, test_export and test_projection all passed.
- **The cause of the 58**: his MATLAB path puts mgl/utils/disppercent.m before mrTools' own. mgl's
  prints '<message>: ' and rewrites its percentage in place with `system('tput sc')` / `tput rc`
  (ESC 7 / ESC 8 in evalc's capture); a terminal ends with '<message>: took 0 secs 52 ms'.
  mrTools' own disppercent.m (what the port had followed) prints '<message> 00.00% ...' and
  backspaces, leaving '<message> took ...'. By the rule 'what he sees matches his MATLAB as it
  runs', the port now prints mgl's line (io/roitseries.py; help and docs/differences.md say so,
  and what mrTools' own prints); the reference test reads MATLAB's capture through a small
  terminal emulation (ESC 7/8, ESC [n D, backspace) and reads either disppercent's form as the
  same line. And R2025b's help output carries <strong> and link markup in evalc's capture
  (test_no_arguments strips tags).
- **Then 85 of 85** reference tests pass (and 79 of 79 unit tests): every expectation that had
  been a prediction from the MATLAB code held -- matchGroupUnknown's two viewGet lines and crash,
  argsUnknownGroup (getArgs' groupNum=2 changes MATLAB's call), the box of the scan's size read
  shifted by one voxel, the one-character ROI reading the current ROI's voxels, MATLAB's side
  effect on the view's ROIs (the last ROI read from a file stays), fileparts([]) erroring.
- Suite: all sixteen parts pass, 3942 passed, 511 skipped.

## What session 15 part 5 did (2026-12-05, night): loadROITSeries, with every option

- **His request** (before tutorial 4): "a port of the loadROITSeries function, with all of the
  options as in the original matlab version ... an extensive 'help' in the code". **His answers**
  (Decisions, "His answers on loadROITSeries"): the view's ROIs untouched; matched voxels outside
  the target scan get NaN.
- **Built** (Fable implementer, 59 min): src/mrpytools/io/roitseries.py `load_roi_tseries(v,
  roiname, scan_list, group_num, *options, load_type, keep_nan, match_scan_num, match_group_num,
  straight_xform, matlab)` = `loadROITSeries` -- every roiname form (loaded names, files in the
  current folder then ROIs/, paths, numbers, structs, struct arrays, lists, the ROI dialog), scan
  lists, groups by number or name (the view's current group changes, as MATLAB), loadType
  block/vox/none, keepNAN, matchScanNum/matchGroupNum, straightXform, MATLAB's messages (the
  disppercent 'took' line, the NaN lines with group:scan and percent), MATLAB's return shapes;
  its docstring is the help (~420 lines: arguments, options in both syntaxes, returned fields,
  messages, MATLAB's examples translated, notes, differences); called with no arguments it prints
  the help. core/getargs.py: a reusable port of getArgs (mrStr2num, quoted values, bare names,
  [] -> default by the first occurrence, its four messages). core/roi_coords.py: get_roi_coordinates
  takes an ROI struct (isroi copy, nothing installed; MATLAB's messages only with messages=True);
  new get_roi_coordinates_matching (getROICoordinatesMatching: 4-row, unchecked, duplicated
  coordinates kept). io/tseries.py's load_roi_tseries delegates (the interrogators, projection
  and export now print MATLAB's lines; their numbers unchanged).
- **Fable review** (15 findings, all verified by the fixer and fixed): the help and docs claimed a
  MATLAB fallback for an unknown matchGroupNum that is a crash; options MATLAB never reads in a
  call were validated; a path to another session's ROI file returned the view's ROI of that name;
  unknown Python keywords were swallowed; dotted names, one-character ROI names (MATLAB reads the
  current ROI's voxels), the returned structs sharing the view's arrays, struct arrays in files,
  logical values, message order; the MATLAB script's stand-ins could be shadowed by newView's
  mlrPath (now re-added after each newView, and recorded).
- **validation/loadroitseries_check.m** (suite 'loadroitseries', tests/test_loadroitseries_reference.py,
  85 tests skipped until his run): a synthetic session in validation/out/loadroitseries/ (three
  runs of two geometries, NaN voxels, a MotionComp group, ROI files, ROIs in the view), 87 cases
  recorded one by one (printout, the structs returned, errors, the view's ROIs and group
  afterwards) and three probes (disppercent, dir, fileparts([])); several cases end in MATLAB's
  crashes on purpose. Some expectations of MATLAB's behaviour are predictions from the code until
  his run.
- API only (mrLoadRet has no menu item). Suite: all sixteen parts pass, 3857 passed, 596 skipped.

## What session 15 part 4 did (2026-12-05, evening): his runs read; two MATLAB differences fixed

- **His runs** (2026-12-05): the GUI tests, **191 passed**, 0 failed, 0 skipped (15:19:39-15:30:50,
  validation/out/gui_results.xml; the four new Set Stimfiles tests and the Edit Stimfile ones
  among them); **setstimfile_check** in MATLAB R2025b Update 7 (mrTools 987169c094):
  validation/reference_setstimfile.mat, 24 kB, sha256 e1258f0e2c27, recorded in the manifest
  (`tools/reference_manifest.py --update setstimfile`). The non-GUI command of Open items 00000
  (f) was not run then (no validation/out/session15c.xml, and test_setstimfile.py was not in his
  .pytest_cache); he ran it after 3a0d7dc, at 15:46: 281 of 281 passed.
- **setstimfile: 24 of 25 at once** -- the 22 setStimfile cases (MATLAB's traps: Enter saving,
  typos and capitals unlinking, prefixed names misnumbered, two stimfiles with one number, links
  that are no listed stimfile replaced) and scanInfo's rows as predicted. The difference:
  `groupInfo('NoSuchGroup')` prints **two** lines, viewGet's '(viewGet) Could not find group:
  NoSuchGroup' (viewGet 'groupNum') and then '(groupInfo): No group NoSuchGroup'; the port's
  edit/info.py `group_info_lines` returned the second only (and sent the first to the log). Now
  both, in order; 25 of 25. setStimfile in a session whose first group is not named Raw prints
  both, as MATLAB.
- **His `sprintf('[%s|%s]', '', 'x')` = '[|x]'**: an empty text fills its %s with nothing; only
  an empty number gives sprintf no value (the reviewer's reading). core/selectinlist.py
  `scan_entry` had dropped empty texts too: a scan with the description '' is now listed
  '1: (run01.nii)' (was '1:run01.nii ('), both empty '1: ()'; a description `[]` (None or an
  empty array here) still '1:run01.nii (' as in MATLAB. docs/differences.md's selectInList row
  says so, with his evidence; edit/info.py's groupInfo text already followed MATLAB's rule.
- Suite: all sixteen parts pass, 3778 passed, 511 skipped (the 25 setstimfile reference tests
  now compare).

## What session 15 part 3 did (2026-12-05): setStimfile; Scan Info's stimfiles

- **His request** (mid-turn): "a port of the setStimFile function, which associated MGL stimfiles
  with individual scans" -- MATLAB's is ~/proj/gru/mrTools/setStimfile.m (Justin Gardner 2006, in
  the lab's gru repository, called by dofmrigru.m / dofmricni.m), an interactive command-window
  tool: groupInfo('Raw'), each Etc stimfile with its times, volumes and linked scans, the prompt
  "Enter association array or (y to accept current, q to quit)", viewSet stimFileName per scan of
  group 1. **His answers** (Decisions, "His answers on setStimfile"): terminal + script + window
  dialog; fix MATLAB's traps.
- **Built** (Fable implementer): src/mrpytools/edit/setstimfile.py -- `set_stimfile(session_dir,
  association=None)` (the listing and prompt in a terminal; an association applies without
  asking), `mrpytools set-stimfile [session]` (exit 0 saved, 1 nothing saved, 2 no session, 130
  Ctrl-C), the Qt-free SetStimfileDialog and the port-only menu item **Edit > Scan > Set
  Stimfiles...** (after Unlink Stimfile; writes_session: refused read-only); edit/info.py
  `group_info_lines` (groupInfo's text). Answers parsed with combine/mexpr.py (str2num's syntax,
  no function calls, operators only with a scalar operand, ranges capped). Traps fixed: Enter asks
  again (MATLAB saves); a typo, unknown numbers, a wrong length refused with messages (MATLAB
  unlinks); numbers from the regexp match (prefixed names); files without myscreen listed; two
  stimfiles with one number refused (MATLAB misreads the names in viewSet: a silent kept link or
  'Index exceeds' after saving earlier scans); one save (mrSession.mat.bak keeps the old state).
- **Fable review + fixer**: the main trap kept from MATLAB -- **a scan linked to a file that is
  not a listed mgl stimfile (event times, a subfolder, a full path) lost its link on y / OK** --
  now keeps it (terminal -1, "Scan 4 keeps its link ..."; dialog "Keep: <link>" preset; scripts -1
  or the name); by-order guesses marked "(not linked now)"; stimfile 00 not typeable (0 = none);
  read-only refused before anything is printed; CLI errors (full disk, a changed mrSession.mat)
  explained, exit 1, nothing half-written.
- **His note: "displaying the scan's info (through the Edit menu) don't show linked stim files"**
  -- Scan Info (edit/info.py scan_info_fields) now has scanInfo.m's rows in its order: the
  stimFilenames rows (four names per row), the scan's .mat params at the end ('Parameter from
  associated mat file'; e.g. a MotionComp scan's baseScan, interpMethod, crop), MATLAB's help
  texts verbatim, totalJunkedFrames as num2str (it showed '[0.0]'). docs/differences.md's Info
  row updated (it said these viewGet parameters were not ported).
- **validation/setstimfile_check.m** (suite 'setstimfile', tests/test_setstimfile_reference.py,
  25 tests skipped until his run): a synthetic session made with mrInit in
  validation/out/setstimfile/; groupInfo's text, setStimfile driven by a stand-in input.m (current
  folder shadows the built-in), the links saved, scanInfo's rows (part C). Expectations of MATLAB's
  error cases are predictions until then.
- Noted, not changed: core/viewget_session.py `_prepend_etc` keeps a full-path link as stored
  (MATLAB's fullfile prepends Etc); **core/selectinlist.py assumes MATLAB's sprintf drops an empty
  text argument** ('1:run01.nii (' for an empty description) -- the reviewer's evidence (his
  references: mlrDispElapsedTime's `sprintf('%s%i sec ', '', 9)` gives '9 sec') says only empty
  numbers are dropped, so MATLAB would show '1: (run01.nii)': one line in MATLAB settles it
  (Open items 00000 (f)). Settled by his run ('[|x]'): fixed in part 4.
- Suite: all sixteen parts pass, 3753 passed, 536 skipped.

## What session 15 part 2 did (2026-12-05): tutorials 2 and 3; mrAlign's data-safety fixes

- **His answers** (Decisions, "His answers on tutorials 2-3"): two tutorials; alignment's main
  path mrTools' two-step route; slice-time correction: the tutorial advises unticking it (no code
  change). Found while researching: the **site preference defaults to 'NYU'** (as MATLAB's
  mrGetPref), so slice-time correction silently assumes Siemens-interleaved slices; viewGet
  sliceOrder ignores the NIfTI header and dcm2niix's SliceTiming (wrong for multiband) -- a later
  feature if he wants it.
- **docs/tutorials/02_motion_compensation.md** (Full Motion Comp, every dialog row, slice timing,
  checking the motion plot and the movie, the script, MATLAB notes) and **03_alignment.md**
  (close the window first and note MotionComp scan 1's file; the canonical volume and its
  coordinate frame; session anatomy -> volume, Save Alignment; Reload Source as Destination; the
  run's mean, Initialize from Header; Export to mrLoadRet-4.5; checks; the no-anatomy box; a
  two-part script with a check between, mrAlign's questions stopping it). Tutorial 1 and the
  index linked.
- **tests/test_tutorials.py + tests/_tutorial_data.py**: a synthetic subject (canonical volume in
  frame A; session in frame B moved by a known rigid T; EPI covering the whole head, runs with
  known motion up to 1.5 mm / 1.5 degrees). The end-to-end test runs tutorial 1's shell lines and
  scripts, tutorial 2's script and tutorial 3's two scripts as a reader would: every frame's
  motion recovered to 0.1 mm at the volume's corners (the saved transforms are in MATLAB's
  1-based, x/y-swapped voxel coordinates); the session anatomy within 0.04 mm of T; every
  exported run within 0.5 mm; the saved view's bases removed. Also: the dialogs' rows = the
  tutorials' tables, the slice orders and defaults, mrAlign's names, every menu path against the
  menus' definitions (no longer any string constant). (The reviewer's point: with the EPI's field
  of view inside the head, estMotionIter3's zero-filled warps biased the estimate to ~60 % of the
  motion -- MATLAB's algorithm, faithfully ported; **a hypothesis worth checking for real slabs
  that cut through the brain**, not tested further.)
- **Fixed in the code** (review findings verified first; calls open to his veto,
  docs/differences.md): Save Alignment / Set Base Coordinate Frame refuse to replace an
  `<image>.mat` that is not a base file (a run's motion compensation, an average's or a
  concatenation's -- MATLAB overwrites it; `matlab=True`); Save Alignment (and Save Alignment to
  File(s)) refuse a destination with sform_code 0 (its sform reads as the identity: the alignment
  saved maps to voxels, ~100 mm off, with code 1) and warn for codes 2/4 (saved: right in that
  frame, but mrLoadRet uses only 1 and 3); Export warns for 2/4 as for 0; '~' in the
  volumeDirectory preference expanded (mrAlign's dialogs, the Qt file dialogs, fslabel,
  viewget baseCoordMapPath); motion compensation's five np.nanmean -> mlab.nanmean (bit for bit,
  no 'Mean of empty slice' warning); documented: the crop and robust help texts are wrong in
  MATLAB too (the crop limits the estimate; robust is the motion estimate's), motionCompDefaultParams
  read from ~/.mrDefaults.mat but kept in memory only. **Not fixed** (agent's notes): Talairach's
  setTalXform saves `<destination>.mat` the same way (the same trap); other '~' readers use the
  file dialogs (covered).
- Suite: all sixteen parts pass, 3652 passed, 511 skipped (no data folders connected).

## What session 15 did (2026-12-04 night to 12-05): `mrpytools init` with mrInit's dialogs; tutorial 1

His request: "build some tutorials explaining how to use mrPyTools. I would like the first tutorial
to explain how to init a new session given a bunch of nifti files." Run in parallel with the
model-comparison session (a9fa94c, 80b6238 landed meanwhile; this session committed only its own
files).
- **Found first**: `mr_init` (validated against MATLAB) was reachable from Python only -- the GUI
  refuses a folder without mrSession.mat, no `mrpytools init`; the Qt parameter dialog did not
  switch `group=scanNum` text/number rows, and mrInit's callbacks were MATLAB names that
  FieldCallbacks never calls; a script got no messages and a silent No to "Overwrite?". **His four
  answers** (Decisions, "His answers on the tutorials"): dialogs first (not the recommendation),
  the reader's own files, Markdown in docs/tutorials/ with a test, newcomers + MATLAB notes.
- **Design (main-session call, open to his veto)**: no generic `group=` support in the shared
  dialog; mrInit's per-scan rows are a Qt-free state class, as motion compensation's
  (analysis/motioncompgui.py, notes/05): core/mrinit.py `MrInitGroupDialog` (one method per MATLAB
  callback: the scan switch, mrInitJunkFrames, mrInitCopyParameters; `mlr.ui.params_set`); the
  stimFile popup was already switched per scan by core/paramsinfo.py ContingentPopup. With no GUI
  the result equals default_params exactly (the phase1 MATLAB comparison unchanged).
- **Built** (Fable implementer, then the main session): gui/initapp.py = `mrpytools init
  [session]` (folder checked before Qt: Raw/TSeries, a usable image, **no .nii.gz** -- MATLAB's
  mrInit accepts them but cbiReadNifti cannot read them --; QtUI without a main window; a last
  line on stdout, exit status), cli.py `init`, gui/app.py's hint; gui/paramsdialog.py
  `_commit_pending`: a typed, uncommitted text is committed before an arrow, push button,
  checkbox, popup or OK acts (Qt buttons take no focus on a click -- the arrows on every platform,
  the others on macOS -- so a description typed for scan 1 was lost at the stepper); mr_init
  `overwrite=None/True/False`, warnings (junkFrames + nFrames > frames, non-finite frame counts,
  compressed scans, abnormal frame periods kept).
- **Two Fable reviews** (code; the tutorial read as a newcomer and as a MATLAB user) and one
  fixer -- every finding confirmed: a NaN frame count leaked into other scans at a scan switch
  (NaN != NaN made it an "edit" every round: core/ui.py `_same_value` and the dialog's `_same` now
  NaN-equal; the state class ignores field callbacks in a scan-switch round); **the new GUI tests
  had redefined `_choose` / `_type_into`, which would have broken ten existing session tests on
  his Mac** (renamed; tests/test_hygiene.py now fails on a top-level name defined twice in a test
  module); Ctrl-C did nothing while a dialog waited (SIGINT default around mr_init); hooks could
  leak on an early error; the commit could run on a closed dialog; mlrImageGetAllFilenames'
  rename hint proposed `.hdr` for a `.nii` (unreadable: Fixed on purpose, docs/differences.md);
  the tutorial's Finder drag would have MOVED originals (Option-drag copies), `overwrite=True` in
  a script drops the other groups (as MATLAB's `mrInit(sp,gp)`), `mkdir ~/data` was missing, and
  more (all applied).
- **docs/tutorials/** (README: conventions, safe commands; 01_new_session.md: layout and file
  rules, dcm2niix, the dialogs, checking Readme.txt / `mrpytools info`, opening the session, the
  script route, troubleshooting, "If you know MATLAB mrTools" notes). **tests/test_tutorials.py**
  runs the tutorial's shell commands in bash with a scratch HOME on stand-ins for dcm2niix's
  output, then its Python blocks unchanged, and compares Readme.txt and `mrpytools info` with
  what the tutorial prints; ties dialog titles, field tables, quoted messages and menu labels to
  the code; lints every command (cp/mv -n, one source, destination last, no wildcard, mkdir
  without -p, gunzip only inside the session, no rm, harmless if cut at any space).
- Suite: all sixteen parts pass, 3621 passed, 511 skipped (no data folders connected).
  Not verified here: real Qt (the GUI tests), the dialogs coming to the front from Terminal,
  Ctrl-C under SIG_DFL -- Open items 00000.

## What session 14 part 5 did (2026-12-04, afternoon): model comparison -- the cross-validation core, V1 truths, a divNorm problem

- His decisions on notes/08 (Decisions, "His answers on model comparison") and his question about
  sessions that mix rings, wedges and bars: folds stratified by stimulus type and direction, the
  difference reported per stimulus type as well as pooled.
- **src/mrpytools/analysis/prf/crossval.py** (Fable agent; tests/test_prf_crossval.py, 39 tests,
  ~6 s): run labels from the stimfiles (else the images; caller's labels first), stratified folds
  with a balance report (his Concatenation 1: {1,5}, {2,6}, {3,7}, {4,8} -- one wedge/ring and one
  bar run held out each), sub-concatenations (the full concatenation's model restricted to the
  runs, bit for bit when the runs share pRFFit's time step; his runs' steps differ by 2e-6 s:
  <= 1.9e-6 of the scale), prepare_cv with fold.prepare() / release() one fold at a time (memory
  per fold, library full prefit: 0.57 GB), fold.fit / evaluate, combine_folds (cvR2, cvr, per run,
  per stimulus type), the driver's FitPool unchanged (fold.static / tasks; 2 workers = in-process
  bit for bit), run_differences, sign_flip_test (exact). No leakage (tested: a held-out run's data
  or stimulus changes no trained parameter, hrfIndex, beta or prefit). Calls open to his veto:
  notes/08 "Implementation status" (cvr pools the folds' predictions beta*m; a voxel failing in a
  fold gets NaN; betaEachScan refused). Not built: the driver's crossval mode, the comparison tool.
- **tools/prf_v1_truths.py** (Fable agent; tests/test_prf_v1_truths_tool.py, 3 tests, 12 s, skip
  without the session): FreeSurfer's lh/rh V1_exvivo.thresh labels mapped into Concatenation 1 in
  memory (Import Freesurfer Label's conversion, then the scan's transforms; nothing installed or
  saved; checks: the session's surface base equals the import, V1 at the occipital pole, 96-98 % of
  pRFNext's good V1 voxels contralateral), selection by the circular Gaussian's prefit r2 >= 0.2,
  fits with the library (gaussian, gaussian-css, divNorm and 'divNorm-gs0' -- divNorm started at a
  surround gain of 0 --) with residual SD and AR(1). Ran here (quick prefit, levenberg-marquardt,
  ~14 min): 200 voxels; the JSON is in that Claude session's outputs folder
  (prf_model_comparison/v1_truths.json, not in the repo); summary in notes/08. His session and the
  FreeSurfer subject unchanged (file lists, sizes, mtimes before/after).
- **divNorm with the library has poles** -- found by checking the truths agent's claim under the
  real defaults (its explanation, "the start is dominated by the unnormalised surround", was
  wrong; memory note "check agent claims"): pRF_divNorm.m convolves the drives with the HRF and
  then divides; 17 of the library's 20 HRFs have an undershoot, so the convolved surround drive
  dips below 0 and the denominator gs*conv(p-) + dc crosses 0 at the start. On 12 of his V1
  voxels the default divNorm ends > 0.005 below the nested Gaussian in 7-8 of 12 with the library
  (either optimizer), 0 of 12 with the canonical HRF (pRFGUI's defaults, MATLAB's setting; also LM,
  full or quick prefit), 0 of 12 with the division moved before the HRF (Aqil et al.'s / prfpy's
  order, a scratch run) -- which then lands within -0.004..+0.018 of CSS in-sample. divNorm has 6
  identifiable parameters (gs/dc and ac/gc, not the four gains and constants). notes/08 "divNorm
  with the HRF library" (also corrected: Aqil's DN model is NOT pRFv2's divNorm -- same formula,
  other order). **His decision pending** (Open items 0000a): which divNorm the comparison uses.
- Tests: prf3 332 passed, 2 skipped with the new files (the rest untouched: no other src change).
  The model-recovery simulation waits for his decision.
- **His decision: (a)** -- the port-only rfType **'divNorm-neural'** (Fable agent; models.py
  _DivNormNeural = _DivNorm with hrf_first False; fit/lean/gui/driver/merge; a save note for
  MATLAB; DIVNORM_UNDERSHOOT_WARNING when MATLAB's 'divNorm' runs with the library or a
  diffOfGamma HRF; the rfType help recommends levenberg-marquardt or nelder-mead-bnd for both
  divNorm types -- measured: plain nelder-mead drove gs or dc below 0 in simulations;
  tests/test_prf_divnorm_neural.py, 20 tests; expectations of five existing test files updated
  for the rfType list; docs/differences.md subsection; a driver-level differential check against
  the source before it: 45 runs, all 4,230 values identical). crossval.py review fixes (Fable
  reviewer + fixer, commit d769829).
- **The model-recovery simulation** (Fable agent; tools/prf_model_comparison_sim.py, README
  section; 300 synthetic voxels from his V1 fits, quick prefit, 35 min here): his stimulus barely
  separates CSS from divNorm-neural per voxel; per ROI "divNorm-neural better" is trustworthy (never
  under another truth), "CSS better" also appears under a Gaussian truth; divNorm-neural's local
  optima (training fits below the nested Gaussian in ~8 % of folds) cost most of the power -- a
  second start at the nested Gaussian's point is the fix it points to. The main session checked
  the local optima with the full prefit: fewer (6 of 14 remain) but not gone. notes/08 "Model-
  recovery simulation: results".
- Suite: 4015 passed, 38 skipped (all fifteen parts; the AFNI and hrflib suites now run).
- **His answer on local optima: the option nestedStart** (Fable agent; commit a9fa94c): the
  Gaussian fitted first, the model fitted from its usual start and from the Gaussian's fitted point
  (models.Model nested-start hook: CSS exponent 1, divNorm / divNorm-neural surround gain 0,
  DoG-CSS B2 0 and exponent 1, diffs / divs surround gain 0, elliptical R 1, hdr at its start;
  each verified against the Gaussian bit for bit or to rounding), the better kept, d.nestedStartWon;
  driver, crossval (a shared Gaussian plan), Continue / merge checks; the GUI row nestedStart
  ('auto' / 'on' / 'off'). Simulation rerun with it (Fable agent; sim_nested.json): local optima
  gone (0 of 1200 folds per model), per-ROI power 99-100 % both ways, "CSS better" under a Gaussian
  truth 99 % -> 18 % (notes/08 "Second run"). Independent review (Fable Plan) and fixes (Fable
  agent): **'auto' is off with plain nelder-mead** (it ignores the bound the nested point sits on
  and walked into negative surround gains -- his decision said "on by default for divNorm-neural";
  this refinement is open to his veto), the two ends compared after each one's HRF re-check, the
  Gaussian takes the model's HRF (canonicalFunction), elliptical's Gaussian start off the pixel
  floor, warning texts corrected (117 of 200; the positivity condition), FitPool.close frees its
  static data, a prefitOnly Continue, crossval checks; a driver-level differential check (45 runs,
  160 million values) shows MATLAB's rfTypes and gaussian-elliptical unchanged under 'auto'.
- **Test parts: sixteen** since this part (prf3 had grown to 157 s): prf4 = the model-comparison
  tests (crossval, divnorm_neural, nested_start, the two tools' smoke tests). A parallel Claude
  session (session 15, tutorials / `mrpytools init`) works in the same tree: commit only your own
  files (`git add <paths>`, never -A), and check `.git/index.lock`'s age before removing it.

## What session 14 part 4 did (2026-12-04, morning): his AFNI and MATLAB runs read

His runs of 07:19-07:26 (validation/reference_afniprf6.nii / .json, validation/reference_hrflib.mat,
validation/out/prf_session15.xml, gui_results.xml; his data unchanged; the commits pushed):
- **hrflib**: GLMsingle's MATLAB getcanonicalhrflibrary (119 duration/TR pairs) and interp1
  'pchip' (27 cases) against the port: within 0.06 eps of the scale and 1 eps; the library file
  GLMsingle's. Recorded in the manifest; passes on his Mac and here.
- **AFNI (afniprf6)**: AFNI_26.3.14; the corrected model's 14 runs all succeeded, and **5 of the
  suite's 8 tests pass**: the pixel -> (x, y) mapping is the expected one, every Gaussian image is
  elliptical_rf's to float32 rounding (theta's sign and the major axis included), every time
  course is the port's stimulus product exactly (after a fix of the test's reader: AFNI 26 prints
  the time course on stderr as one line 'result: ...', stdout only '-- have nt = N'). The other
  three failed because **get_afni_model_PRF_6_BAD crashed** (exit 139) after "** PRF: dset nt =
  83, tslen = 144": the pre-2018 program has no NT and assumes 144 frames. A Fable agent made
  script version 4 (the pre-2018 runs get the 83 frames + 61 blank ones; the corrected model keeps
  83; the sidecar's value counting reads 'result:' lines; a run whose time course is on stderr
  counts as OK) and stand-ins that crash like it unless given 144 frames and print like AFNI 26
  (self-tests: 32 pass; the old behaviour fails them). docs/differences.md's AFNI paragraph
  rewritten from the result (AFNI's +y on a screen depends on the stimulus dataset's layout: LSA,
  as AFNI recommends, would make it point down -- a caveat for comparing published angles).
- The pRF tests otherwise all pass on his Mac (436 of 440: the four AFNI ones above); the GUI
  tests 176 passed (the hrfType and elliptical rows included).
- Then (his message during this part): "propose an approach for doing model comparison to
  compare the various pRF models statistically, given the different numbers of parameters across
  models. For example, I want to compare the CSS model to the divNorm model, both run with the
  hrf library (using the particular hrf that maximizes the fit for that particular model)" --
  notes/08_prf_model_comparison.md.

## What session 14 part 3 did (2026-12-03 night to 12-04): the AFNI script; the GLMsingle HRF library

- **The AFNI script's failure** (his re-run with a log, then a `tcsh -x` trace and the temp folder
  it left, copied into validation/out/afniprf6_tmp): everything worked on his Mac up to the
  stimulus (AFNI 26.3.14; every 3dcalc/3dTcat status 0; 83 frames); then `cat > cases.txt <<
  'EOT_CASES'` never ended -- tcsh compares a here-document's end line with the word as written,
  quotes included -- so the rest of the script went into cases.txt and the script ran off its end
  silently. A Fable agent rewrote it as a POSIX sh script (validation/afni_prf6_check.sh, the
  case table and the sidecar's awk program as files beside it: afni_prf6_cases.txt,
  afni_prf6_sidecar.awk; .tcsh deleted), proven end to end in the sandbox under dash, busybox sh
  and bash --posix with stand-in AFNI programs (success, failing cases, no _BAD program, the
  stimulus failing, INT/TERM/HUP), with permanent self-tests in tests/test_prf_elliptical_afni.py
  that run it under his own /bin/sh before the real run. Not proven: real AFNI after the stimulus
  (the model programs' output, the Gauss file, 3dTcat's NIfTI) -- his run.
- **The GLMsingle HRF library** -- his request (mid-turn): "the Gaussian-hdr fit searches for
  parameters for the hemodynamic response function that best explain the data. Can you instead
  use the HRF library from glmsingle to choose the best HRF for each particular voxel. That may be
  more efficient and stable than allowing each HRF parameter to float freely." His answers
  (Decisions): an HRF option for every rfType; the joint prefit plus one re-check. Built with
  Fable agents (core; MATLAB check; application; simulation), one independent review (no wrong
  fitted number; one real bug: the canonical-model search with library voxels lacking an
  hrfIndex -- a crash with matlab=True, a log flood otherwise --, a wrong claim about the
  library's peak times, a wrong speed ratio, cosmetic issues), one fixer.
  - analysis/prf/hrflibrary.py: GLMsingle's TSV (20 HRFs: spm_hrf(0.1, NSD parameters) at 0.1 s,
    0-50 s) bundled byte for byte in analysis/prf/data/ with its BSD-3 license (package data in
    pyproject.toml; .gitattributes keeps it binary), getcanonicalhrflibrary(duration, tr) as
    GLMsingle's MATLAB (not its Python version, which normalizes differently) with a literal port
    of MATLAB's pchip; the kernels pRF uses: getcanonicalhrflibrary(step, step) at the stimulus'
    time step (one frame's response; at 1.5 s they peak at 3.4-6.5 s, GLMsingle's order).
  - fit.py: fitParams.hrfType 'canonical' (default, also when missing) or 'GLMsingle library';
    the joint prefit over (grid point, HRF) pairs (stimulus products shared; float32, K x n x T);
    the fit with the HRF fixed; the re-check of the 20 HRFs at the fitted parameters with the
    optimizer's own objective and at most one refit; fit.hrfIndex; pRFFit(hrfIndex=) (a script
    option; pRFPlot's getModelResponse uses it); gaussian-hdr refused. With 'canonical' every
    value is bit for bit the old code's (differential checks: 42 million values; driver runs).
  - The application: pRFGUI's port-only row hrfType (saved in the analysis: every new analysis's
    params hold pRFFit.hrfType, 'canonical' by default -- MATLAB ignores it); d.hrfIndex,
    d.hrfLibrary and an overlay hrfIndex (1-20, summer) for library analyses; refusals before
    computing (gaussian-hdr + library; Continue with another hrfType); a save note (MATLAB's
    pRFPlot/Continue would use the canonical gamma -- wrong curves without an error); pRFPlot
    with the voxel's own kernel.
  - The MATLAB check: validation/hrflib_check.m (GLMsingle's own getcanonicalhrflibrary for 119
    duration/TR pairs, interp1 'pchip' on 27 designed cases), suite 'hrflib', tests/
    test_prf_hrflibrary_reference.py -- not run yet (Open items 0000).
  - **The simulation of his hypothesis** (tools/prf_hrf_recovery.py; 10,530 fits; docs
    "Against gaussian-hdr and the canonical HRF"; results copied to the session's outputs folder,
    prf_hrf_recovery_20261204/): true HRFs from the library, from gaussian-hdr's gamma family and
    perturbed SPM double gammas (neither). **Efficiency holds** (gaussian-hdr 2.6-4.7x the
    library's time per voxel on bars, 1.8-3.0x on his concatenation; the library 1.1-1.3x the
    canonical's); **stability holds strongly** (gaussian-hdr's HRF at a bound or implausibly
    narrow in 30-54 % of noisy voxels, even for its own family; timelag and tau anti-correlated
    r -0.95 to -0.99: only their sum is identified); **accuracy partly** (centres equal to
    gaussian-hdr's; size and HRF shape better unless the truth is a gamma); the canonical HRF loses
    whenever the true HRF peaks late (14 of the 20 library kernels peak after pRFv2's default).
- Suite: **3918 passed, 49 skipped** (after clearing the sandbox's full disk).

## What session 14 did (2026-12-03, later): the elliptical pRF model 'gaussian-elliptical'

His request: "can you add a new model that allows for elongated, elliptical pRF's (not confined
to be circular Gaussians)? Following the approach outlined by Silson et al. from Chris Baker's
lab at NIH." Research first (web search; told him before building): Silson, Reynolds, Kravitz &
Baker (2018, J Neurosci 38:2294) fit AFNI 3dNLfim's Conv_PRF_6 (written by Rick Reynolds for
them, 2014); AFNI found an error in its ellipse formula in June 2018 (model_conv_PRF_6 v1.2,
20 Jun 2018; history: "fix rotation term, B should be 2*B"; the old model kept as
get_afni_model_PRF_6_BAD) and Silson et al. published a correction (J Neurosci 38:9303,
conclusions unchanged); v1.2: sigma = the MINOR-axis SD, sigrat R = major/minor >= 1, theta =
the major axis' counter-clockwise angle from +x, in [-pi/2, pi/2). Lerma-Usabiaga, Winawer &
Wandell (2021, J Neurosci 41:2420) found the corrected AFNI fits return aspect ratios 2.5-3 for
noise-free CIRCULAR ground truth, and noise inflates ratios for small pRFs; their conclusion: V1-V3
pRFs are nearly circular. Then his answers (Decisions, "His answers on the elliptical model"), four
Fable implementers (core; AFNI check; application; simulation tool), two independent Fable reviews
(no wrong number; real findings in all parts), three fixers, the main session's checks.
- **The model** (analysis/prf/models.py `elliptical_rf`, `_Elliptical` = 'pRF_elliptical'; Model
  hooks rf, separable_rf, rf_widths, canonical_params, start_candidates, extra_overlays,
  overlay_values, unround_constraints, all defaults bit for bit the old behaviour): parameters x,
  y, rfWidth (minor SD), sigmaRatio, theta (radians); in degrees on the stimulus; pRF_gaussian's
  frames, HRF and filtering, so **'gaussian-elliptical' at R = 1, theta = 0 is 'gaussian' bit
  for bit** (nested: his planned model comparison). pRFv2's machinery (prefit, HRF, filtering,
  the three optimizers, scaleAndOffset/correlation), not AFNI's 3dNLfim. After pRFv2's circular
  prefit a **shape grid** of 13 starts (the circle at R = 1.1, and R 1.5/2/3 x 4 orientations at
  the prefit circle's area) is evaluated with the optimizer's own objective and the best starts the
  fit; afterwards the parameters are put in AFNI's canonical form (R >= 1, theta in
  [-pi/2, pi/2)); prefitOnly stays the circular prefit. Default constraints: sigmaRatio >= 1 and
  **rfWidth >= one stimulus pixel** (his decision; 0.1499 deg on his stimulus; setFitParams'
  0.1 rounding undone for it); levenberg-marquardt and nelder-mead-bnd honour them, pRFv2's
  nelder-mead does not (as MATLAB). fit.py: `_best_start`, `_outside`; lean.py: the elliptical
  RF on the kept pixels (non-separable). Existing models: a differential check against the source
  before showed every value of the seven models identical (getModelResidual, prefits,
  getModelResponse, whole fits, every algorithm, both precisions, matlab on/off, concatenations).
- **Application** (driver.py, gui.py, plot/prfplot.py): an elliptical analysis has the four
  overlays plus sigmaRatio (cool, [1 4]), theta and radialDeviation (degrees, hsv over [-90 90]);
  **rfHalfWidth is the equal-area SD rfWidth*sqrt(R)**; theta/radialDeviation NaN only at R
  exactly 1 (in practice prefit-only runs: fitted circles get an arbitrary angle -- threshold the
  orientation maps on sigmaRatio). pRFGUI: the eighth rfType choice (MATLAB's seven keep their
  order). pRFPlot: title with sigmaRatio and theta; pRFPlotROI draws ellipses from the overlays.
  Two run messages: the save note (MATLAB's pRFPlot and Continue cannot use the analysis; MATLAB
  loads it and shows its overlays) and the noise warning (every algorithm; the floor sentence).
  A differential test (tests/test_prf_elliptical_app.py, MRPY_PRF_SOURCE_BEFORE) ran 17 driver
  runs of the old and new code: identical apart from dates.
- **AFNI reference** (validation/afni_prf6_check.sh; suite 'afniprf6' -- tests/_reference.py
  now handles non-MATLAB suites with a sidecar; tests/test_prf_elliptical_afni.py): AFNI's own
  Gaussian images and time courses for 14 designed cases, v1.2 and (if built) _BAD; the test infers
  AFNI's pixel->(x, y) mapping from circular cases only and verifies every other case against
  elliptical_rf to AFNI's float32 rounding. **Not run yet** (Open items 0000): it settles the
  expected mapping, AFNI's y direction on screen (the source recommends an LSA stimulus, in which
  +y would point down: then AFNI's counter-clockwise theta is clockwise on screen -- to be
  confirmed), and what the pre-2018 model drew (expected: its reported ratios and angles describe
  other ellipses, e.g. AFNI's help example (0.05, 5, 22.5 deg) drew ratio 2.53 at 76.7 deg).
- **Simulation** (tools/prf_elliptical_recovery.py; 10,440 fits in the sandbox, before the floor
  existed; docs/differences.md "Recovery and the noise floor"): noise-free, circles come back
  circular with every algorithm (median 1.00; the Lerma-Usabiaga test passes) and ellipses are
  recovered; with noise sigmaRatio is inflated, strongly at <= 1 deg, the same under
  levenberg-marquardt and nelder-mead on the same voxels; detectability with a guaranteed
  false-positive bound: on his 8-run concatenation R = 2 is detected at >= 1 deg up to noise 1
  (r2 0.5), on one bar run only at >= 2 deg and low noise; under horizontal/vertical bars ONLY the
  two marginal SDs are identified (ratio and orientation lost: a 45-degree ellipse equals a
  circle) -- his bars sweep in 8 directions and his other runs are wedges/rings, so his data
  identify both. With the floor, needles end at one pixel (sigmaRatio 1.3-11.5 instead of up to
  590); the inflation stays.
- Corrected on the way: a first claim that nelder-mead makes needles where levenberg-marquardt
  does not came from the core tests' QUICK prefit on a 0.625-deg pixel grid (0 needles with the
  full prefit); no algorithm is recommended against spurious ellipticity. nelder-mead-bnd
  occasionally ends a weak ellipse (R <= 1.35) on the R = 1 bound (0-2 of 84 noise-free; toward
  circular); a restart there would halve it for ~25 % more evaluations (not done: his call).
- Suite: **3832 passed, 43 skipped**. prf_bench's synthetic stimulus is 143 x 192 pixels with 108
  frames; his bar runs are 192 x 108 pixels with 143 frames (the same pixels x frames product, so
  its timings stand).
- **His runs, 2026-12-03 20:16-20:39** (read from validation/out/: prf_session14.xml,
  gui_results.xml, prf_bench_MH02276409MDI_20261203-203925.json): the pRF tests **348 passed, 0
  failed, 9 skipped** (the 8 of afniprf6 -- its reference missing -- and the differential test
  without MRPY_PRF_SOURCE_BEFORE): sessions 13 and 14 pass on his Mac (numpy 2.5.5 / Accelerate),
  the two MATLAB references included; the GUI tests **175 passed, 0 failed, 0 skipped** (the
  numWorkers row, the eighth rfType); his data unchanged. **The AFNI reference was not written**
  (validation/reference_afniprf6.* absent; the manifest's --update at 20:16:06 rewrote only its
  "about" text, in this commit): his re-runs with a log and a `tcsh -x` trace (20:56, 21:15:
  validation/out/afni_prf6_check.log, afni_prf6_trace.log, and afniprf6_tmp, a copy of the
  temporary folder left behind) showed everything up to the stimulus working (every 3dcalc and
  3dTcat status 0, 3dinfo -nt 83) and then `cat > cases.txt << 'EOT_CASES'` never ending -- tcsh
  ends a here-document only at a line equal to the word as written, quotes included, so the plain
  EOT_CASES line did not end it, cases.txt swallowed the rest of the script and tcsh ran off its
  end without the cleanup (its /tmp/afniprf6* folders stay on his Mac) -- so the script was
  rewritten the same evening in POSIX sh (validation/afni_prf6_check.sh, with the case table
  afni_prf6_cases.txt and the sidecar's writer afni_prf6_sidecar.awk as files beside it;
  afni_prf6_check.tcsh deleted) and proven in the sandbox with stand-in AFNI programs under dash,
  busybox sh and bash --posix (every outcome, and every test of the suite on its reference) --
  his run of it is Open items 0000 (a). The benchmark
  (gaussian, nelder-mead, 240 synthetic voxels of 108 frames, BLAS pinned), ms per voxel:
  existing objective 100.1 (1 worker) / 11.2 (20 workers) full field, 108.5 / 12.1 disc; lean
  45.3 / 8.1 full, 40.9 / 7.4 disc -- the lean objective is 2.2-2.7x with one worker but only
  1.4-1.6x with 20: it scales 5.6x over 20 workers against the existing objective's 9.0x
  (probably memory bandwidth: its evaluation is mostly the stimulus product, read again for every
  voxel's every evaluation -- the case for batching voxels into one matrix product, Development
  candidates 0). Against this morning's default (existing objective, 8 workers: 18.5 ms) 2.3-2.5x.
  Fitted parameters: every worker count identical; lean vs existing identical for all 80
  good-signal voxels with the full field (weak 73/80, max 0.14 deg; noise 40/80), within 0.0014
  deg for good ones with the disc (pruned float32 sums), the large differences only where the
  objective is flat (noise voxels; a weak voxel nelder-mead drove 400 deg off the screen with
  either objective, r2 equal to 1e-8). His concatenation has ~1,244 frames, ~11.5x the bench's:
  per voxel several times slower (sandbox: T = 1000 cost 4.6x T = 108).

## What session 13 did (2026-12-03): pRF (v2) speed for whole-brain fits

His request: "focus on the speed and efficiency of the fits ... I would like to be able to run
the pRF fits on a full brain without it taking forever." A Fable agent reviewed the fitting
pipeline first (read only, synthetic data; its report and scripts stayed in the session's
outputs folder -- the gist is here). Then his answers (Decisions, "His answers of 2026-12-03"),
two Fable implementers in parallel (the driver; the fitting core), two independent Fable reviews
(no wrong number; real findings in both), two Fable fixers, the main session's wiring and checks.
- **The review** (sandbox, 143 x 192 pixels, 108 frames, single-threaded): the port copied
  MATLAB's structure, one optimizer call per voxel in blocks of 240; the prefit was already one
  batched matrix product (~2 s per scan); > 99 % of the time is the nonlinear fits, of each
  evaluation only ~40 % the stimulus product -- the rest RF exp, filtering, pinv, convolution
  loop, Python plumbing. Per voxel: gaussian nelder-mead-bnd 93 ms, levenberg-marquardt 33 ms ...
  divNorm 1.0 s / 0.7 s. 4 workers with OpenBLAS's default threads ran 10x slower than pinned.
- **tools/prf_bench.py** (new): synthetic fits through the driver's FitPool, a fresh child
  process per configuration (workers; BLAS pinned / default; objective lean / existing; aperture
  full / disc), ms per voxel and the parameter differences between configurations, JSON into
  validation/out/. His first run (08:50, the old code): his Mac is an **M1 Ultra, 20 cores (16
  performance + 4 efficiency), 128 GB, Accelerate**; 98.6 ms/voxel with 1 worker, 18.5 with 8
  (the old cap), 12.1 with 16, 10.9 with 20; BLAS pinned against default within ~5 %; the same
  parameters in every configuration.
- **The worker count** (core/cpus.py new, driver.py, gui.py): default the preference
  pRFNumWorkers, else every usable core (os.process_cpu_count / affinity / os.cpu_count; on
  Linux capped by the cgroup CPU quota; MAX_WORKERS = 8 gone); pRFGUI's port-only row numWorkers
  after restrict (1 to the cores; its help names them; remembered for the session, never saved
  into ~/.mrDefaults.mat; stripped from the params the analysis keeps -- the view's analysis and
  pRF.mat as before, MATLAB reads them as its own; not in pRFFitParamsOnly's dialog nor the
  read-only display); pRF(..., n_workers=) > params.numWorkers > the default; the run says once
  "(pRF) This computer has 20 cores (16 performance, 4 efficiency); fitting with up to N
  processes" before MATLAB's unchanged "running on %i processor(s)".
- **BLAS threads**: each worker sets OPENBLAS / OMP / MKL / VECLIB_MAXIMUM / NUMEXPR thread
  variables in its own environment before numpy loads (`cpus.worker_start`, the executor's
  numpy-free initializer, the target named as a string; a test asserts numpy was not loaded
  yet); the GUI process' environment is never touched; `FitPool(..., blas_threads=0)` leaves
  them. With one worker the fits run in the GUI process with its own BLAS threads (documented
  caveat: 1 against N workers could differ at rounding level where a BLAS result depends on its
  thread count -- OpenBLAS's float64 dot of ~27k elements does; gemv at the fits' sizes not).
- **No barrier per block**: FitPool.submit / collect; _fit_blocks queues block k+1 before
  collecting block k, every side effect in the old order (results, x/y/z reorder, lin_all, NaN
  and "% done" messages, the canonical search); a queued block's first failed task is raised at
  once (as before); Cancel / a dead worker during the read-ahead: processes ended, nothing
  installed; never more than two blocks of time series. Tests compare 1 and 3 workers against a
  transcription of the old loop, messages normalized in place.
- **The lean objective** (analysis/prf/lean.py new; models.py; fit.py `LEAN_OBJECTIVE = True`,
  pRFFit `lean=`; the job's `lean` reaches the workers as a value): each model's formula is now
  written once as pieces on models.Model, run by a generic get_model_response -- **the existing
  path is bit for bit the old code** (28,004 values compared against the source before:
  getModelResidual, the prefit, getModelResponse, whole fits with lean=False, every model,
  precision, matlab, single scan and concatenation with junk frames); the optimizers' objective
  evaluates the same pieces with separable Gaussian RFs, the pixels zero in every frame dropped
  (StimOperator.pruned; to the workers as keep{i}/pmat{i}, written only when they use it), the
  HRF / junk-drop / filtering steps as matrices pushed through the existing functions, a
  closed-form scale / correlation where it provably equals pinv / corr to rounding, else
  getModelResidual (30 in a row: the rest of the fit); per-fit constants cached on the operator
  by an exact fingerprint (struct arrays hashed element by element; an unknown type: no lean
  path). Everything a fit reports for given parameters is computed by getModelResidual as
  before; **a fit's ends may move within the optimizer's tolerance** (docs/differences.md, the
  fitting core's item; the MATLAB reference tests pass). Synthetic, single-threaded: disc
  aperture nelder-mead(-bnd) 2.4-3.5x, LM 2.0-2.4x; full field 1.5-2.2x / 1.2-1.4x; nelder-mead
  ends identical in 78 of 84 fits with the full field, 1 of 84 with the disc (pruned float32 sums
  in another order); LM's never (its finite-difference Jacobian magnifies rounding), within its
  tolerances. The main session's bench (gaussian nelder-mead, 20 voxels): full field 1.9x, 17 of
  20 identical (the other three pure-noise voxels with std ~0), r2 equal to 6 decimals; disc
  2.45x, good and weak voxels within 0.0013 deg.
- **Main session**: the lean wiring (PRFJob.lean, static['lean'], arrays(pruned=...) only for
  workers that use it); test_driver_on_mini_session's count of finite r2 (11 of its 12 voxels
  end 100-260 deg off the screen with either objective, where NaN or finite is rounding: one
  intermediate version gave 5 of the required 6) replaced by "finite within [0, 1], or NaN at a
  fit > 30 deg off" (test_prf_reference.py's _far rule); sandbox_tests.sh parts prf1 / prf2.
- Suite: **3753 passed, 35 skipped** (prf1 26 -- both MATLAB references compared --, prf2 238 +
  1 skipped); the prf tests take 121 s against 165 s (the reference fits use the lean objective).
  A Fable agent once ran `git status` (only git's stat cache in .git/index refreshed) and one
  fixer's `rm -rf` of its own scratch hit the shared TMPDIR's tmp.* folders (no harm found).

## What session 12 part 8 did (2026-12-02, evening): his re-runs checked; pRF (v2) validated

He re-ran prffit_check (15:26-15:36, 9.7 min) and prf_check (16:04, 5.2 min), updated the
manifest (its entries are in this commit) and ran the reference tests with --junitxml and the
read-only GUI tests (17:02-17:04).
- **prf_check: complete, and every prf test passes on his Mac** (and here): the warm-up redraw
  went through this time, and **MATLAB's mgl 3 redraws of all four wedge and ring runs (stim04-07)
  equal the port's 'metal' renderer bit for bit** (0 of 3,483,648 pixels each); the stim cells,
  pRFGUI's dialogs, pRF on both groups, pRFPlot's figure and getVoxelRestriction agree.
- **prffit_check: complete** (13 voxels on Raw scan 1 and 13 on the concatenation with three
  algorithms, every fit converged; the seven rfTypes on five voxels; pRF_DoG_CSS.m directly; the
  probe equal to the original pRFFit). On his Mac 12 of 15 tests passed; the three failures were
  the tests', fixed: (1) **test_residual** (his Mac only) and (2) **test_raw_scan's residual at the
  start of [67 28 31]** (both platforms): -corr with a scaled model that scaleAndOffset made
  constant -- slope 0: a model orthogonal to the series (the synthetic third parameters), or one
  so small that pinv drops it (an RF of 0.36 deg off the stimulus) -- is 0/0 up to rounding: NaN
  where the constant's mean comes out exact, ~1e-17 where not (MATLAB 1.9e-17 and 5.9e-18; numpy
  2.2 8e-18; the Mac's numpy 2.5 NaN): `ROUNDING_CORR`, `_constant`; (3) **test_rf_types'
  divNorm fit of [68 19 16]** (MATLAB's dispatch of 'gaussian-DoG-CSS'): the ends agree in -corr
  to 2e-6 and the objective rises by at most 2e-6 between them, but the finite-difference Hessian
  at MATLAB's end (an eigenvalue of 3.7e5 the objective along dp does not show) put them 0.05
  apart in its quadratic form against 0.0012 allowed: where the quadratic model fails, the ends
  must lie in one basin (`_segment_rise` <= KAPPA*TolFun). With MRPY_SLOW_TESTS=1 (every voxel)
  one more case: LM from that degenerate start -- MATLAB's single-precision Jacobian (noise) took
  it to the bounds' corner, the port's (exactly 0) stays; r2 0 both: compared by r2 there.
- **The example session's mrLastView.mat was rewritten by mrPyTools at 17:10:46** (Open items
  000): 17 failures and 9 errors in the sandbox suite come from it, none from the code. Five
  commands in this file had `--read-only` wrapped onto their next line -- all put on one line
  (in code blocks), as "Commands for the user" asks.
- Suite (with the rewritten mrLastView.mat): 3675 passed, 35 skipped, 17 failed, 9 errors.
- Later that night: he had opened the GUI on the real session without --read-only (his words) and
  restored MATLAB's mrLastView.mat from his backup (21:13); his confirmation run (21:13): 14 of 15, the
  prefit correlations of a divNorm voxel 4e-5 from MATLAB's at one of 196 grid points, over
  PREFIT_R_ATOL 2e-5 -- a value set from the sandbox's OpenBLAS alone (within 2.6e-6) --: now
  1e-4, the model time courses' 1e-4 carried to the correlation. Suite: **3701 passed, 35
  skipped**, every one of the 26 reference files comparing. His next run (21:50): the divNorm
  fit of [60 26 15] -- MATLAB's and the Mac's both stopped by fminsearch's evaluation limit
  (exitflag 0), at -0.93841 and -0.93199 -- now compared by the improvement on the start
  alone (`_budget_stop`).

## What session 12 part 7 did (2026-12-02, afternoon): his runs checked

He ran the GUI tests (the whole file), interp_check, prffit_check and prf_check (12:45-12:58) and
`reference_manifest.py --update` (its new entries are in this commit); he pasted no output, so
the failures were read from his `.pytest_cache/v/cache/lastfailed` and the references.
- **interp_check part F2f: every probe agrees**: the Inf rules inferred from F2e are MATLAB's
  (test_f2f_the_inf_rules_inferred_from_f2e passes; docs and render/interpn.py say "confirmed").
- **GUI tests: all pass but one**, test_read_only_window_refuses_its_own_writing_items_and_makeflat:
  its literal list of titles was not in Python's sort order ('Save ROIs' sorts before 'Save all
  ...'); the test sorts both sides now.
- **prffit_check: part A complete (passing); part B lost**: every pRFFit call stopped with
  'Unrecognized field name "verbose"': pRFFit.m's serial prefit loop calls `disppercent(i/n)`
  without starting one unless verbose is 1 (line 177), and in a fresh MATLAB session the global
  gDisppercent has no field verbose (inside mrLoadRet an earlier call always started one, so users
  never see it). Both scripts start one disppercent first now (`startDisppercent`, recording which
  disppercent ran); docs/differences.md has a row (the port keeps no such global).
- **prf_check: parts B-E complete; part A partly**: the stim cells stopped the same way. The
  redraws: run 1 (stim04) stopped -- the session's first mgl window grabbed frames of another
  size (`stim.im(1:w,1:h,i) = im'`) --; runs 2-4 (stim05-07) **equal the port's 'metal' renderer
  bit for bit** (0 of 3,483,648 pixels differ; stim05's wedges are mgl 3's strip-polygon caps:
  82,614 pixels set where the saved images have 379,176); the bar runs stop as expected (no
  backgroundType). prf_check now draws scan 1 once before the runs (thrown away), tries a redraw
  that stopped for another reason once more (`redrawFirstError` kept), ends the frame grab and
  closes mgl after an error, and records the distinct lines a redraw printed (mglFrameGrab prints
  each frame's size) -- through a helper that returns the error rather than throwing it, since
  evalc drops what it captured when its expression throws.
- **Test fixes (no MATLAB re-run needed for them)**: test_prf_plot_figure read MATLAB's two-line
  title (a cell) as "[['...']]" and compared the port's own fit's title to two decimals: the cell's
  lines are joined now, and the port's own fit is compared to the fits' tolerance (polarAngle's in
  degrees; x, y with eccentricity's and the angle's), while the title and model line drawn with
  MATLAB's parameters stay exact (the line to 1e-4 of its scale). test_driver_against_matlab[Raw]
  failed in the sandbox only (his Mac passed it): **all six of prf_check's voxels fit 130-195 deg
  off the screen with the default, unbounded nelder-mead -- MATLAB's fits too** --, where the
  objective is flat; the sandbox's fit of [65 25 14] stopped at 189 deg (MATLAB's at 185), where
  the model's singular value in scaleAndOffset's [model ones] is under pinv's tolerance (1.62e-13
  < 2.98e-13; MATLAB's end 2.998e-13, 0.5 % above), so r2 came out NaN at the same -corr
  (-0.91106). The test now applies test_prf_fit_reference.py's rule (`_far`: both ends > 30 deg
  from the centre -- parameters free, r2's NaN may differ; r compared). A Fable reviewer checked
  the script and test changes; its three points were taken.
- **Not explained yet: test_residual failed on his Mac** (prffit part A). Here it passes with
  every value far inside its tolerances (rfModel at 0.018 of it), also with DeprecationWarnings
  as errors; PyPI is blocked in the sandbox, so numpy 2.5 cannot be tried. His traceback is needed
  (Open items 00.2 (ii)). test_mrprint_reference::test_print_figures_are_matlabs, the first entry
  of his cache, is probably an old one (it passes here); the same run checks it.
- Suite: 3692 passed, 39 skipped, 5 failed -- the five tests of MATLAB parts lost to the
  disppercent / mgl problems (test_rf_types, test_concatenation_hdr_and_css, test_redraw_against_matlab,
  test_stim_cell x 2); they need prffit_check and prf_check run again.

## What session 12 part 6 did (2026-12-02): his six decisions, implemented, reviewed, fixed

The conversation of part 5 was rewound by an accidental 'go back' (the work on disk stayed:
commit 1e00a6b); the five open questions were asked again and answered, then a sixth arose (the
DoG-CSS power). Answers and the main-session calls open to his veto: "Decisions agreed with the
user", "His six answers of 2026-12-02". Three Fable implementers in parallel (DoG-CSS; read-only;
spline+Inf), three independent Fable reviews (none found a wrong number in a finished result;
each found real gaps: the DoG-CSS power's NaN failures, Continue reading the view while the merge
joins the file, MATLAB_LM_SINGLE never reaching the workers; the guard's string-only path match
and a few writers outside it; the series' reach rule mixing spline and linear within one scan,
matlab=True's series never checked for Inf), three fixers, then the main session: lsqnonlin's
quad1d sign(0) (a crash in MATLAB too, reached by DoG-CSS levenberg-marquardt fits;
`optim.MATLAB_QUAD1D`), Average and Concatenate decided once per scan, two script-only guards
(mrInit's move of mrSession.mat, the scan Transforms). Suite: 3674 passed, 62 skipped.
- **pRF**: analysis/prf/models.py (DOG_CSS_MODEL "pRF_DoG_CSS", DOG_CSS_LITERAL_POWER, the model
  inferred from analyses), fit.py (`model=`, `literal_power=`, `double=`), driver.py (per-scan
  models, Continue's rules, the workers get model, power and precision as values), merge.py
  (ModelMismatch), plot/prfplot.py, edit/filesave.py (MergeRefused), optim.py (quad1d);
  validation/prffit_check.m part B `dogCss` (MATLAB's pRF_DoG_CSS.m called directly on Raw scan 1).
- **Read-only**: core/mlr.py `mlr.read_only` + `check_writable`, plugins/registry.py
  `writes_session` (a value or a rule of the view), gui/mainwindow.py (`_run_registered`,
  `_session_command`), io/writeguard.py (path match by string, NFC/casefold, and the session
  folder's device+inode against the target's ancestors), guards in every session and generic
  writer, tests/test_read_only.py, tests/test_gui.py (writable synthetic fixtures where tests save;
  loops over every refused item; the conftest fixture resetting the flag).
- **Spline + Inf**: render/interpn.py (non-finite fallback, `series_fallback`, matlab=True's
  series checked for Inf, the kept sites' range), analysis/registration.py
  (`warp_series_method`), motioncomp.py, applymotioncomp.py, average.py, concat.py; complex
  'linear' keeps the other part beside an Inf; validation/interp_check.m part F2f (scriptVersion 3).

## What session 12 part 5 did (2026-12-01 evening to 12-02): the pRFv2 port; his re-runs

**pRF (v2)** -- his words: "I don't want to port the main pRF analysis. Instead, I want to port
version 2, which is currently a plugin" (gru/plugins/pRFv2, ~6100 MATLAB lines). His answers:
scope "Core + Levenberg-Marquardt" (no cluster splitting: pRFSplit, pRFRunSplits, pRFController,
mlrRunPRF, machines/, pRFMergeSplits); stimulus images both read (a stimfile's saved
pRFStimImage) and drawn in numpy (mglRetinotopy's wedges / rings / bars, no mgl); validation on
his 7T retinotopy session (read only: Raw 1-8
mglRetinotopy runs whose stimfiles hold MATLAB's pRFStimImage, Raw 9-10 an MT localizer,
Concatenation 1 = Raw 1-8; tests: fixture `prf_session_dir`, env MRPY_TEST_PRF_SESSION, watched by
the data guard); "exact model, derived tolerance" for the fits. Main session: the skeleton
(src/mrpytools/analysis/prf/__init__.py with the interface), then two Fable implementers (F: fit.py,
models.py, hrf.py, optim.py; S: stimulus.py, driver.py, merge.py, gui.py, plot/prfplot.py,
plugins/pRFv2.py), two Fable reviews (real problems both: the constraint dialog opened from the
compute thread, --read-only still saving, the driver part of prf_check.m reading pRF's view as
its params, Cancel ignored during the prefit, a per-process double-precision stimulus cache), two
fixers (three contracts between them: fit.prepare_fit_constraints run in prepare,
pRFFit(concatInfoIsOwn=True), models.prepare_stim / StimOperator.arrays for memory-mapped
workers). Analysis > "pRF Analysis (v2)" after Correlation Analysis (the plugin loads from his
selectedPlugins); the fits in a 'spawn' ProcessPoolExecutor (results identical for any number of
workers; preference pRFNumWorkers, default the CPU count up to 8; Cancel kills the pool, installs
nothing; a dead worker ends the run with an error); interrogators pRFPlot and pRFFit. Sandbox
speed: prefit 1.7 s (Raw scan) / 6.7 s (concatenation), 0.24-0.55 s per voxel. **Not run on the
Mac or in MATLAB yet** (Open items 00).
- Findings (docs/differences.md "pRF analysis (v2)"): MATLAB's 'levenberg-marquardt' runs
  lsqnonlin's default trust-region-reflective (no 'Algorithm' option); in single precision (the
  saved stimulus is single) its finite-difference Jacobian is mostly rounding noise (196-570 %
  column errors) so its fits stop early (r2 0.801 vs 0.810 on his concatenation voxel) -- the port
  computes that algorithm's model in double by default (`MATLAB_LM_SINGLE` reproduces); MATLAB's
  'gaussian-DoG-CSS' runs the divNorm model (the dispatch's catch-all; kept, `DOG_CSS_MODEL`);
  gaussian-hdr on a concatenation errors in MATLAB from run 2 on (fixed); the interrogator reused
  its prefit across scans and groups (fixed); the 'crossval' checkbox is used only by MATLAB's
  cluster runner, so MATLAB's local pRF ignores it (kept, with a warning); the saved stimulus
  images were drawn by the old OpenGL mgl (60-gon disk, mgl's default 0.148732 deg/pixel): the
  numpy drawing matches them to 99.96-99.99 % of pixels (the rest single rows of pixels whose
  centres sit on an edge); --read-only refuses pRF before any dialog (then corAnal and GLM still
  saved in a read-only window; since session 12 part 6 every writing command refuses there).
- **His re-runs of 2026-12-01 21:06-21:12** (interp_check, combinebase_check, mralignfile_check,
  each with the cases added that afternoon): combinebase 7 of 7 at once; mralignfile 81 of 82 --
  R2025b's str2double reads C hexadecimal floating point ('0x1.8' is 1.5, '0x1p3' is 8; mlab
  str2double now as strtod), then 82 of 82; interp 10 of 11 -- part F's probes: after dropped
  slices the valid range is the kept sites' (beyond: the extrap value), one Inf in the data makes
  every MATLAB spline value NaN, an infinite coordinate along a dimension of fewer than 4 samples
  gives NaN (the cubic coefficient an exact 0) -- all three implemented for `matlab=True`
  (render/interpn.py), then 11 of 11. The manifest records the three new files. Answered
  2026-12-02 (part 6): a spline of data with Inf falls back to linear as NaN does. (Correction:
  before that an array's default already gave MATLAB's NaN everywhere; only a series read frame by
  frame evaluated the spline through the Inf.)
- Suite (13 sandbox parts now: `prf` = tests/test_prf*.py, left out of n-p): 3547 passed, 60
  skipped (25 the two pRF references not made yet).

## What session 12 part 4 did (2026-12-01, afternoon): his interp_check and combinebase_check

He ran the two MATLAB scripts of session 12 part 1 (15:38, 15:39). interp: 2 of 9 tests agreed,
combinebase: 3 of 3 failed at their first comparison. Two Fable fixers; every recorded case now
agrees (interp 9 tests, combinebase 4; the probes added for what is still inferred skip until the
re-runs); the whole suite: 3363 passed, 41 skipped, every one of the 24 reference files comparing.

- **Interpolation** (render/interpn.py, imgproc.py, analysis/registration.py): a NaN query
  coordinate gives NaN even with an extrapolation value (+-Inf counts as outside); the
  'nearest' / 'linear' paths follow the same NaN rule (bit-identical on finite queries).
  MATLAB's 'cubic' has no zero-weight skipping -- a NaN sample makes the nodes around it NaN (the
  halo) -- **the port keeps the skip by default** (as for warpAffine3's linear, session 11 part
  3; `matlab=True` / `render.interpn.MATLAB_CUBIC_NAN = True` reproduce MATLAB: his question).
  MATLAB's 'spline' with NaN data works as spline.m with vector values: the last dimension first,
  **every z-slice holding any NaN dropped for every line**, the spline through the remaining
  slices (finite everywhere, nodes in a dropped slice no longer the data; "All data points with
  NaN in their value will be ignored."; fewer than two slices left: "There should be at least two
  data points.") -- reproduced as MATLAB's; on the example's Averages corAnal amp/ph (51 NaN
  voxels in slices 1-33 and 54) any spline resampling extrapolates slices 1-33 from 34-53
  (median relative error 1e4), in MATLAB too: **his question** whether to fix that by default.
  'cubic' on a dimension of 2 samples is linear in every dimension (MATLAB); warpAffine3 'nearest'
  with a border rounds the unshifted coordinate (four voxels differed). New part F of
  interp_check probes the rest.
- **Combine/Transform baseSpace** (edit/combinebase.py): the forward resampling and both exports
  agree with MATLAB (header, values, clip, range, mrSession.mat, files); **every baseSpace run
  without export fails in R2025b** (combineTransformOverlays.m:443, sub2ind refuses the NaN
  subscripts: "Out of range subscript.") -- the port's put-back is a crash fix; new part B2 records
  MATLAB's put-back through a stand-in sub2ind. Port fix: the exported base's sidecar is saved
  before clip [0 1] / rotate 0, as MATLAB's (its .mat keeps loadAnat's clip and rotate 90). The
  docs' "empty scan: MATLAB makes an all-NaN array" was wrong (MATLAB fails; A2 probes it).
- **His three answers, implemented the same afternoon** ("Decisions agreed with the user"): the
  spline-with-NaN fallback to linear in every path (interp3 / interp2 / interpn / Gridded /
  interp3_prepare, warpAffine3 -- its own 'linear', myCinterp3's with the edge move --,
  warpAffineInterp3 dense and frame by frame, Apply MotionComp Transforms: one Fable agent;
  tests/test_interp_spline_nan.py), the warning once a minute (Claude), MATLAB's imagesc limits
  in every image window (Claude; tests/test_figure.py). Suite: 3385 passed, 41 skipped.

## What session 12 part 3 did (2026-12-01, late morning): his MATLAB runs of mrAlign

He ran the 27 GUI tests (all pass) and the three mrAlign MATLAB scripts. Of 141 comparisons 119
agreed; the 22 differences were MATLAB behaviours the port had guessed, test reading errors and two
check-script cases; all fixed (Claude for the computations, two Fable fixers for the file menus and
the display). After his restore of the anatomy (below) the whole suite passed -- 3346 passed, 48
skipped; mralign 19 of 19 (the slow fine run skips), mralignfile 80 (2 skip until its re-run),
mraligndisplay 41 -- and the three reference files were recorded in the manifest; committed:

- **R2025b's hist builds its edges as linspace does**, `miny + ((0:n)*(maxy-miny))/n`, not
  `miny + binwidth*(0:n)`: the clipRange of the three test images is MATLAB's bit for bit only so
  (one was an ulp off). mlab.hist / mlab.hist_edges and align/numerics.py's chunked hist changed;
  every user (isbase's base clip, Display EPI, mlrVol, roiHistogram, hist2) -- the spikes and
  mlrvol references still pass; the rest of the references are to be re-run on the restored
  anatomy. fminsearch's 'iter' header is R2025b's ("f(x)", not "min f(x)").
- File menus (fixer): str2double reads hex ('0x10' = 16); a singular sform does not crash MATLAB's
  load (it warns "Matrix is singular to working precision." twice, the permutation matrix
  identity) -- the port prints the same; R2025b's exist([]) returns 0: Cancel in Save Alignment to
  File(s) warns "File  not found." as MATLAB does, Cancel in Import Alignment returns quietly;
  initializeFromSform has no menu item in the .fig (only the Advanced menu's button): the script
  now presses that button (re-run needed); a typed complex number crashes MATLAB's redraw ("Input
  coordinates must be real.") -- the port's real part is a crash fix.
- Display (fixer): the seven Talairach runs agree with MATLAB at every step (the test now joins the
  two-line titles); the dialog's close button does nothing in MATLAB (kept as Cancel here:
  docs/differences.md); closing a view does not end MATLAB's tool (as here); MATLAB's dialog holds
  6 decimals; Check Alignment's background is R2025b's 0.96 grey (not the .fig's 0.70); a constant
  slice is drawn mid-grey (imagesc's [c-1 c+1]: plot/figure.py auto_clim, used by Check Alignment
  and the Joint Histogram -- other windows keep the old rule: **his call** whether that becomes the
  default for every image window).
- **Data incident (Claude's fault)**: the click-through's copy command, a two-wildcard `cp` that
  HANDOFF printed split after its first wildcard, ran as `cp anat01_mr_0050.mat anat01_mr_0050.nii`
  at 11:03 and overwrote the example session's Anatomy/anat01_mr_0050.nii (the .nii became the
  648-byte .mat; nothing else changed; the MATLAB references were made before). He restored it from
  his backup the same day (the one-line command, and the original's size, date and checksum:
  HANDOFF.local.md, "Backups"); verified: header 320 x 320 x 224, 0.7 mm, int16,
  codes 1, values 0 to 4028, and the phase1 / phase2 / export / anatomy / render3d / mrprint /
  multibase references -- all made from the original -- compare again. The rule that prevents it
  now: "Commands for the user" in "How we work".

## What session 12 part 2 did (2026-11-30 night to 12-01 morning): the full port of mrAlign

The user, going to sleep: "While I am asleep, could you create a full port of mrAlign? Again,
please use Fable agents." Done without questions to him (he was asleep): every decision below is
a main-session or agent call **open to his veto**. Plan: a shared skeleton written by the main
session (src/mrpytools/align/__init__.py, state.py: MATLAB's `global ALIGN` + the controls of
mrAlignGUI.fig as `AlignState` / `AlignGui`, the .fig's menu table MENU_TAGS), then wave 1 -- three
Fable implementers on disjoint Qt-free modules --, wave 2 -- the Qt window (one Fable implementer)
while three Fable reviews read wave 1 --, three fixers, a review of the window, its fixer. Every
review found real problems, none a wrong number (see below). ~6100 + ~3000 lines of code, 365 new
Qt-free tests (sandbox part `al`) and 27 GUI tests (tests/test_gui_align.py, only on the Mac).
**Nothing of it has run on the Mac or in MATLAB yet** (Open items 0).

- **The program**: `python -m mrpytools.align [--read-only] [destination] [source]`, also
  `mrpytools align ...` -- a program of its own as in MATLAB (mrLoadRet has no menu item for it);
  the optional files load as File > Load Destination / Load Source would (an extension:
  MATLAB's mrAlign takes no argument); `--read-only` refuses every command that writes, before
  its dialogs. The window (gui/alignwindow.py) is a replica of mrAlignGUI.fig: the image on top
  (gray destination slice, hot source over it, 'axis image'), the radio buttons, Slice and Alpha
  sliders (MATLAB's step semantics), Transpose / Flip / Overlay, the Translation and Rotation
  fields with < > (Shift-click 10, Cmd-click 0.1), every menu of the .fig with its labels (also
  MATLAB's 'Set Talairach Tranform'). File > Quit saves the window position (figloc.mrAlignGUI, in
  MATLAB's characters, so the shared ~/.mrDefaults.mat stays MATLAB's), the close button saves
  nothing (MATLAB's closereq).
- **Computations** (align/numerics.py, compute.py; mlab.fminsearch): computeAlignment as a
  resumable `AlignmentRun` (worker thread, MATLAB's questions asked in the GUI thread, Stop from
  the menu, the Advanced menu or the wait bar), intensityContrastCorrection with an exact
  transcription of MATLAB's fminsearch (Rosenbrock: MATLAB's documented 85 iterations / 159
  evaluations), mrReduceVolume / convXYZsep, interpVolume (in slabs: the real 320x320x224 source),
  estMotion3's mask (analysis/registration.py est_motion3, bit-identical to before for motion
  compensation; the phase flag kept the imaginary part only since this session -- a port bug),
  checkAlignment, the mosaic, hist2, mutualInformation, clipRange. On the real pair (the example
  session's anat01_mr_0050.nii onto the example subject's `*_mprage_pp.img`), in the sandbox: coarse 3.7 s
  (6 iterations), fine 8-14 s per iteration (not converged after 8; within ~0.25 mm of the stored
  alignment).
- **Menus** (align/manual.py, fileops.py, session_export.py): all of File (loads with the base
  .mat, the 4-D frame dialog; Save Alignment, to File(s), Resampled Source / Destination; Import /
  Export incl. mrAlign-4.2, mrLoadRet-3.1 and FLIRT; Set Base Coordinate Frame; Write Tif; Quit),
  Edit > Preferences, Manual Alignment, Compute Alignment (incl. the crop selector of
  plot/cropregion.py and the modeless Advanced Alignment Menu), Export to mrLoadRet-4.5
  (saveSform: every scan header of the chosen groups, mrSession.mat, the bases to remove from
  mrLastView.mat -- removed byte for byte, the kept bases' graphics handles untouched) and Export
  Talairach to mrLR4.5 (exportTal2mrLR). **Fixed by default** (`matlab=True` reproduces): header
  writes change only the sform bytes and code (MATLAB rebuilds the whole header: resets
  scl_slope/scl_inter -- a scaled int16 file then reads other values -- and clears descrip, cal,
  intent, slice fields); a destination without a .mat no longer inherits the previous
  destination's vol2mag / vol2tal / talInfo (MATLAB then writes the wrong volume's Talairach
  transform); a cancelled 4-D dialog no longer leaves the new path with the old header; the
  identity's 'Flip X'; compose; the 'mrLoadRet is open on session X? Ok to close and open on X'
  question MATLAB asks after every file-dialog pick (a trailing-separator comparison; asked here
  only when this process really has another session open). Crashes fixed: paths with blanks
  (eval save), Cancel in imports, myErrorDlg undefined, Save Resampled Destination's byteswritten,
  exportTal2mrLR's any(...) and empty vol2tal, the Joint Histogram (regInplanes does not exist in
  mrTools: the menu item always fails in MATLAB). Safety: every header backed up and restored when
  a later write fails; mrSession.mat through the session guard, re-read after the dialogs; the
  base .mat pre-checked; nothing written in read-only mode.
- **Image, Talairach, Check Alignment** (align/display.py, talairach.py, checkfig.py):
  refreshAlignDisplay bit for bit (the 1e-7 rounding, NaN shows white as in MATLAB; 4-8 ms per
  redraw); talairach.m as three view windows + the modeless 'Set Talairach Points' dialog (fixed:
  talairach.m:152 `pos(3)=currentPos(2)` -- the axial view followed currentY --, the vol2tal-
  initialised points as columns (OK failed), a click outside the image, the 4-D Cancel; the
  dialog's close button = Cancel); Set Talairach Tranform saves the destination's base .mat
  (refused when the destination changed while the tool was open -- MATLAB saves the old points
  into the new volume's .mat); Check Alignment's window (three images, slider, the three recompute
  buttons -- disabled during a run --, OK); the joint histogram window closes at a key press.
- **Validation**: three MATLAB check scripts, suites `mralign` (numerics + the real pair, read
  only, coarse and fine runs with estMotion3 / intensityContrastCorrection shadowed by recorders:
  10-20 min), `mralignfile` (~75 callback cases on files and a session it makes in tempname), and
  `mraligndisplay` (refreshAlignDisplay states, the Talairach tool driven by timers, Check
  Alignment's figure) -- README "mrAlign validation against MATLAB"; their 142 Python tests skip
  until the files exist. The real-pair comparisons feed MATLAB's recorded fminsearch fits into the
  port's corrections (two-ulp changes in a fit move the coarse result by up to 4e-4 voxel, a
  1e-4 fit offset by up to 0.09 voxel: derived on the real pair), then compare every iteration's
  M (1e-6) and the result (1e-3 voxel).
- **Main-session and agent calls open to his veto** (docs/differences.md "mrAlign"): the program
  and its two optional file arguments; `--read-only`; the session question asked only when real
  (`matlab=True` keeps MATLAB's); the header-only writes; a fresh base per destination; the
  Talairach guard and its cancel when another destination loads; the crop selector's guard (a
  crop drawn on a source that was replaced is not set); Check Alignment's recompute buttons
  disabled during a run (also loads, imports, saves of the alignment, Manual Alignment); the run's
  questions wait while a modal dialog is open; the Joint Histogram uses the alignment shown
  (guiXform*xform; `matlab_xform=True`: ALIGN.xform as MATLAB's -- which crashes anyway); a typed
  complex number uses its real part (to be confirmed by mralignfile_check); MATLAB's character size
  assumed 5 x 13 pixels for the figloc (`MATLAB_CHAR_SIZE` in align/runner.py: **measure it**, README
  gives the commands); a window at its minimum width saves the width it opened with; the
  Talairach views and Check Alignment have the graph windows' File menu (MATLAB: none).

## What session 12 did (2026-11-30, night): the dialog gaps, round 2

The user said "continue" and agreed the Fable loop again; with no item named, the recommended one
(Development candidates 1) was done. Three Fable implementers on disjoint files, three independent
Fable reviews (none found a number or data error; real gaps found and fixed: the combine export's
rollback, a same-name overlay silently replaced, an overwritten anatomy file not restorable,
corticalDepthBins=1 crash, weak tests, a check script without a mrErrorDlg stand-in), three fixers.
Whole suite in the sandbox: 2826 passed, 21+ skipped (all eleven parts, with the three data folders
and ~/proj connected). **Nothing of it has run on the Mac or in MATLAB yet.**

- **'cubic' and 'spline' interpolation** (render/interpn.py new: Keys cubic convolution a=-0.5,
  not-a-knot tensor spline, lazy time axis; render/imgproc.py interp2/interp3; analysis/
  registration.py warp_affine3 / warp_affine_interp3 with the B border; applymotioncomp via an
  adapter; render/basespace.py, plot/mlrvol.py, io/mlrimage.py; slice_time_correct reads lazily).
  Enables Motion Compensation, Average, Concatenate, Apply MotionComp Transforms, Export,
  importOverlay and mlrVol with those methods. **UNVERIFIED against MATLAB**: the cubic edge rule
  (3f1-3f2+f3), the zero-weight/NaN rule, NaN/Inf queries, grids of 2-3 samples, 4-D nearest ties --
  `validation/interp_check.m` records them (suite `interp`, README); the reviewer thinks the spline's
  zero-weight skip (a NaN on a line should give NaN at a node) is probably wrong (65%): flip
  `interpn.py` ~l.235 for spline if MATLAB's reference says so. 1-D 'cubic' (pchip in MATLAB) is
  refused. sliceTimeCorrect's output is still written from an array (float32), not frame by frame.
- **Average Time Series figure and Motion Compensation dialogs** (analysis/averagegui.py,
  motioncompgui.py, plot/cropregion.py, gui/mcdialogs.py): averageTSeriesGUI as a modal figure;
  motionCompGUImrParams' per-scan rows and the 'Set crop region' picker (selectCropRegion's click
  sequence, a FigureSpec). **motionCompGUI.m itself cannot start in current mrTools**
  (params.correctIntensityContrast, motionCompGUI.m:156): Slice Time Correction (only) shows the
  Full Motion Comp dialog instead (a crash fix, differences.md). Crop volume from the compensated
  group (MATLAB: group 1).
- **Combine/Transform Overlays baseSpace, baseSpaceInterp, exportToNewGroup** (edit/combinebase.py
  new, edit/combine.py): flat bases only; the forward resample, MATLAB's 'METHOD 2' put-back, the
  export to a new one-scan group (checks first, full rollback incl. anatomy backups); fixes by
  default with `matlab=True`: the current scan's base2scan used for all scans, the off-patch test on
  transformed coordinates, '.img.img'; refuses a same-name overlay in an existing group; a group of
  more than one scan refuses (MATLAB writes then installs nothing). `validation/combinebase_check.m`
  (suite `combinebase`; its export part runs on a temp copy).
- **New Mac-side items** (add to Open items 1): run `interp_check` and `combinebase_check` in
  MATLAB (README commands), run the GUI tests (`python -m pytest -m gui tests/test_gui.py -rs`), and
  the click-through (since session 12 part 6 a --read-only window refuses Average and Motion
  Compensation before their dialogs: do these two in a copy of the example session, ending with Cancel): Analysis > Average Time Series (figure: `<` `>` Copy, shift, reverse; Return
  keeps it open); Analysis > Motion Compensation > Full Motion Comp (per-scan rows; tick
  gradIntensityCorrection, 'Set crop region': first slice, last slice, an image, two corners,
  Confirm; compare the crop numbers with MATLAB's selectCropRegion on a volume whose smallest
  dimension is not the third); Overlays > Combine/Transform Overlays on the left flat with baseSpace
  (and exportToNewGroup in a COPY of the example session: the group `<flat>Volume`).

## What session 11 did (2026-11-29): every remaining menu item

After the GLM_v2 port passed against his MATLAB, the user asked to go through each menu item and
port what was left, naming ROI > Convert cortical depth as a big one; he chose all four groups at
once, in order ("Decisions agreed with the user"). Commits e267013, 761223e, cb3681e, 313043f,
f603109 and this HANDOFF (before them e6a0ad0 recorded glmv2tools_check's reference). Three waves,
each two Fable implementers on disjoint files, two independent Fable reviews and two fixers (18
agents); every review found real problems, among them data-safety bugs (a second window's view
kept a deleted scan's analysis data; Edit Stimfile's Save left stale traces; mlrVol's Save could
empty the shown file through a case variant of its name; Paste sform onto a code-0 base reset its
voxel size). No item of mrLoadRet's menus (with GLM_v2 and mlrAnatomy) is a placeholder any more.
Nothing of it has run on the Mac yet: the GUI tests, the five MATLAB check scripts and the
click-through are Open items 1 and "MATLAB-side validation".

- **ROI menu** (roi/convert.py, roi/groups.py): ROI > Convert > Convert cortical depth
  (convertROICorticalDepth: Project through depth / Restrict to reference depth, its two dialogs,
  scripts with params), Convert coordinates (convertROI), ROI > Show > Set Group (its buttons and
  filters run their callbacks through `mlr.ui.params_set`). Fixed by default: Restrict removes
  only the voxels the base shows -- each pixel's inner-to-outer segment followed exactly -- where
  MATLAB removes every ROI voxel and adds back the reference depth, against its own help (his
  question); a surface's swapped coordMap dims (the example subject's voxels with y > 176 were dropped); Undo
  after Project with excludeOtherVoxels; crashes.
- **File and Edit items**: File > Base anatomy > Use current scan and Export surface (mlrExportOFF's
  .obj / .stl: edit/baseanatomy.py, io/surfexport.py); File > ROI > Load from volume directory and
  Import (old mrLoadRet ROIs: roi/importold.py) -- File > ROI > Load now runs loadROI's logic too;
  Edit > Scan > Dicom Info with viewGet dicom / dicomName / tr / 3d and readdicomheader
  (edit/dicominfo.py, io/dicomheader.py); GLM_v2's Edit > Base Anatomy > Transforms > Copy / Paste
  sform; the four Transforms dialogs editable as MATLAB's (edit/transforms.py; they were
  read-only). Fixed by default: positive voxel sizes after viewSet sform (LAPACK's QR signs give
  MATLAB negative ones that break xformROIcoords: `MATLAB_PIXDIM_SIGNS`); the voxel size follows a
  new sform only when its code is 1 or 3; Dicom Info's numbers as num2str writes them (MATLAB's
  '%g' cuts a serial number to 1.23457e+06); readdicomheader's lost last digit and crashes.
- **File > Print...** (plot/mrprint.py, render/imgproc.py): mrPrint's dialog and 'Print figure' as
  a FigureSpec -- the image masked and upsampled, smoothed ROI outlines (the Image Processing
  Toolbox steps in numpy), ROI lines, boxed labels, colour bar, title; surfaces through a small
  numpy rasteriser. Every graph window gained a File menu: Save As... (PDF / SVG as vectors, PNG /
  TIFF / JPEG), Print... (Qt's print dialog), Close Window, Quit. Fixed by default: ROI labels on
  the wrong outlines, the colour bar's labels, a flat made NaN by upsampling, whichROIisMask;
  upSample's edges are those his Apple-Silicon MATLAB computes (upConv.m reflects; `edges='zero'`
  gives the compiled upConv's).
- **Window > New Window** (core/windows.py, gui/mainwindow.py, gui/dialogs.py, gui/app.py): another
  window and view on the session; one QtUI routes each view's calls to its window; a busy window
  (a command waiting half-way in a nested event loop) stops Quit, its own close and the other
  windows' session commands; one analysis at a time; after Delete Scan the other views' d and
  current scan follow (`MATLAB_OTHER_VIEWS` reproduces MATLAB's stale ones); the application's
  Quit event runs File > Quit once. A window's close button closes only that window, where
  MATLAB's closes all of them (kept: his answer (a), 2026-11-30).
- **Edit > Scan > Edit Stimfile** (plot/editstimfile.py, plot/editstimfile_car.py, io/varian.py,
  io/matsplice.py): mgl's editStimfile -- the volume and segment traces, RIKEN physiology rows,
  volnum, Delete volume, Export, Save. Save asks (No preselected), keeps the original as a hard-link
  backup, and writes only events and volnum (and the traces and tick times made again, when the
  file holds them) with every other byte of the file kept -- MATLAB writes its whole made struct,
  stray time tail included, and a second Save within a second loses the original.
- **Edit > Scan > View in mlrVol** (plot/mlrvol.py, io/mlrimage.py): mlrVol's three views,
  coordinate fields (image, Talairach, canonical magnet, qform), frames read one at a time (MATLAB
  loads 2.4 GB for the example's Averages scan), the Controls (clip, swap / flip, shift, rotate,
  crop, header display and edit), the two-volume alignment mode (API only). Save refuses any file
  an open display reads (compared by inode) and moves a complete file into place. Fixed by
  default: the canonical magnet coordinates (MATLAB applies the canonical's vol2mag to this image),
  the extra spaces after a transformation, the header's rotation centre, the crop's sform, Swap /
  Flip's lost first press, shiftY / shiftZ.
- **Shared pieces**: modeless dialogs keep Return in their text fields and ignore Esc, as
  MATLAB's (no key handler); in a modal dialog Return in a field with a callback runs it and
  keeps the dialog open (Set Group's filters); an out-of-range edit puts the old value back
  (mrParamsDialog); fields write NaN / Inf; contingent text fields; Panel yticks / yticklabels;
  viewGet fidFilename; viewGet baseSurfaceDims keeps a plane base's dims
  (`MATLAB_PLANE_SURFACE_DIMS`).
- **Validation**: five MATLAB check scripts, not run yet (README.md; suites roimenu, filemenu,
  mrprint, editstimfile, mlrvol in tests/_reference.py: their 42 tests skip until the files exist).
  Until they run, the ports are checked against literal transcriptions of the MATLAB code inside
  the tests, the real sessions (read only: lV1 on its flat and surface, the 7T stimfiles, the
  example's dicomInfo) and published values (strel's neighbourhoods).
- glmv2tools_check, his third run of 2026-11-29 (e6a0ad0): everything agrees but one documented
  difference -- quoted text in ROI > Transform's arguments fails in MATLAB (str2num gives [] for
  text and parseArguments quotes it again); the port passes the text.

### Session 11, part 2 (2026-11-29, evening): the dialog gaps, round 1

The user then asked for two of the dialog gaps: Concatenate's projectOutMeanVector filter ("we can
leave out the tSense notch") and, after it, makeFlat's 3-D viewer -- with Fable agents. Commits
d54e89f (the two implementations) and 61501a1 (the two reviews' fixes), and this HANDOFF; two
Fable implementers in parallel on disjoint files, two independent Fable reviews (both found real
problems: a silent NaN run, a check script that would have stalled MATLAB), two fixers. Meanwhile
the user ran roimenu_check on the Mac and recorded it (its 6 tests pass). Nothing of round 1 has
run on the Mac yet: Open items 1 and "MATLAB-side validation" (projection_check,
flatviewer_check).

- **Concatenate: projectOutMeanVector** (analysis/concat.py, new analysis/projection.py,
  analysis/dispoverlay.py, plot/projectionplot.py): the checkbox row and projectOutMeanVectorParams'
  two ROI lists ('Whole scan' first); projectOutMeanVector per scan after the filter and before
  percent signal (also its matrix mode, ROI names/numbers/lists, removeJunk, for scripts);
  concatInfo.projection (one 1 x frames row per run: what GLM_v2's effective-df model reads --
  checked consistent); the projectionAnal analysis (r, or r1..rN and mean_r) through a general
  mrDispOverlay port; its interrogator projectOutMeanVectorPlot (registered). Fixed by default
  (`matlab=True` reproduces MATLAB): warped scans' ROI voxels and coordinates in the warp base
  scan's grid; the ROI write-back copying run 1's frames into later runs; a source that is itself
  a concatenation projected as one run (MATLAB fails after writing the series -- kept by his
  answer (h));
  projectOutMeanVectorPlot.m:114's `||`; a NaN or empty source mean stops the run (the port wrote
  a NaN run); Concatenate rolls back on any failure half-way (only the files it wrote removed;
  since his answer (i) of 2026-11-30 also the empty group it made); script params without projectOutMeanVectorParams are
  refused. mrDispOverlay's interrogator rule kept as MATLAB's (`fix_interrogator=True`). The
  tSense notch stays an explicit param (his decision).
- **makeFlat's 3-D viewer** (plot/viewers.py FlatViewer's radius branch, analysis/makeflat.py): a
  click with the makeFlat interrogator opens 'makeFlat (mrFlatViewer)' -- the patch on the surfaces
  -- beside the floating dialog 'Set parameters for flat patch' (the import previews' pattern);
  makeFlatFromRadius bit for bit (Dijkstra on the parent surface: 0.2 s on the example subject, 0.5 s on the
  0.7 mm 7T surface; a new radius 5 ms); setFlatRadius / setFlatStartPoint live (snapping, the
  automatic name), whichSurface, patchColoring, displayROIs, rotate/tilt; Cancel ends makeFlat;
  scripts get the same params as before. Fixed: the patch's ROI overlay per patch, a rotation
  typed in the patch view, the curvature loop, 'Find file' (MATLAB's field indices overwrite
  flatFileName, radius, x, y or z: deferred to OK here), an anatomy from another folder,
  '%i' of Inf radii, `fix_start_point` on flats made by MATLAB's File > Import flat (a port bug);
  the given anatomy heads the popup (`matlab_anatomy_order=True`: MATLAB's last-found). MATLAB's
  view state (a top view, y down, after a colouring change; y up on held axes after the 3-D
  anatomy and a surface) is reproduced -- confirmed by his flatviewer_check of 2026-11-30 at every
  recorded step, also for Plots > Flat Viewer on a real flat.

### Session 11, part 3 (2026-11-30): his Mac runs and their fixes

He ran the six new MATLAB scripts, the GUI tests and the suite on the work Mac. Commits:
226e081 (mrprint, mlrvol, flatviewer and editstimfile recorded; R2025a+'s 'gem' default colours,
editStimfile's figure size and y limits, mlrVol's redrawn second row, the flatviewer test's
camera reading), d921b97 (**Interrogate Overlay did nothing in the real window**: session 11's
New-Window decorator hid the signal's argument from the slot -- every failing GUI test had turned
it on), 9360da3 (the four GUI tests' own assumptions), cd97c89 (R2025a+ removed `fopen('all')`:
filemenu_check and projection_check stopped there), 765e537 (filemenu and projection recorded;
their four failures):

- **warpAffine3's edge move is reproduced** (analysis/registration.py): myCinterp3.c, the MEX
  warpAffine3 runs for 'linear', moves a point exactly on the last column, row or slice in by
  1e-8; with it the warped concatenation's data equal MATLAB's to the bit (they were 7e-8 off at
  the volume's edges, reconProjectionMagnitude 2.6e-8). Two MATLAB failures stay fixed and are
  documented (docs/differences.md 'warpAffine3'): a single-slice volume comes back all badVal in
  MATLAB, and a NaN neighbour of weight 0 makes a value NaN. It changes every linear warp's edge
  voxels by 1e-8 of their neighbour (motion compensation, Average, Concatenate, Display EPI).
- filemenu's reference: pixdim(6:8) come from the test session's own files; in MATLAB's run the
  dicomInfo cases 'none' and 'nyuBlank3D' still read scan 2's dicomInfo auxParam (viewGet dicom
  takes it before a header dump), so they did not test what they say -- the script clears it now.
  Part A (readdicomheader) never ran: MATLAB's eval failed on the dump's CRLF line ('\r' inside
  the quotes: "Character vector is not terminated properly"), which made the port's claim "a CRLF
  dump keeps '\r'" wrong -- MATLAB reads no CRLF dump with a text value. The CRLF line is a crash
  case now, the dump is also read line by line, `read_dicom_header(matlab=True)` raises there.
  filemenu_check made again (14:33, recorded): all 12 of its tests pass. MATLAB confirmed each
  call: the CRLF case fails with "Character vector is not terminated properly", the two lines
  readdicomheader skips fail alone (its output unset), the whole dump otherwise reads as the
  port's matlab=True, 'none' prints "No dicom info for scan: 2 in group: Raw" without a dialog,
  and viewGet 3d of the dump with the blank before '//' is true.
- **His answers to questions (a)-(j)** (Open items 1): kept (a), (b), (c), (d), (f), (h), (j);
  implemented (e) -- mrPrint's 'Circular' / 'Remove black' masks take a flat's NaN outside for
  black by default (plot/mrprint.py `mask_nan=None`: not with `matlab=True`) -- and (i) --
  Concatenate's rollback also takes out the empty group it made (analysis/concat.py; the
  removal is viewSet deleteGroup's body without its question, core/viewset_session.py
  `remove_group`; only folders it made, only when empty); (g) the File menu is enough for now.
  An independent Fable review of these changes (and of the mrprint_check fix below) found no
  data-safety hole and five real problems, fixed: the rollback no longer sends every open view
  through the new group and back (`remove_group(matlab_fill=False)`), a declined save takes the
  group out of memory too (its folders stay, nothing written), the warning says what an unsaved
  mrSession.mat still lists, a failure inside newGroup itself is rolled back, and the new tests
  check real values (the 'Circular' radius computed by hand, the NaN mask on the real flat, a
  folder the command did not make left alone, a stray file, a second view on the group).
- **mrprint_check's part C never ran** (found auditing every skipped reference test): part B's
  deleteView of its only view clears MLR, so part C's mrOpenWindow opened on no session. Fixed in
  the script (MLR made again from the session; each part's error stack recorded); the morning's
  "mrprint passes" was wrong -- 4 of its 8 tests had skipped. The other skips are as they should
  be: the four missing suites (phase0, phase4, phase5, motion) and glmv2plots' 3
  roisConfidenceInterval cases MATLAB itself fails. He made mrprint_check again (18:14): its
  figures compared for the first time and agree -- all 11 printed images (flat, volume,
  non-square flat; smoothed outlines, upsampling, a mask by ROI) equal MATLAB's to 3.3e-16, the
  ROI lines, labels, titles and colour bars as MATLAB's, the four whichROIisMask cases fail in
  MATLAB as the port's matlab=True raises; the one failure was the test reading the colour
  bar's TickLabels, which MATLAB keeps as num2str's blank-padded char matrix (fixed; the blanks
  themselves are not reproduced, docs/differences.md). The colour bar's ticks confirm the
  documented fix: R2025b keeps Ticks 0.5 ... 256.5 on Limits [0 1], so only the first label is
  on the bar.
- projection's reference: the legend's trailing blank (the script's cellstr drops it).

## Archive: notes from sessions 1–10

Kept for reference. Their open items have been merged into "Open items" above; where these notes
say something is "not done" or "to run", check that list first. Two things here are no longer how
the code works: the analysis drivers described below (cor_anal, event_related,
event_related_glm) are now thin wrappers over prepare/compute/install stages registered in
plugins/builtin.py (d9467a1): model a new analysis on those and on notes/05, not on these notes.
And not every interrogator returns a FigureSpec any more: makeFlat and searchForVoxel act. Since
session 8, FigureSpec lives in plot/figure.py (re-exported by plot/interrogators.py).

### Session 10 (2026-11-28 to 29): the GLM_v2 port

The user asked to port GLM_v2 next (mrTools/mrLoadRet/Plugin/GLM_v2: newGlmAnalysis and the rest
of the plugin) and decided its scope and four statistics questions ("Decisions agreed with the
user"). Commits bc0b384, 1621b46, 4a08f1e, 5920fe1 and this HANDOFF (0dc9d22, before them, fixed
session 9's section-E test); 14 Fable implementation and fix agents in two waves, 7 independent
Fable reviews (every one found real problems). On 2026-11-29 the user ran the GUI tests, the suite
and the three MATLAB check scripts on the Mac: every failure fixed (14f23b9, f01d073, e6a0ad0;
"MATLAB-side validation"); the click-through and his questions are Open items 2.

- **The GLM core** (analysis/glmv2/, Qt-free): hrf.py (hrfDoubleGamma, hrfBoxcar,
  hrfDeconvolution; hrfFslFlobs refuses), design.py (makeDesignMatrix, stimCell2Mat, contrast
  names, convertOldGlmParams), statistics.py (getGlmStatistics: OLS, T and F tests, the 'Or'
  T-equivalent), adjust.py (transformStatistic, FDR and FWE adjustments), estimates.py
  (getEstimates), rois.py (ROI boxes read a slice block at a time); analysis/stimvol.py takes
  GLM_v2's timing fields (supersampling, stimulus durations).
- **The dialogs** (dialogs.py, plotstims.py): glmAnalysisGUI and its dialogs -- analysis, scans,
  EVs with Show Design (the experimental design with plotStims' filled boxes, the design matrix),
  statistics (contrasts, F-test restrictions), advanced as far as the core goes; options of the
  later steps warn "not ported yet" and come back reset.
- **The driver**: Analysis > GLM analysis (v2) runs glmAnalysis as prepare/compute/install in the
  background with Cancel (analysis.py; the whole 7T volume 111 s, 824 MB peak), next to mrLoadRet's
  GLM Analysis (both kept: his decision). View/Modify Params & Recompute recomputes a GLM_v2
  analysis -- and, as GLM_v2 does, an erAnal or eventRelatedGlm analysis, which it turns into a
  GLM_v2 one (plugins/registry.py AnalysisType.recomputes).
- **glmPlot** (plot/glmplot.py): the interrogator's figure (beta and contrast bars, HDR lines with
  error bars, legends, a column per ROI clicked in), its controls as a modeless dialog, the
  time-series figure with its EV checkboxes.
- **The rest of GLM_v2**: eight interrogators and dummy (plot/glmv2_interrogators.py,
  hdrsinglevalue.py, roibaseoverlay.py, roiconfidence.py); ROI > Transform (expandROI, divideROI:
  roi/transform.py); Analysis > Motion Compensation > Apply MotionComp Transforms
  (analysis/applymotioncomp.py: written in compute into a temporary file, moved in install); Edit >
  Overlay > Copy overlay(s)... / Paste Overlay as GLM_v2's copyOverlay.m / pasteOverlay.m (chosen
  scans, resampled into another group's scan space). selectInList lives in one place
  (core/selectinlist.py) for every list MATLAB asks with it -- the 'All' entry, the current item
  ticked, Cancel and the close button told apart. Figures gained filled patches, rotated text and
  marker face colours (plot/figure.py, gui/graphwindow.py).
- **MATLAB errors fixed on purpose** (his decisions; one `matlab=True` per driver, plot or tool
  reproduces MATLAB; docs/differences.md "GLM_v2 analysis: design, HRFs and statistics", the GLM_v2
  sections after it and the statistics audit): the T and F tests of a concatenation use effective
  degrees of freedom from the per-run preprocessing (Satterthwaite; null simulation,
  tools/glmv2_null_simulation.py: 4.9-5.1% at p < .05 where MATLAB's n-p-1 gives 5.2-8.8%); the
  'Multiple-stage Step-up' overlay gives adjusted p; the 'Or' T-equivalent and its standard
  errors; events no longer spill into the next run; roiBaseOverlayPlot's p from a modified t-test
  (tools/roibaseoverlay_null_simulation.py: 3.0-5.2% false positives where MATLAB's gives 52-89%
  for spatially smooth images); getMaxRoiHrf's amplitudes in glmPlot's units; glmPlot's ROI
  standard error (option 3 lacked a 1/n), bootstrap bars, time-series percent conversion, FFT
  frequencies, error-bar positions and five crashes. An analysis records which statistics made it
  (params.mrpytoolsStatistics), Recompute keeps them, glmPlot follows them.
- **Data safety**: saveAnalysis' Merge no longer merges into a file holding another function's
  analysis (GLM_v2 recomputing an eventRelatedGlm glmAnal without tests kept its name and type, and
  MATLAB mixed the two models in one file): MATLAB's "Merge failed" path; `fix_function_mismatch=
  False` merges as MATLAB.
- **Older bugs found on the way**: View > Remove Many / Remove All Base Anatomies crashed and
  removed nothing (viewSet deleteBase takes one number); Remove All Analyses kept the other groups'
  analyses (MATLAB clears them).
- **Validation**: three MATLAB check scripts, run by the user on 2026-11-29 (README.md has the
  commands; suites glmv2, glmv2plots, glmv2tools in tests/_reference.py, 113 tests):
  validation/glmv2_check.m runs glmAnalysis end to end on the 7T session's Concatenation
  (12 configurations on a 30 x 40 x 3 box, ROI runs, the dialogs' params; section F: glmPlot's
  figures and controls), never writing into the session (saveAnalysis is stubbed); glmv2plots_check.m
  the interrogators; glmv2tools_check.m ROI > Transform and Apply MotionComp Transforms on data in
  memory or a temporary folder. Before they ran, the ports were checked against literal
  transcriptions of the MATLAB code inside the tests and against the 7T session's stored erAnal.
- **Infrastructure**: tools/sandbox_tests.sh runs in eleven parts (g1-g4 since 2026-11-29); notes/05 documents
  AnalysisType.recomputes, the /ROI registry section, paramsinfo's mr_params_* and the new Trace /
  Text fields.

### Session 9 (2026-11-27 to 28)

The user chose to port the mlrAnatomy plugin (mrTools/mrLoadRet/Plugin/mlrAnatomy/
mlrAnatomyPlugin.m) and answered four questions ("Decisions agreed with the user"). Commits
3db8121..af13d22 and this HANDOFF; 8 Fable implementation and fix agents, 4 independent Fable
reviews (every one found real problems: 10, 12, 9 and 7 findings, all fixed). The GUI part,
written without Qt and its rendering checked on Mesa in the sandbox, passed all its tests on the
work Mac (2026-11-28); the check by hand is still to do (Open items, 4).

- **The display core the panel drives** (Qt-free; parts of refreshMLRDisplay mrPyTools had not
  drawn): surfaces drawn together with the current base (multiDisplay -- in a surface's 3-D view
  and in a volume's multi-axis 3-D panel) with baseAlpha; MATLAB's ROI patches on surfaces (alpha
  0.4 on the faces inside the ROI -- the old 0.6/0.4 colour blend tinted a halo around them); the
  surfaces' contours on volume slices (computeIntersection line by line, MATLAB's chaining) on the
  single-axis image and the multi-axis 2-D panels; getBaseSurface. render/surfcontours.py,
  render/multibase.py, render/display.py (out.altBases, out.alpha, out.colorbarCmap/Range,
  surfaceContours). core/memo.py evicts the least recently used entry now, and render/base.py keeps
  four bases keyed on getBaseSlice's clamped slice (a multiDisplay surface is no longer recomputed
  at every slice step: 85 -> 60 ms).
- **The main window's 3-D views on the scene renderer** (decided with the user: one 3-D renderer):
  gui/mainscene.py builds the scenes without Qt; gui/sceneview.py (SceneDrawer, bound to a vispy
  ViewBox; SurfaceMesh, separate position/colour/index buffers -- an overlay change uploads only
  colours, a camera move nothing; ROI patches share the surface's vertex buffer; hover picking with
  cached face boxes, 0.23 ms) draws them in the main window, the multi-axis 3-D panel, the viewers
  and the 3D Viewer; gui/scenewindow.py is a thin window around it. What he will see differently:
  the camera follows setMLRViewAngle at every tilt (the old window showed tilts outside (-90, 90)
  wrongly, e.g. 330 from below); the view does not turn while Interrogate Overlay is on (MATLAB
  turns rotate3d off); the surface ROI tool and the interrogator act on a click (press and release
  in place), since a drag turns the view; hover and clicks work in all three multi-axis 2-D panels
  (only the coronal one responded: vb.rect is in the panel's own coordinates). A safety valve if
  SurfaceMesh fails on a machine: MRPY_SCENE_MESH=vispy (Open items, 4).
- **The plugin**: core/panels.py (a Qt-free model of mlrAdjustGUI's panels and controls: MATLAB's
  uicontrol property names, callbacks, listeners for the window; kept in mrLastView.mat as
  MATLAB's viewSettings.panels); plugins/mlrAnatomy.py (the Multiple base display panel and its
  callbacks; Make plane -- calcPlaneCoords, interp3; the fascicle controls not ported);
  roi/fslabel.py (mrUtilities' mlrImportFreesurferLabel, mlrGetSurfaceNames and
  mlrMakeROIFromSurfaceVertices behind File > ROI > Import Freesurfer Label, whose MATLAB callback
  only prints 'Not yet implemented'); plugins/registry.py: REGISTRY_MENUS gains '/File/Base
  anatomy' and '/File/ROI', and register_view_install (MATLAB's <Name>Plugin('install',v), run by
  mr_open_window before mrLastView.mat is restored); the 'baseChange' callbacks after mlrGuiSet
  basePopup.
- **The panel in the window**: gui/paneldock.py and gui/panellayout.py (Qt-free): a column right
  of the image (0.25 of the window; it narrows to 200 px before the window grows), the controls at
  MATLAB's normalized places, MATLAB's slider semantics (a click in the trough moves by
  SliderStep(2), grabbing the thumb changes nothing: a QProxyStyle, since macOS jumps to the
  click), View > Multiple base display; File > Base anatomy and File > ROI built from the registry
  around the window's own items.
- **MATLAB data errors and crashes, decided** (docs/differences.md, the two 2026-11-28
  sections): MATLAB leaves the last multiDisplay base's colour bar on screen -- another base's
  numbers with a setRangeToMax overlay: fixed on purpose (the current base's bar;
  `refresh_display(v, matlab_colorbar=True)` reproduces MATLAB); refreshMLRDisplay.m:1073 draws
  the GM contours only when there are WM contours: kept as a visible quirk (`gm_requires_wm=False`
  draws them); a singular sform (viewGet base2base, ROI coordinates) now warns and gives Inf as
  MATLAB's inv does instead of crashing the redraw; mlrImportFreesurferLabel's and
  mlrMakeROIFromSurfaceVertices' crashes (a one-vertex label, voxels outside the anatomy, the
  rightSurfaceNAmes typo, ...). The suspected dims([2 1 3]) error in
  mlrMakeROIFromSurfaceVertices is none: importSurfaceOFF stores coordMap.dims = hdr.dim([3 2 4]).
- **Validation**: validation/anatomy_check.m, suite 'anatomy' (Make plane at six placements, the
  contours in every orientation and at rotations of 90/180/270, getBaseSurface, two label imports,
  and section E: what MATLAB's uicontrols show for a number given as String and their default
  Values -- two assumptions of the panel model). He ran it on 2026-11-28 (R2025b Update 7, mrTools
  987169c094): everything agrees -- all 56 contour sets bit for bit -- except what section E was
  written to catch: a uicontrol shows a number given as its String with '%g' (1/3 '0.333333'),
  not num2str's text as the model assumed, and num2str keeps at most 16 significant digits
  (num2str(1e15/3) '333333333333333.3'; mlab.num2str gave 19). Both fixed the same day.
- **On the work Mac (2026-11-28)**: the 97 GUI tests -- the 25 new ones included -- and the whole
  suite passed but for that one section-E test (his pytest cache: lastfailed).
  Meanwhile the ports were checked against literal transcriptions of the MATLAB code inside the
  tests and against the real surfRelax files.
- **Infrastructure**: tools/sandbox_gl/ draws vispy scenes for real in the sandbox (a review built
  it: vispy from the Mac's .venv, OpenGL from Mesa on Xvfb, a fake PySide6; "Claude sandbox
  notes"); SurfaceMesh draws the real hemisphere pixel for pixel as vispy's MeshVisual. MATLAB
  helpers moved to their places (mlab.num2str / sprintf_i, core/colormaps.color_names,
  core/mlrutil.str2num / mr_str2num -- other text than numbers evaluated by combine/mexpr).
  tools/sandbox_tests.sh: five parts.

### Session 8 (2026-11-25 to 27)

The user chose "smaller ports + infra" plus every item of the Plots menu. Commits 1ba31ff..f6d1cd7
and this HANDOFF; 13 Fable implementation and fix agents, 8 independent Fable reviews. On
2026-11-27 the user ran everything on the work Mac: the GUI tests (72 pass), the full suite (two
failures from numpy 2.5 and the Mac's libm, fixed), and the five new MATLAB check scripts (five
test-side failures, fixed; all eight reference suites present now compare and pass).

- **Plots menu, complete**: Mean Time Series, Mean Fourier Amp, Motion Correction Matrices,
  Display EPI Images, Spike detection (computed in the background; spikeinfo saved into
  mrSession.mat as MATLAB does), Flat Viewer / Surface Viewer, 3D Viewer (GLM_v2's renderIn3D),
  Calculate Distance.
- **Smaller ports**: the searchForVoxel interrogator (with continuous mode); Edit > Select Plugins;
  Edit > Scan (Add / Copy / Paste / Delete Scan, Link / Unlink Stimfile); File > Import (Group,
  Time Series, Overlay) and Export (for Analysis, Overlay, ROI, Images); Overlays >
  Combine/Transform Overlays (the 14 functions, an evaluator for the MATLAB expressions these
  fields take, numpy special functions in specfun.py).
- **Architecture** (decided with the user): the menus that hold view-level commands are built from
  the registry (Analysis, Plots, Overlays, File > Import / Export, Edit > Scan, Edit's Select
  Plugins), so a port is one registration; interactive plot windows extend FigureSpec (image
  panels, colorbars, cursors, click / key / move handlers, `mlr.ui.show_figure`) driven by
  modeless params dialogs; 3-D windows are a Qt-free scene spec (plot/scene3d.py,
  `mlr.ui.show_scene`) drawn by one vispy window (gui/scenewindow.py). notes/05: "A menu command
  is one registration", "A plot is a FigureSpec", "A 3-D view is a scene".
- **Infrastructure**: every pytest run ends with the status of each MATLAB reference suite
  (compared / missing / differs from validation/reference_manifest.json; tools/reference_manifest.py
  updates it; the check scripts now store ref.meta: MATLAB version, mrTools commit);
  `--require-reference`. A guard against a second writer of mrSession.mat (stamp and content
  digest, Overwrite / Cancel, a quit question after a declined save, mrLastView.mat fitted to the
  session file). The data guard in tests/conftest.py. makeFlat's measureDistortion checkbox.
- **MATLAB data errors found and fixed** (each with a switch that reproduces MATLAB; all in
  docs/differences.md). The ones a scientist would care about most:
  - Delete Scan leaves auxParams(scan) in place, so every later scan takes its predecessor's
    stimfile, dicomInfo and spikeinfo -- saved, and read back the same way by MATLAB.
    `mrpytools check-session <dir>` reports affected groups.
  - coherenceToP uses the wrong distribution (28% of white-noise voxels below p = 0.05). The
    corrected p = (1-C^2)^((n-3)/2) needs corAnal's *effective* n under Highpass detrending (150.6
    for 160 frames / 10 cycles; 5.01% below 0.05 in 10 million simulated voxels); the dialog
    proposes it. Also PtoZ, rmHotellingT2, spatialSmooth, clusterComMax.
  - MATLAB's File > Import flat (importFlatOFF via mrFlatViewer) places the surfaces one voxel off
    for anatomies whose header stores pixdim(6:8) = 0 (the example subject's anatomy); makeFlat's placement is the right
    one (sharpest white/grey boundary). `mrpytools check-session` lists such bases; `mrpytools
    fix-base-origin Anatomy/<flat>.img` writes a corrected copy.
  - importTSeries never saved its frame-period correction (a TR in ms stayed in mrSession.mat);
    importGroupScans linked a same-named but different stimfile and copied the current scan's
    auxParams to every imported scan; mlrExportROI on a flat wrote zeros; plotMeanFourierAmp used
    the first scan's frame count for every scan; the spike detector showed the wrong frame with
    junk frames; renderIn3D dropped ROI voxels by comparing scan coordinates with base dimensions.
- **The example corAnal**: the example session's `Averages/corAnal/corAnal.mat` was found
  replaced on 2026-11-25 14:38 by a corAnal mrPyTools computed -- the user had run Correlation
  Analysis in the window to try it (not a test, not an agent). He restored MATLAB's file from his
  backup on 2026-11-27; the sandbox suite passes against it as it did against the recomputed one (the
  GUI tests read the analyses stored in mrLastView.mat). Kept as safety nets: the suite fails any
  run that changes the example data, and briefs forbid saving on the real session.

### Session 7 (2026-11-23 to 25)

- **Statistics**: glmContrastPlot's ROI standard error (81e589f); an audit of mrTools for
  statistics whose n doesn't match the data (f58b4ea): five MATLAB data errors fixed on purpose
  (corAnalPlot's ROI error bars ~4x too large on real data, averageTSeries counting NaN scans,
  timeSeriesStatsPlot including junk frames, getGlmContrast's degrees of freedom,
  setRangeToMaxAroundZero), plus mrInit's microsecond divisor and a port bug (gethdr ignored
  d.hrf). MATLAB's round where the port used Python's (4afd0ab: a 2.5-TR stimulus duration).
  Errors in code not yet ported (GLM_v2's glmPlot, coherenceToP, ...) are listed in
  docs/differences.md, section "Statistics audit of mrTools", for whoever ports it.
- **Design review and restructuring**: two independent reviews (Fable and Opus, same brief) in
  notes/07, then its five steps: b04babf (mlab), 3e3c074 (memo registry, strict arrays, shallow
  validators: installing the 7T erAnal went from 833 ms / 414 MB to 1 ms), fc095a2 (mlr.ui,
  logging, error dialogs with tracebacks), 7bf60e1 (plugins registry), d9467a1 (prepare/compute/
  install, background compute with Cancel; bit-identical, proven against the old drivers kept in
  tests/_legacy_drivers.py). The error dialogs exposed a bug the status bar had hidden: the
  multi-axis 3-D panel had never drawn (c5e51f3).
- **Surfaces**: the .off import and the direct FreeSurfer import, validated on real data
  (f342677). Found and fixed (b3f30b3): MATLAB's FreeSurfer chain puts surfaces (1/d - 1) voxels
  off the anatomy on each axis for voxel size d, 0.3 mm per axis at 0.7 mm (shown in the source,
  in MATLAB's own files, and in the image: validation/surface_offset_check.py). Menu items for the
  imports (ee0cb38).
- **Flats**: importFlatOFF (MATLAB's griddata and blur without scipy), mrFlatMesh and the makeFlat
  interrogator, run in the background (d011ff1); flats as dark as the user's MATLAB makes them
  (1514ed8); conformal and distance-preserving flattening and a distortion readout (953166b).
  Fixed on purpose: makeFlat centred patches one voxel per axis off the click for the example subject (the
  anatomy header's stored origin; `fix_start_point=False` reproduces MATLAB).
- **Handoff**: tools/sandbox_tests.sh; the corAnal acceptance test turned out to run and pass in
  the sandbox (Phase 6 validated).

### eventRelatedPlot and the GLM (sixth session, later)

- `plot/interrogators.py`: `event_related_plot` (eventRelatedPlot.m) returning a FigureSpec with
  MATLAB's three subplots — the voxel time series with a coloured line per stimulus onset, the
  estimated responses with standard errors, and the ROI mean over voxels passing the r2 cutoff.
  `Trace` gained `symbol` and `label`, `Panel` gained `legend`, and `gui/graphwindow.py` draws
  both (MATLAB marker characters map to pyqtgraph symbols). `getcolor`/`getsymbol` ported from
  jgMatlab so condition 1 is black with a circle, as in MATLAB.
- `analysis/glm.py`: `gampdf` (so no scipy is needed), `hrf_diff_gamma`, `make_glm`,
  `get_glm_contrast`, `null_space`, the `event_related_glm` driver and `event_related_glm_gui`.
  Contrasts produce a `glmcAnal` with one beta-weight overlay each; `'All'` gives the identity,
  a useful self-check since it makes getGlmContrast reduce to getr2 exactly.
- Checked on the 7T session: 56 s for the whole volume, sensible r2 (max 0.36 against the
  deconvolution's 0.45 — expected with 4 parameters instead of 68), and the segment-range design
  path exercised on real data. For the GUI: the GLM's scan dialog asks for a segment *range*
  (segmentBegin/segmentEnd, 1 and 13 for this task); set segmentEnd to 1 for an impulse design.
  The event-related variable for this session is `location_x_orientation` (hdrlen 25,
  applyFiltering on reproduces the stored analysis).
- Reviewed against the MATLAB source by an independent sub-agent; the real findings are fixed
  (the beta overlays were inheriting r2's `colormapType`; the GLM's scan dialog asked for
  `segmentNum` where MATLAB asks for `segmentBegin`/`segmentEnd`; the returned `d` was mutating
  the already-saved analysis; `downsample(s,1)` shortcut MATLAB's cumsum/diff round trip, which
  costs bit-exactness; `num2str` of a contrast row needs MATLAB's fixed-width padding because the
  result becomes an overlay name).

### Event related analysis (sixth session)

Validated end to end against the 7T orientation experiment (10 runs of 168 frames concatenated to
1680, 120x120x52, TR 1.5). Its `Concatenation/erAnal/erAnal.mat` is a complete reference
(stimvols, design matrix *and* per-voxel estimates), so no new MATLAB script was needed.

- `analysis/eventrelated.py`: `stimconv`, `make_scm`, `get_r2`, `load_scan`,
  `get_num_slices_at_a_time`, `gethdr`, the `event_related` driver and the dialogs
  `event_related_gui` / `event_related_scan_params` (eventRelatedGUI + getEventRelatedVarname).
- `analysis/stimvol.py`: `get_stimvol` plus the mgl functions it needs (`get_task_parameters`,
  `get_stimvol_from_varname`, `get_var_from_parameters`, `get_task_varnames`); handles `_x_`
  crosses, comma lists, `_all_`, `var=[...]` conditions, junk frames and run offsets.
- Agreement with MATLAB: stim volumes and condition names identical; design matrix (with the
  concatenation hipass filter) to 7e-16; r2 bit-identical over all 686,974 non-NaN voxels;
  ehdr/ehdrste within one ulp of float32 (3e-8). 80 s and 2 GB for the whole volume.
- Review fixes: checkEventRelatedParams was missing (recomputing from a saved analysis' params
  would have crashed); num2str precision for non-integers >= 100 (conditions are matched across
  runs by name); several IndexErrors where MATLAB limps on.

### Display performance (fifth session)

`validation/perf_check.py <session> --gui` times refreshMLRDisplay per stage (run it before and
after any change here). Measuring first was essential: the first two things assumed slow (overlay
resampling, GPU upload) were 2% and ~0% of the time. Fixed by removing repeated work, with the
render pipeline left bit-exact: vectorised `_ismember_loc`; memoised cortical-depth coords,
surface vertices, corAnalInterp's amp*exp(i*phase) field, mrImRotate's sample grid,
`get_roi_base_coords` and `compute_base`; surface rotate/tilt are camera-only; surface repaints
no longer re-upload the mesh. refreshMLRDisplay with warm caches: flat 845->94 ms, surface
542->96 ms, volume 361->15 ms; win.refresh() of a surface ~656->168 ms; rotate 37 ms.

### Average / Concatenate / Time Series Statistics / Motion Compensation (fourth session)

Qt-free cores with tests (synthetic multi-scan sessions via tests/_session_factory.py):
`analysis/average.py`, `concat.py`, `tsstats.py` (+ interrogator `timeSeriesStatsPlot`),
`analysis/registration.py` (warpAffine3, estMotion3/Iter3/Interp3, warpAffineInterp3,
estFilIntGrad, robustMest, sqrtm), `analysis/motioncomp.py` (motionComp, within scan, between
scans, sliceTimeCorrect, params + dialog), `io/tseries.py` (`save_new_tseries`, `append_tseries`).
Validated 2026-11-21 (estimators and preprocessing match MATLAB to ~1e-13): run `motion_check` in
MATLAB, then `pytest tests/test_motion_reference.py -s`. Not ported: cubic/spline warps,
projectOutMeanVector, crop-region picking with the mouse.

### corAnal, dialogs and menus (third session)

- `analysis/coranal.py`: `cor_anal` (dialog -> reconcile -> compute slice by slice -> merge with
  the old analysis -> install analysis + co/amp/ph overlays -> save `<group>/corAnal/corAnal.mat`),
  `gui/coranaldialog.py` (per-scan table). `test_recompute_reproduces_the_stored_coranal`
  recomputes each Retinotopy scan with the stored parameters (needs the Retinotopy group's TSeries folder).
- `core/paramsinfo.py` (parser for mrTools paramsInfo lists) + `gui/paramsdialog.py`;
  `edit/`: `overlay.py` (Edit Overlay), `objects.py` (Edit Base/Analysis/Group/Session, New
  Analysis/Group, copy/paste, remove many/all), `info.py`, `prefs.py` (mrEditPrefs),
  `filesave.py` (save analysis incl. Merge/Rename/Overwrite, overlay, base; load overlays).

### Multi-axis display (third session)

- `gui/multiaxis.py` (Qt-free, tests/test_multiaxis.py): 2-D panels are `rot90(img, 1)` (screen
  right = image row, up = column) with aspect from the in-plane voxel sizes; mouse -> base voxel
  exactly as mlrGetMouseCoords (axis 1: y=row, z=col; axis 2: x=row, z=col; axis 3: x=row,
  y=col); 3-D planes as 4x4 matrices into the world frame X=-vox2*dim2 (XDir reverse),
  Y=vox1*dim1, Z=vox3*dim3 (made invertible in c5e51f3); `view_angles` = setMLRViewAngle.
- `gui/multiview.py` (vispy 2x2 grid / 3-D only) embedded in `ImageView` through a stacked
  layout. Not done: surfaces with multiDisplay in the 3-D panel, surface/slice contours.

### Interrogators (2026-11-20 evening)

- `analysis/signalproc.py` (removeBaseline, percentTSeries, computeCoranal), `io/tseries.py`
  (loadTSeries, loadROITSeries), `core/roi_coords.py` (getROICoordinates), viewGet `concatInfo`,
  `plot/interrogators.py`: interrogators return a `FigureSpec` (panels, traces, titles, ticks)
  instead of drawing; `run_interrogator` = mrInterrogator's mouseDownHandler (finds the visible
  ROIs under the click). `gui/graphwindow.py` draws a FigureSpec with pyqtgraph.
- Note: corAnalPlot's MATLAB error bars were first described here as "the across-voxel std of the
  percent series"; they are the std of the raw intensities over the ROI's grand mean, which made
  them ~4x too large on real data (fixed on purpose in f58b4ea).

### The 2026-11-20 session

- Phase 1 finished: `io/mlrimage.py` + `io/anat.py` (loadAnat; the 4-D mean is computed slice by
  slice to bound memory), `core/lastview.py` (mrOpenWindow restore, mlrLoadLastView, mrSaveView),
  `core/mrinit.py` (mrInit function form, makeEmptyMLRDir, mrReadme, fixFramePeriods),
  `validation/phase1_check.m` + shared step/probe files.
- Phase 2: `src/mrpytools/render/` (imgproc, base, overlay, display, rois) and
  `validation/phase2_check.m`. MATLAB behaviours measured with the script's "primitives": nearest
  ties round up; linear interpolation ignores zero-weight corners.
- Phase 3 planned with the user (notes/06, docs/gui_mockup.html) and milestone 3.1 built
  (`src/mrpytools/gui/`: logic.py without Qt, widgets.py, imageview.py, colorbar.py, dialogs.py,
  mainwindow.py, app.py).
