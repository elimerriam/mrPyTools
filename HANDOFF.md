# HANDOFF — status for the next working session

Read this first when resuming (on any machine, in a new Claude session). The rest of the project
documentation: README.md (install, and the exact MATLAB commands of every validation script),
PLAN.md (the original plan and phases; scope and architecture have moved on, see below),
notes/07_design_review.md (the architecture review and why), notes/05_phase1_design.md (code
conventions: how an analysis, interrogator, menu command, plot or 3-D view is written and
registered), notes/06_gui_plan.md (GUI decisions), docs/differences.md (every deliberate deviation
from MATLAB, and the statistics audit), notes/01–04 (specs extracted from the MATLAB source),
docs/gui_mockup.html (interactive replica of the MATLAB window).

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

## Start here (a fresh session)

1. Read this section, "Where things stand", "Open items", "How we work", "Decisions agreed with
   the user" and "Facts about the user's setup" -- and **HANDOFF.local.md** in the repository's
   root (not in git: this computer's private notes -- where the data are, the sandbox's folders,
   the backups, the git identity): read it too. The rest is reference. **The repository is
   public since 2026-12-10: never write subject codes, scan dates, data paths or personal
   details into tracked files (code, tests, docs, HANDOFF.md, commit messages)** -- they go into
   HANDOFF.local.md; this file names the data by their roles (step 3), and **the tests find the
   data through environment variables or tests/local_data_paths.json (not in git):
   tests/_example_data.py**. Apart from those private notes this file is the whole state:
   Claude's memory notes stay on the computer where they were written, so a session on another
   computer starts from here alone (and asks the user where the data are). ~/proj/CLAUDE.md,
   which the app may load when ~/proj is connected, describes a different project
   (mrtools-python): its conventions (scipy, nibabel, black/ruff, tests/unit, ...) do NOT apply
   here; this repository's CLAUDE.md says so too.
2. Ask the user what to work on and suggest from "Open items" (his pending checks are items 1-5
   there; **first the Mac/MATLAB runs of session 12** -- mrAlign's three MATLAB scripts, its GUI
   tests and click-through (Open items 0), and session 12 part 1's two scripts, GUI tests and
   click-through ("What session 12 did", its last bullet) --, then the menu round's and the dialog
   gaps' click-through (his questions (a)-(j) are
   answered; every MATLAB script of session 11 is made and passes) --; the rest of the
   dialog gaps is Development candidates item 1). On a computer
   other than the work Mac also ask: has he pulled the latest commit (the newest should be
   "mrAlign: full port ..." / "HANDOFF: ...", or a later one that updated this file); is the venv
   current (after a pull that changed pyproject.toml: `pip install -e '.[test,gui]'`); where are
   the example data and the MATLAB reference files ("Setting up another machine"); is MATLAB
   R2025b with mrTools there.
3. Connect the folders you need (request_cowork_directory; only ~/proj/mrPyTools is mounted at
   the start): `~/proj` (the MATLAB sources: mrTools, mgl, matlabPyrTools, jgMatlab) and the
   data, which this file names by their roles (each with the environment variable the tests read):
   - **the example session**: a retinotopy session -- groups Raw, MotionComp, Averages,
     Retinotopy; MATLAB-made corAnal, flat bases and ROIs (`MRPY_TEST_SESSION`);
   - **the example subject**: its SurfRelax / FreeSurfer subject (`MRPY_TEST_SURFRELAX` = its
     surfRelax folder);
   - **the 7T event-related session** (`MRPY_TEST_ER_SESSION`; MATLAB's erAnal);
   - **the 7T retinotopy session** (`MRPY_TEST_PRF_SESSION`; the pRF tests' data: part prf1
     skips without it);
   - **the 7T subject** (`MRPY_TEST_FREESURFER` = its FreeSurfer folder);
   - **the cloud-linked subject**: a third FreeSurfer subject beside the other two -- leave it
     alone.

   Where they are on the work Mac, which folders to connect and their names in the sandbox:
   HANDOFF.local.md ("Where the data are", "Connecting folders in the sandbox"); on another
   computer ask where they are -- tests that need missing data skip. Commands in this file write
   the data's folders as placeholders -- `<example session>`, `<example subject>` (its FreeSurfer
   folder), `<7T event-related session>`, `<7T retinotopy session>`, `<7T subject>`, and
   `<session copy>` / `<7T copy>` for the click-throughs' copies -- and files inside the data by
   the part of their names that carries no subject code or date (`*_left_WM`,
   `*_mprage_pp.img`, `tseries-<date>-<time>`, `<date>_stim04.mat`): put the real paths in
   (HANDOFF.local.md) before giving such a command to the user. **Never** connect the NFS master
   copy of the FreeSurfer subjects (HANDOFF.local.md, "Never connect": listing it hung the
   sandbox's file share for good), and never `/home/...`: the user's home is not there, and
   /home can be a network automount.
4. Run the tests in the sandbox: `bash <mnt>/mrPyTools/tools/sandbox_tests.sh setup` once, then
   `... a-d`, `... al`, `... e-f`, `... g1`, `... g2`, `... g3`, `... g4`, `... h-m`, `... n-p`, `... prf1`,
   `... prf2`, `... prf3`, `... prf4`, `... q-r`, `... s-s`, `... t-z`, `... tut`, `... tut6`, `... tut7`, `... tut7f` as twenty separate shell commands (since 2026-12-08: t-z leaves out
   test_tutorial*.py -- tut is test_tutorials.py, tut6 tutorial 6's file, tut7 / tut7f tutorial 7's;
   `MRPY_SANDBOX_PYTHONPATH=<folder>` puts a folder of one's own first on the path, e.g. one holding
   the fsync sitecustomize.py, instead of /tmp/pp-<uid>; the script finds the connected data
   sets itself, from tests/local_data_paths.json: each entry's longest trailing part that exists
   under `<mnt>`, a variable already set wins -- **with all five connected, a-d, g2, g4, s-s and
   h-m run past the limit: run `a-b`, `c1`, `c2`, `d-d`, `g2a`, `g2b`, `g4a`, `g4b`, `s1`, `s2`,
   `h-l`, `m-m` in their place (26 parts)**, and t-z's test_session_copy_scan_and_group_ops
   copies the example session's Averages (1.2 GB): with less than ~1.5 GB free add
   `--deselect tests/test_viewset_session.py::test_session_copy_scan_and_group_ops`) (`<mnt>` is the sandbox's
   mount point, /sessions/<id>/mnt, where the connected folders appear under their own names; each
   part takes 20-150 s; g1-g4 split test_g*, which with the GLM_v2 MATLAB references runs past the
   limit; `al` is mrAlign's tests/test_align*.py, which a-d leaves out since 2026-12-01; prf1 /
   prf2 are test_prf*.py's MATLAB reference tests / the rest, split 2026-12-03 when the whole took
   165 s). Two parts may run in parallel (`( ... ) & ( ... ) & wait`), each with its own TMPDIR --
   **made without a dot in its name** (`TMPDIR=$(mktemp -d /tmp/sa$(id -u)XXXXXX)`, not plain
   `mktemp -d`, which makes `tmp.XXXX`): MATLAB's getext, which the port keeps, reads an
   "extension" from a dot anywhere in the path, and two export tests of e-f then fail.
   On 2026-12-10/11 (session 20, the public-repository scrub): all pass with **all five data sets connected**, as the 26 parts above: 4858 passed, 39 skipped (scipy, PySide6, the four missing MATLAB references, MRPY_SLOW_TESTS, MRPY_PRF_SOURCE_BEFORE, GLMsingle), 1 deselected (the 1.2 GB copy: 0.85 GB free); all 32 MATLAB / AFNI references present compared, = manifest. fsync slow: MRPY_SANDBOX_PYTHONPATH with the sitecustomize.py.
   On 2026-12-09 (session 19, tutorials 6-7 and the pRF fixes): all twenty parts pass, 4463 passed, 422 skipped (the 7T retinotopy session connected: prffit, prf, hrflib and afniprf6 compared; the other data folders not). fsync slow: MRPY_SANDBOX_PYTHONPATH with the sitecustomize.py.
   On 2026-12-08 (session 18 part 2, the guide page; his runs read): all sixteen parts pass, 4314 passed, 511 skipped (no data folders; dispoverlay compared: 71 of 71). fsync slow again: the sitecustomize.py below, removed afterwards.
   On 2026-12-07 (session 18, mrDispOverlay): all sixteen parts pass, 4228 passed, 582 skipped (no data folders; the 71 dispoverlay reference tests wait for his MATLAB run). The VM's fsync was slow again: the sitecustomize.py of the next line, removed afterwards.
   On 2026-12-06 (session 17, tutorial 5): all sixteen parts pass, 4185 passed, 511 skipped (no data folders). The VM's fsync took ~0.4 s that night (a-d 2 min 50 s, mostly waiting): a `sitecustomize.py` with `os.fsync = lambda fd: None` in /tmp/pp-<uid> (sandbox only, removed afterwards) brought the parts back to their usual times.
   On 2026-12-06 (session 16 part 2, Averages warned about; his stimvol run read): all sixteen parts pass, 4154 passed, 511 skipped (no data folders; stimvol compared: 55 of 55).
   On 2026-12-06 (session 16, tutorial 4 and the event-related fixes): all sixteen parts pass, 4099 passed, 566 skipped (no data folders; the 55 stimvol reference tests wait for his MATLAB run).
   On 2026-12-05 (session 15 part 6, his loadROITSeries run read): all sixteen parts pass, 3942 passed, 511 skipped (no data folders; loadroitseries compared: 85 of 85).
   On 2026-12-05 (session 15 part 5, loadROITSeries): all sixteen parts pass, 3857 passed, 596 skipped (no data folders; the 85 loadroitseries reference tests wait for his MATLAB run).
   On 2026-12-05 (session 15 part 4, his runs read): all sixteen parts pass, 3778 passed, 511 skipped (no data folders; the suite setstimfile compared: 25 of 25).
   On 2026-12-05 (session 15 part 3, setStimfile): all sixteen parts pass, 3753 passed, 536 skipped (no data folders; the 25 setstimfile reference tests wait for his MATLAB run).
   On 2026-12-05 (session 15 part 2, tutorials 2-3): all sixteen parts pass, 3652 passed, 511 skipped (no data folders).
   On 2026-12-05 (session 15, `mrpytools init` and tutorial 1): all sixteen parts pass, 3621 passed, 511 skipped -- **without
   the four data folders connected** (only ~/proj and the repository: the session-marked tests skip;
   no full-data run yet this session). On 2026-12-04 (session 14 part 5): 4015 passed, 38 skipped. Before (part 3): 3918 passed, 49 skipped (the AFNI suite afniprf6's 8 and the
   MATLAB suite hrflib's 6 skip until he has run their scripts; prf1 = the reference tests --
   prffit, prf, hrflib, afniprf6 with the AFNI script's self-tests --, prf2 the driver-level
   ones, prf3 the rest), every one of the 26 MATLAB reference files present comparing. **Disk**:
   the sandbox's disk filled up that night (part t-z failed with "No space left on device" -- an
   agent's 624 MB scratch folder and a 394 MB one from session 13): before a full run, `df -h /`
   should show ~2 GB free; finished agents' scratch folders (/tmp/<prefix>XXXXXX, named in their
   reports) can go. Before, session 14: 3832 passed, 43 skipped (the 8 tests of the AFNI suite afniprf6
   skip until he has run its script), every one of the 26
   MATLAB reference files present comparing, with the four data folders and ~/proj connected
   (the four missing: phase0, phase4, phase5, motion). prf2 also runs the elliptical model's
   differential test against the source before session 14 when MRPY_PRF_SOURCE_BEFORE names
   such a copy (it skips otherwise; the copy lived in that session's outputs folder). Before,
   session 13: 3753 passed, 35 skipped. Before, on 2026-12-02 (night, session 12
   part 8, after the restore of mrLastView.mat): 3701 passed, 35 skipped. A part cut off by the ~180 s limit (exit
   status 124, no summary line) has to be split into smaller letter ranges or file lists. A
   run fails if a test changed a file in the example data (tests/conftest.py). `setup` copies
   pytest from the repository's `.venv` (the Mac's venv: the sandbox has no pytest) and, for the
   sandbox's Python 3.10, tomli and exceptiongroup from the same `.venv` or from
   ~/proj/mrtools-python's venv; if it says they are missing, ask the user to run
   `pip install -e '.[test,gui]'` in the venv. Quick runs of single files:
   `cd <mnt>/mrPyTools && PYTHONPATH=src:/tmp/pp-$(id -u) python3 -m pytest tests/x.py -q -p
   no:cacheprovider` (never `python3 -I`: it drops PYTHONPATH).
5. Git: the sandbox cannot push (no GitHub access); the user pushes from the computer he works on
   and pulls on the next one. Before any git command, ask for delete permission on the repository
   (allow_cowork_file_delete with the sandbox path `<mnt>/mrPyTools/.git/index.lock`); use `git
   --no-optional-locks` for read-only commands and `rm -f .git/index.lock` before each commit;
   commit as the user (`-c user.name=... -c user.email=...`: his name and email are in
   HANDOFF.local.md, "Git identity"); commit messages follow step 1's rule too.
   `git rev-list --count origin/main..HEAD` = the commits not yet pushed (as of the last pull;
   0 = pushed).
6. Safety rules for the main session too (sub-agents get them in their briefs): never save into
   the example data -- no analysis driver, save_analysis or makeFlat on the real sessions, also
   not from a quick script (they save by default); the GUI on a real session only with
   `--read-only`, which since 2026-12-02 writes nothing into the session: every command that would
   write refuses with a status-bar message before its dialog (the analyses, motion compensation,
   Average, Concatenate, the imports that add scans, Edit > Scan's and Edit > Group's writers, the
   Save items, makeFlat, Import FreeSurfer subject's conversion), and the writers refuse whatever
   calls them (io/writeguard.py, `ReadOnlySessionError`); exports to a file chosen outside the
   session folder still write, and a script is read-only only if it opens the session with
   `open_session(folder, read_only=True)` or sets `mlr.read_only = True` itself -- since
   2026-12-07 read-only then sticks to the folder for the rest of the process (core/mlr.py: a
   session closed read-only is opened read-only again, by open_session, mr_globals or new_view,
   with a warning; `open_session(folder, read_only=False)` undoes it; and since 2026-12-08, once
   any session closed read-only, mr_globals / new_view open EVERY folder read-only); scripts and
   IPython belong outside session folders; ask before deleting anything in
   his data folders; leave the cloud-linked subject alone; no git in sub-agents; and no subject
   code, scan date, data path or personal detail in anything tracked (step 1).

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

## Where things stand

| area | status |
|---|---|
| 0 — MAT/NIfTI I/O, session files, transforms | done, validated against MATLAB (phase0_check, in an earlier session); its reference file is not on the work Mac any more, see Open items |
| 1 — view model, all of viewGet/viewSet, loadAnat, mrLastView, mrInit | done, validated (phase1_check: every probe matches) |
| 2 — numpy reference renderer (refreshMLRDisplay without graphics) | done, validated (phase2_check: 14 renders, 0 pixels beyond tolerance) |
| 3 — PySide6 + vispy GUI | main window, interrogators, dialogs and menus, multi-axis 2x2 and 3-D, error dialogs with tracebacks and a log file: GUI-tested up to session 7. With session 8's menus, plot windows and 3-D windows, the 72 tests of tests/test_gui.py pass on the work Mac (2026-11-27). Session 9: the main window's 3-D views on the scene renderer (gui/sceneview.py, also under the viewers and the 3D Viewer) and the plugin panel; tests/test_gui.py had 97 tests, all passing on the work Mac (2026-11-28). Session 10 (GLM_v2): 114 tests, all passing on the work Mac (2026-11-29). Session 11 (the menu round: New Window, File > Print..., the graph windows' File menu, Edit Stimfile, View in mlrVol, the ROI menu's and File/Edit items' dialogs; then the dialog gaps' round 1: Concatenate's projectOutMeanVector, makeFlat's 3-D viewer): 159 tests -- his run of 2026-11-30 after the Interrogate Overlay fix (d921b97): 155 passed, the other 4 were the tests' assumptions (fixed in 9360da3; his re-run the same afternoon passed them: his pytest cache lists no GUI failure); **the check by hand of sessions 8 to 11 is pending** (Open items 1, 2 and 4) |
| 4 — ROIs | written and in daily GUI use; Qt-free parts tested; ROI > Convert (cortical depth, coordinates), ROI > Show > Set Group, File > ROI > Load from volume directory / Import (session 11: roimenu_check and filemenu_check pass, 2026-11-29/30); phase4_check **never run** |
| 5 — flats and surfaces | display, imports, makeFlat with three flattening methods; Flat / Surface Viewer and the import dialogs' 3-D previews (session 8: GUI tests pass, check by hand pending); several surfaces drawn together, with transparency, and surface contours on volume slices (session 9); makeFlat's 3-D viewer (mrFlatViewer for a start point and radius, session 11 part 2; flatviewer_check passes, 2026-11-30); phase5_check **never run** |
| 6 — analyses | corAnal (validated against the stored Retinotopy corAnal), event-related (r2 bit-identical), canonical-HRF GLM (<= 3e-14), timeSeriesStats, averageTSeries, concatTSeries (its projectOutMeanVector filter and projectionAnal since session 11 part 2; projection_check passes, 2026-11-30, the warped case bit for bit since warpAffine3's edge move), motion compensation (~1e-13); GLM_v2's glmAnalysis (session 10: Analysis > GLM analysis (v2) -- double-gamma, boxcar and deconvolution HRFs, OLS, T and F tests, FDR/FWE; Recompute; validated end to end against MATLAB, glmv2_check 2026-11-29); Apply MotionComp Transforms (session 10); background with Cancel for corAnal, event-related, GLM, GLM_v2, timeSeriesStats, spike detection, Apply MotionComp Transforms |
| interrogators | timecoursePlot, makeFlat, searchForVoxel, corAnalPlot, timeSeriesStatsPlot, eventRelatedPlot, glmContrastPlot; GLM_v2's glmPlot, roisConfidenceInterval, roiBaseOverlayPlot, findMaxRoi, getMaxRoiHrf, roiHistogram, computeTemporalSNR, computeImageSNR, getOverlayFromGlmAnalysis, dummy (session 10; validated against MATLAB 2026-11-29: glmv2_check section F, glmv2plots_check); projectOutMeanVectorPlot (session 11 part 2) |
| Plots menu | complete (session 8) |
| menus | **every item of mrLoadRet's menus (with GLM_v2 and mlrAnatomy) is ported** -- no placeholder left (session 11: ROI > Convert > Convert cortical depth / Convert coordinates, ROI > Show > Set Group, File > Base anatomy > Use current scan / Export surface, File > ROI > Load from volume directory / Import, Edit > Scan > Dicom Info / Edit Stimfile / View in mlrVol, GLM_v2's Copy / Paste sform and the four Transforms dialogs editable, File > Print..., Window > New Window). Before: Import / Export, Edit > Scan, Select Plugins, Combine/Transform Overlays (session 8); File > Base anatomy and File > ROI built from the registry (session 9); ROI > Transform, Edit > Overlay > Copy overlay(s)... / Paste Overlay as GLM_v2's, selectInList's lists for View > Remove Many, ROI > Remove > Many, File > ROI > Save Many, Set many overlays (session 10). Options inside ported dialogs that are not: the "not ported" row |
| plugins | mlrAnatomy (session 9): the Multiple base display panel (MultiDisplay, Contours, Alpha, Overlay, Overlay Alpha, the plane's rotation and centre), Make plane, File > ROI > Import Freesurfer Label; validated against MATLAB (anatomy_check, 2026-11-28: 11 tests), literal transcriptions of the MATLAB code and the real surfRelax files. Loaded at start from the selectedPlugins preference (his lists it). GLM_v2 (session 10): built in (his MATLAB selects it), the parts in the rows above |
| validation infrastructure | reference status at the end of every run, `--require-reference`, manifest, ref.meta; the data guard; tools/sandbox_gl (vispy rendering in the sandbox, session 9) |
| setStimfile | **ported** (session 15 part 3, 2026-12-05): gru's setStimfile.m as `mrpytools set-stimfile`, `set_stimfile()` and Edit > Scan > Set Stimfiles... (port-only dialog), MATLAB's traps fixed; Scan Info shows the linked stimfiles and the scan's .mat params; **validated against his MATLAB** (setstimfile_check, 2026-12-05 15:31: 25 of 25 after part 4's groupInfo fix) and his Mac's tests pass (GUI 191 of 191; the non-GUI ones 281 of 281 at 3a0d7dc); **the click-through pending** (Open items 00000 (f)) |
| loadROITSeries | **ported with every option** (session 15 part 5, 2026-12-05): io/roitseries.py `load_roi_tseries` = `loadROITSeries` (names, files, paths, numbers, structs, lists, the ROI dialog; scan lists; groups by number or name; loadType block/vox/none, keepNAN, matchScanNum/matchGroupNum, straightXform as Python keywords or MATLAB's getArgs strings; MATLAB's messages and return shapes), its docstring the extensive help; core/getargs.py (getArgs), get_roi_coordinates_matching; his two answers (the view's ROIs untouched; matched voxels outside the scan NaN); API only. **validated against his MATLAB** (loadroitseries_check, 87 cases, 2026-12-05 21:43: 85 of 85 reference tests after the disppercent line followed his path's mgl disppercent); his read of the help pending (Open items 00000 (g)) |
| mrDispOverlay | **shows maps in the window** (session 18, 2026-12-07): `mr_disp_overlay(map, scan, group)` opens the mrLoadRet window in-process (IPython / Jupyter live; a script waits, or `block=False` + `wait_for_windows()`), `get_mlr_view()`, every MATLAB option (keywords or evalargs strings), `mrpytools disp-overlay` for NIfTI maps made by other programs; read-only sticks to the folder (core/mlr.py); save_analysis prints 'Saving <file>...done'. **Validated against his MATLAB** (dispoverlay_check, 2026-12-08: 71 of 71); his GUI tests pass (202 of 203, the error test-side and fixed) and the non-GUI suite (4808). **The guide: docs/mr_disp_overlay.md** (session 18 part 2; its tests pass on his Mac, 2026-12-08 14:59). **Left**: his read of the guide and a click-through (Open items 00000 (j)) |
| tutorials | **docs/tutorials/** (session 15, 2026-12-05): README (conventions) and 1, "Start a session from your NIfTI files" -- for newcomers, with MATLAB notes; tests/test_tutorials.py runs its commands and code end to end. `mrpytools init` (mrInit's two dialogs, core/mrinit.py MrInitGroupDialog, gui/initapp.py): sandbox tests pass, and on his Mac the GUI tests (187 of 187) and the tutorial's tests (65 of 65, 2026-12-05); **the click-through pending** (Open items 00000). Tutorials 2 (motion compensation) and 3 (alignment, mrTools' two-step route) since session 15 part 2, tested end to end on synthetic data; on his Mac their tests and the GUI tests pass (2026-12-05), the click-through and his read pending (Open items 00000 (e)). Tutorial 4, event-related analysis with deconvolution, since session 16 (2026-12-06), tested end to end on a synthetic subject (his runs and read: Open items 00000 (h)). Tutorial 5, GLM_v2 (everything: core path, then HRF models, ROI tests, interrogators), since session 17 (2026-12-06), tested end to end (his runs and read: Open items 00000 (i)). Tutorials 6 (retinotopy with corAnal) and 7 (pRF fitting: core, then going further) since session 19 (2026-12-09), on tutorial 1-3's session with a synthetic retinotopy subject and real mglRetinotopy stimfiles (his runs and read: Open items 00000 (k)). Next candidates: surfaces and flat maps (after their development, his decision) |
| 7 — polish | not started (PLAN.md §4) |
| mrAlign | **ported in full** (session 12 part 2, 2026-12-01: `python -m mrpytools.align`): the window (mrAlignGUI.fig's controls and every menu), computeAlignment coarse / fine in the background, Check Alignment, the Talairach tool, the File menu's loads / saves / imports / exports, Export to mrLoadRet-4.5 and Export Talairach; its 520 Qt-free tests pass in the sandbox, its 27 GUI tests on the work Mac (2026-12-01), and its three MATLAB scripts compare (session 12 part 3: mralign 19, mraligndisplay 41, mralignfile 80 -- 2 more after one re-run of mralignfile_check); **the click-through is pending** (Open items 0) |
| pRF (v2) | **ported** (session 12 part 5, 2026-12-02): gru/plugins/pRFv2 -- Analysis > pRF Analysis (v2), the seven RF models, prefit, Nelder-Mead / bounded Nelder-Mead / lsqnonlin (trust-region-reflective, what MATLAB's 'levenberg-marquardt' runs), stimulus images saved or drawn, process pool with Cancel, pRFPlot / pRFFit interrogators, continue / merge; 'gaussian-DoG-CSS' runs pRF_DoG_CSS.m with a sign-preserving power (his decisions of 2026-12-02); **validated against his MATLAB 2026-12-02** (prffit_check, prf_check: every test passes on his Mac, 22:00, and his GUI tests pass); **the click-through pending** (Open items 00); **faster since session 13** (2026-12-03: the lean objective, every core by default with the dialog row numWorkers, BLAS pinned per worker, no barrier per block; the sandbox suite and both MATLAB references pass; his Mac runs pending, Open items 0000); **an eighth, port-only rfType since session 14, 'gaussian-elliptical'** (Silson et al. 2018 as corrected; an AFNI reference check and a recovery simulation; the AFNI run pending, Open items 0000); **an HRF option for every rfType since session 14 part 3, the GLMsingle library** (joint prefit + re-check; a MATLAB check against GLMsingle pending; his hypothesis simulated: more efficient and stable than gaussian-hdr); not ported: the cluster splitting, mrTools' own Plugin/pRF and pRFNext |
| not ported | mrTools' own pRF plugin and pRFNext (his decision: v2 only); GLM_v2's later steps (decided: "core first"; their dialog options warn "not ported yet"): correlated-noise correction (covCorrection, GLS), spatial smoothing, saturation (nonLinearity) correction, bootstrap and permutation tests (MATLAB's permutation tests error: computeRandP undefined), TFCE, hrfFslFlobs. Options inside ported dialogs (Development candidates 1; round 1 of them, session 11 part 2, ported Concatenate's projectOutMeanVector and makeFlat's 3-D viewer): motion compensation's cubic/spline warps and its crop region drawn on the image (typed as six numbers now); Combine/Transform Overlays' baseSpace / exportToNewGroup (flat maps); Concatenate's tSense notch from the GUI (decided: left out; an explicit param works). Smaller: 'cubic'/'spline' interpolation elsewhere (Export, importOverlay, mlrVol, which falls back to linear), mlrVol's fid/fdf/sdt formats, BSI stimulate save and images of more than five dimensions; mlrAnatomy's fascicle controls (decided: only PluginAlt/mlrLife makes fascicle bases) |

## Open items

### Awaiting the user

00000. **Session 15 (`mrpytools init` and tutorial 1, 2026-12-05)** -- his runs (none writes into
   a session). DONE 2026-12-05 08:21-08:25 on his Mac (validation/out/gui_results.xml,
   init_tutorial.xml): (a) **187 passed**, 0 failed, 0 skipped -- all eleven new GUI tests and the
   ten session tests whose helpers the first version had shadowed; (b) **65 passed**, 0 skipped --
   the tutorial end to end under macOS's bash, test_cli's session test too. (His
   .pytest_cache/v/cache/lastfailed still lists four AFNI tests from 2026-12-04 07:22: stale,
   fixed that morning.) **Left**: (c) and (d). In the repository's folder, venv active:
   (a) the GUI tests, the whole file (the shared parameter dialog changed):
   ```
   python -m pytest -m gui tests/test_gui.py -rs --junitxml=validation/out/gui_results.xml
   ```
   New tests: test_mrinit_group_dialog_shows_each_scan_and_runs_mrinits_callbacks,
   test_mrinit_group_dialog_keeps_a_description_typed_and_not_committed,
   test_mrinit_group_dialog_nan_frames_are_no_edit_at_a_scan_switch,
   test_params_dialog_commits_pending_text_before_ok_and_push_buttons,
   test_modal_params_dialog_ok_takes_the_text_typed_and_not_committed,
   test_params_dialog_commits_a_typed_array_cell_and_string_array_cell,
   test_params_dialog_commits_pending_text_before_a_checkbox_and_a_popup,
   test_params_dialog_popup_choice_after_a_commit_that_switched_its_list,
   test_params_dialog_does_nothing_more_once_the_commit_ended_it, test_mrpytools_init_end_to_end,
   test_mrpytools_init_reports_an_error_and_puts_back_what_it_changed; and the ten session tests
   whose helpers the first version had shadowed (test_flat_viewer_menu_item_opens_the_viewer,
   test_surface_viewer_menu_item_and_the_camera, test_import_surface_shows_mrsurfviewers_preview,
   test_import_flat_shows_mrflatviewers_preview, test_3d_viewer_menu_item_opens_render_in_3d,
   test_3d_viewer_colour_range_offset_faces_and_closing, test_roi_menu_convert_coordinates,
   test_make_flat_click_shows_mrflatviewer_beside_its_dialog,
   test_make_flat_viewer_values_and_the_second_dialog,
   test_make_flat_viewer_sliders_mouse_and_colourings) must pass as before;
   (b) the tutorial's and mrInit's tests on his Mac (macOS bash 3.2, his numpy):
   ```
   python -m pytest tests/test_tutorials.py tests/test_mrinit.py tests/test_cli.py tests/test_hygiene.py -rs --junitxml=validation/out/init_tutorial.xml
   ```
   (c) click-through, following docs/tutorials/01_new_session.md on copies of two or three runs
   and an anatomy in a NEW folder (its step 1: mkdir, then one `cp -n` per file; never an existing
   session's folder): `mrpytools init <folder>` -- the dialogs come to the front over Terminal;
   hovering shows the help; scanNum's arrows show each scan; a description typed without Return,
   then ▲, is kept; junkFrames sets nFrames; Copy parameters' list copies description and
   junkFrames (not the stimfile); with an mgl stimfile in Etc a stimFile popup per scan; Cancel ->
   "(mrInit) Cancelled: nothing saved in ..."; OK -> the notes question, then the "Saved ..." line;
   `mrpytools info <folder>`; init again -> "Overwrite?" (Yes keeps mrSession.old.mat); Ctrl-C in
   Terminal while a dialog waits ends the program; a Raw/TSeries holding a .nii.gz is refused
   before any dialog; `mrpytools gui <folder>`, File > Base anatomy > Load;
   (d) his read of the tutorial (screenshots of the two dialogs from (c) could go into it).
   Open to his veto: the main-session calls in Decisions, "His answers on the tutorials".
   (e) **Session 15 part 2 (tutorials 2-3, mrAlign fixes)**. DONE 2026-12-05 on his Mac: the GUI
   tests once more (191 of 191, 15:19-15:30, at e924b35: the '~' changes included) and the
   tutorials' tests (in (f)'s run of 15:46: test_tutorials 16, test_align_fileops 87,
   test_align_export 45, all passed). **Left**:
   a click-through of tutorials 2 and 3 on a COPY of a session (one run or two, copied with
   `cp -n` into a new folder as tutorial 1 shows, then `mrpytools init`): Full Motion Comp with
   sliceTimeCorrection unticked, Plots > Motion Correction Matrices, then the alignment with a
   copy of a canonical volume (never the FreeSurfer subjects' own files: Set Base Coordinate Frame
   and Import FreeSurfer subject write there); check that Save Alignment with a MotionComp run as
   source is refused with the new message; his read of both tutorials.
   (f) **Session 15 part 3 (setStimfile, Scan Info)**. DONE 2026-12-05 ("What session 15 part 4
   did"): setstimfile_check in MATLAB (15:31; 24 of 25, the difference fixed: 25 of 25), the
   sprintf line ('[|x]': selectInList's entry fixed), the GUI tests (191 of 191, 15:19-15:30),
   and after part 4's commit 3a0d7dc the non-GUI tests: **281 passed**, 0 failed, 0 skipped
   (15:46:47, 31 s, validation/out/session15c.xml; every test collected ran: test_setstimfile 86,
   test_setstimfile_reference 25 with --require-reference, test_selectinlist 10, test_edit_info
   12, and (e)'s tutorial and mrAlign files), from
   ```
   python -m pytest tests/test_tutorials.py tests/test_setstimfile.py tests/test_setstimfile_reference.py tests/test_selectinlist.py tests/test_align_fileops.py tests/test_align_export.py tests/test_edit_info.py --require-reference -rs --junitxml=validation/out/session15c.xml
   ```
   **Left**: a click-through on a
   COPY of a session: Edit > Scan > Set Stimfiles... (a scan linked to an event-times file keeps
   it), `mrpytools set-stimfile <copy>` in a terminal (y, q, a typo), Edit > Scan > Info on a Raw
   and a MotionComp scan (the stimFilenames rows, the .mat params). (What he ran: in MATLAB
   `addpath ~/proj/mrPyTools/validation`, `setstimfile_check`; then `python
   tools/reference_manifest.py --update setstimfile` -- done by the main session from his file.)
   (g) **Session 15 part 5 (loadROITSeries)**. DONE 2026-12-05 ("What session 15 part 6 did"):
   loadroitseries_check in MATLAB (21:43, 87 cases; recorded in the manifest) and his Mac's pytest
   (21:46: 58 reference failures, all from mgl's disppercent line -- fixed; then 85 of 85 here).
   Then the two test files once more on his Mac: **164 passed**, 0 failed (2026-12-05 21:59,
   validation/out/session15f.xml). **Left**: his read of the help: `help(load_roi_tseries)` in Python, or `load_roi_tseries()`. (What
   he ran in MATLAB: `addpath ~/proj/mrPyTools/validation`, `loadroitseries_check`.)

   (h) **Session 16 (tutorial 4; the model detrend; stimfiles)**. DONE: stimvol_check in MATLAB
   (2026-12-06 12:52, 52 cases, MATLAB's 11 errors each where predicted; recorded in the
   manifest): 55 of 55 reference tests after one test fix (R2025b's evalc marks a warning()'s
   text '[\bWarning: ...]\b ', now read as 'Warning: ...'). **Left**: the whole suite on his Mac (the GUI tests included: Set Stimfiles' flag, Concatenate's
   title, File > Analysis > Load; and the session-based MATLAB comparisons of eventRelated, the GLM
   and GLM_v2, which now run with matlab=True and cannot run in the sandbox), venv active:
   ```
   python -m pytest -rs --junitxml=validation/out/session16.xml
   ```
   His read of tutorial 4 and a click-through on a COPY of an event-related session (steps 1-5 in
   the window). (His answer on the Averages: allowed with a warning -- session 16 part 2.)
   **2026-12-06 afternoon: his full run froze in tests/test_gui.py** (no junit, test unknown).
   Added to tests/test_gui.py: an autouse watchdog (`_no_hanging_dialog`: a Qt modal dialog
   open over 120 s is rejected and the test fails naming it; a test stuck otherwise is named
   on the terminal) and `_answer_dialogs_soon` now cancels the dialogs when an answer raises
   (it left the modal dialog open for ever). Asked him for `python -u -m pytest -m gui
   tests/test_gui.py -v -o faulthandler_timeout=150 |& tee validation/out/gui16.log`, and the
   rest separately: `python -m pytest -m "not gui" -rs --junitxml=validation/out/session16.xml`.
   His GUI run of 15:47-15:51 (validation/out/gui16.log): **192 passed**, 0 failed, in 4 min 20 s
   -- no hang, the watchdog never stepped in (the freeze came during the full run, after the
   other test files: cause unknown; the watchdog now names it if it recurs). **Left**: the
   non-GUI command above (not run yet: pytest's cache has not seen test_model_detrend.py,
   test_stimvol_reference.py, test_load_analysis.py). **Then his non-GUI run of 16:01-16:18**
   (validation/out/session16.xml, 1048 s): 4663 tests, **27 failed, all test-side**, 30 skipped
   (the four missing suites, MRPY_* opt-ins, MATLAB's own failures) -- every session-based
   MATLAB comparison of the analyses passed with matlab=True (test_eventrelated 23 vs the 7T
   erAnal, test_glm_reference 5, test_glmv2_reference 46, glmv2plots 14, glmv2tools 7,
   glmPlot 13, glmv2_params 3, projection 14) and every new test (model_detrend 78, stimvol
   33 + reference 55, setstimfile 100, load_analysis 12, tutorials 20, loadroitseries 85).
   The 27: test_glmv2_analysis_reference 25 (16 compared params without leaving out the new
   `mrpytoolsStatisticsVersion`; 9 subtracted the port's ehdr from MATLAB's squeezed one:
   (x,y,z,n,1) vs (x,y,z,n)), test_interp_cubic::test_spline_against_scipy (SciPy >= 1.13's
   RegularGridInterpolator 'cubic' solves iteratively, ~1e-5; 'cubic_legacy' is the exact old
   one: used when there), test_plugins::test_old_tables_are_views_onto_the_registry (in one
   process, collecting test_combine_basespace.py imports edit/combinebase.py, which registers
   dummyAnalysisReconcileParams: the test now checks the built-ins and allows that one). All
   fixed (2026-12-06 16:30); his re-run of those files at 16:25 (validation/out/session16b.xml):
   **182 passed**, 0 failed (GLM_v2's driver reference 30 of 30 -- its later checks reached for
   the first time since the detrend --, interp_cubic 64 incl. the SciPy spline, plugins 36,
   combine_basespace 52). **Every test run of session 16 is done**; left: his read and
   click-through of tutorial 4.

   (i) **Session 17 (tutorial 5, GLM_v2 fixes, 'Block' durations)**: on his Mac, venv active (the
   GLM_v2 reference tests use the 7T session; the GUI file has no change this time):
   ```
   python -m pytest -m "not gui" tests/test_tutorials.py tests/test_glmv2_analysis.py tests/test_glmv2_dialogs.py tests/test_glmv2_interrogators.py tests/test_glmv2_params_reference.py tests/test_glmv2_analysis_reference.py tests/test_glmv2_reference.py tests/test_stimvol.py tests/test_stimvol_reference.py --require-reference -rs --junitxml=validation/out/session17.xml
   ```
   DONE 2026-12-07 09:23-09:27 (validation/out/session17.xml): **385 passed**, 0 failed, 0
   skipped (test_tutorials 28, glmv2_analysis 70, glmv2_dialogs 45, glmv2_interrogators 75,
   glmv2_params_reference 3, glmv2_analysis_reference 30, glmv2_reference 46, stimvol 33,
   stimvol_reference 55). **Left**: his read of tutorial 5 (with a click-through of its core path
   on a COPY of the session).

   (j) **Session 18 (mrDispOverlay in the window, `mrpytools disp-overlay`, read-only per
   folder, saveAnalysis' line)**: on his Mac, in the repository's folder, venv active (`source
   .venv/bin/activate.csh`, then `rehash`). The GUI tests -- the whole file (conftest and the
   read-only rule changed; 11 new mrDispOverlay tests at its end):
   ```
   python -m pytest -m gui tests/test_gui.py -rs --junitxml=validation/out/gui18.xml
   ```
   the rest (save_analysis' new line and the read-only rule touch many files):
   ```
   python -m pytest -m "not gui" -rs --junitxml=validation/out/session18.xml
   ```
   MATLAB R2025b, mrLoadRet not running, one command at a time (README "mrDispOverlay ...
   validation against MATLAB"; it opens no window and writes only validation/out/dispoverlay/ and
   the reference):
   ```matlab
   addpath(genpath('~/proj/mrTools')); addpath ~/proj/mrPyTools/validation
   ```
   ```matlab
   dispoverlay_check
   ```
   then (the main session can record the manifest from his file):
   ```
   python -m pytest tests/test_dispoverlay_reference.py --require-reference -rs --junitxml=validation/out/dispoverlay.xml
   ```
   **Click-through** (his example data stay read-only: nothing written, not even mrLastView.mat):
   IPython is not in his venv -- `pip install ipython`, `rehash`, then `ipython`, and in it
   `import numpy as np`, `from mrpytools.core.mlr import open_session`, `from mrpytools.core.view
   import new_view, view_get`, `from mrpytools.analysis.dispoverlay import mr_disp_overlay,
   get_mlr_view`, `open_session("<example session>", read_only=True)`, `v = new_view()`, `m =
   np.random.rand(*[int(d) for d in np.ravel(view_get(v, "scanDims", 1, 3))])`, `mr_disp_overlay(m,
   1, 3)` (the window opens, the line "Qt's event loop turned on", the prompt returns, the window
   stays live; Interrogate Overlay on a click), `mr_disp_overlay(-m, 1, 3, get_mlr_view(),
   overlayName="minus")` (into the same window); close the window, then `open_session(
   "<example session>")` (warns: read-only again) and `mr_disp_overlay(m, 1, 3)` (a read-only
   window); `ls -l <example session>/mrLastView.mat` unchanged. A plain script:
   `python validation/out/dispov_script.py` (written for this; validation/out is ignored by git)
   -- waits until the window is closed; once more with Ctrl-C in the terminal instead. The CLI,
   after a map is written in IPython (`from mrpytools.io import nifti`, `nifti.write_nifti(
   "/tmp/randmap.nii", m.astype(np.float32), view_get(v, "niftiHdr", 1, 3), "float32")`):
   `mrpytools disp-overlay --read-only <example session> /tmp/randmap.nii --scan 1 --group
   Averages --name myMap`. **The osx experiment**: in a new IPython `%gui osx`, then the block
   above with `mr_disp_overlay(m, 1, 3, block=False)`: is the window drawn and does it answer
   clicks while the prompt waits? (If yes, 'osx' on macOS could be treated as 'qt'.) Open to his
   veto: the calls in Decisions, "His answers on mrDispOverlay".
   DONE 2026-12-08 ("What session 18 part 2 did"): the GUI tests 202 of 203 (09:18-09:25; the one
   error test-side, fixed: mrReadme's question under bare_ui), the non-GUI suite 4808 passed
   (09:25-09:44), dispoverlay_check (10:17; recorded) and its reference test 71 of 71 (10:18).
   **Left**: (1) the three tests that waited for his click, and the new guide's test (its figure
   writes a real PNG with his vispy), venv active:
   ```
   python -m pytest -m gui tests/test_gui.py -k "set_stimfiles or glm_plot_markers" -rs --junitxml=validation/out/gui18b.xml
   ```
   ```
   python -m pytest tests/test_dispoverlay_guide.py tests/test_setstimfile.py tests/test_read_only.py tests/test_eventrelated.py tests/test_dispoverlay.py -rs --junitxml=validation/out/session18b.xml
   ```
   (no dialog should appear; the first command's tests take seconds, not minutes); (2) his read of
   docs/mr_disp_overlay.md and a click-through of its quick start on his example data, read-only
   (IPython from his home folder, as the page's setup says), the script above, the CLI line and
   the osx experiment.
   DONE 2026-12-08 14:52 (gui18b.xml, session18b.xml): the six GUI tests **6 of 6 in 3 s** (no
   dialog: the helper fix works); the five files 218 of 219 -- the guide test's figure check read
   the PNG back with vispy.io.read_png, which needs Pillow (not in his venv): now read with zlib
   alone (fixed). **Left**: `python -m pytest tests/test_dispoverlay_guide.py -rs`, and (2).
   DONE 2026-12-08 14:59: the guide's tests pass on his Mac (his pytest cache's lastfailed empty,
   the 14:53 failure cleared), and he pushed (origin/main = 6a4fa8e). **Every test run of session
   18 passes on his Mac. Left: (2)** -- his read of docs/mr_disp_overlay.md, the click-through of
   its quick start (read-only, IPython from his home folder), the script, the CLI line, the osx
   experiment.

   (k) **Session 19 (tutorials 6-7; the pRF fixes)**: on his Mac, venv active. The non-GUI suite
   (the pRF changes touch many files; his 7T session lets the references compare):
   ```
   python -m pytest -m "not gui" -rs --junitxml=validation/out/session19.xml
   ```
   the GUI tests (pRFPlot's on-the-fly fit now passes the analysis' grid; since part 2
   test_prf_plot_interrogator_window also checks that the RF and stimulus panels are upright):
   ```
   python -m pytest -m gui tests/test_gui.py -rs --junitxml=validation/out/gui19.xml
   ```
   Then his read of docs/tutorials/06_retinotopy.md and 07_prf.md, and a click-through on a COPY of
   a retinotopy session (the steps the tests cover only without Qt: corAnal's dialog, Average Time
   Series' dialog, the Clipping overlays list, corAnalPlot; Edit > Select Plugins, drawing the ROI
   polygons, the Min field, "Choose scans" / "Continue existing analysis?", mlrVol and Display HDR,
   the progress bar and Cancel, pRFPlot and Shift-click refits, File > Analysis / ROI > Load).
   Open to his veto: the calls in Decisions, "His answers on tutorials 6-7".

   (l) **Session 20 (the public-repository scrub)**: on his Mac, venv active. Nearly every
   real-data test now finds its files by pattern and the data through tests/local_data_paths.json
   (in his repository folder, not in git: its five paths should be right); this run also covers
   (k)'s:
   ```
   python -m pytest -m "not gui" -rs --junitxml=validation/out/session20.xml
   ```
   ```
   python -m pytest -m gui tests/test_gui.py -rs --junitxml=validation/out/gui20.xml
   ```
   (test_gui.py cannot run in the sandbox: its derived names were checked against the data
   through its helpers only). Then (1) his read of the MATLAB scripts' changes ("What session 20
   did") before any re-run; (2) his call on the git history: leave it (his first answer), or one
   new commit in place of main's history (as for dofmricnap: the history kept in a local branch
   that is never pushed), or a rewrite of the old commits (git filter-repo; clones and forks would
   need cloning again); (3) optionally GitHub's noreply address as the commits' e-mail from now on.
   DONE 2026-12-11 13:12-13:43: the GUI tests 203 of 203, the non-GUI suite 4893 of 4896 -- the 3
   failures (tutorial 7's tests: a voxel's r2 NaN on his Mac) fixed in session 20 part 2. His
   answers: (3) no -- his e-mail stays; the mockup's renders stay. **Left**: (1); (2) is left as
   it is unless he asks; the re-run of the pRF tests and tutorial 7's after part 2's fix:
   ```
   python -m pytest tests/test_tutorial_prf.py tests/test_tutorial_prf_further.py tests/test_prf_fit.py tests/test_prf_fit_reference.py tests/test_prf_reference.py -rs --junitxml=validation/out/session20b.xml
   ```
   and his veto or not on part 2's fix (a constant scaled model's r2 reported as 0).

0000a. **Model comparison (session 14 part 5, 2026-12-04)**. DONE: his choice of divNorm ((a):
   the port-only 'divNorm-neural', built), the model-recovery simulation, his choice on local
   optima (the option nestedStart, built, reviewed, fixed) and the simulation again (notes/08
   "Second run"). **Open**: (1) his veto or not on the refinement "'auto' is off with plain
   nelder-mead"; (2) his runs on the Mac: the GUI tests (`python -m pytest -m gui
   tests/test_gui.py -rs`: the rfType list and the nestedStart row changed), the pRF tests
   (`python -m pytest tests/test_prf*.py -rs`), the click-through (the nestedStart row and its
   tooltip; a divNorm-neural run with levenberg-marquardt on an ROI: the note, d.nestedStartWon;
   a divNorm + library run: the poles warning), optionally the simulation with --full-prefit
   (README "pRF model comparison: model recovery (simulation)"); (3) next builds: the driver's
   cross-validated analysis (pRFGUI's crossval box), the comparison tool, then the real data on
   lV1/rV1 (he imports the FreeSurfer V1 labels in the GUI). Also open to his veto: crossval.py's
   calls (notes/08 "Implementation status").

0000. **Sessions 13 and 14 (pRF speed; the elliptical model; the HRF library, 2026-12-03/04):
   his runs** (none writes into a session). DONE 2026-12-03 20:16-20:39: the pRF and GUI tests of
   sessions 13-14 part 2 and the benchmark (d). DONE 2026-12-04 07:19-07:26 ("What session 14
   part 4 did"): (h) hrflib (passes; recorded), (b) the pRF tests (440: all but the AFNI suite's
   4 pass -- one a reader bug fixed since, three the pre-2018 program's crash), (c) the GUI tests
   (176 passed), (a) the AFNI script's first sh run (the corrected model agrees; the pre-2018
   program crashed); DONE 08:29: (a) with version 4 -- all 28 AFNI runs ok, the suite 8 of 8,
   recorded (the pre-2018 model's convention identified: docs/differences.md's table of the
   ellipses it drew). **Left**: (e)-(g).
   (a) Session 14, the AFNI reference (a POSIX sh script since its tcsh version failed, run with
   sh from tcsh; AFNI on the PATH; ~1 minute, untimed; writes only
   validation/reference_afniprf6.nii and .json, and with the redirect its log -- README
   "Elliptical pRF: the AFNI reference"). In the repository's folder:
   ```
   cd ~/proj/mrPyTools
   ```
   first, in the venv, the script's self-tests (seconds, no AFNI: the script itself under his
   /bin/sh and BSD tools with stand-in AFNI programs, also Ctrl-C and failures; nothing written
   into validation/):
   ```
   python -m pytest tests/test_prf_elliptical_afni.py -rs --junitxml=validation/out/afni_prf6_selftests.xml
   ```
   then the real run:
   ```
   sh validation/afni_prf6_check.sh >& validation/out/afni_prf6_check.log
   ```
   (the script prints nothing on the screen then; if the line is cut before `>&` it simply prints
   there; cut after it, tcsh refuses: "Missing name for redirect"; cut after `sh`, an empty sh
   prompt waits: type `exit`). Then (the main session can do
   these two):
   ```
   python tools/reference_manifest.py --update=afniprf6
   ```
   ```
   python -m pytest tests/test_prf_elliptical_afni.py --require-reference -rs
   ```
   If a case fails, the next session reads the sidecar's error text (validation/reference_afniprf6.json)
   and the test's message (what AFNI's image holds). Then docs/differences.md's "The AFNI
   reference (suite afniprf6) -- NOT RUN YET" paragraph and the AFNI-orientation remarks are
   rewritten from the result (incl. whether AFNI's +y is down on screen, i.e. its theta's sense).
   (h) The HRF library against GLMsingle's own MATLAB code (seconds; writes only
   validation/reference_hrflib.mat; README "GLMsingle's HRF library (pRF): validation against
   MATLAB"), in MATLAB:
   ```matlab
   addpath ~/proj/mrPyTools/validation
   ```
   ```matlab
   hrflib_check
   ```
   (then the main session: `python tools/reference_manifest.py --update=hrflib` and
   tests/test_prf_hrflibrary_reference.py with --require-reference.)
   (b) The pRF tests, sessions 13-14 with the HRF library (numpy 2.5.5 / Accelerate; ~5-7 min):
   ```
   python -m pytest tests/test_prf*.py -rs --junitxml=validation/out/prf_session15.xml
   ```
   (c) The GUI tests (pRFGUI has the numWorkers row, the eighth rfType choice and the hrfType row;
   new tests test_prf_dialog_lists_the_elliptical_rftype, test_prf_dialog_has_the_hrf_type_row):
   ```
   python -m pytest -m gui tests/test_gui.py -rs --junitxml=validation/out/gui_results.xml
   ```
   (d) DONE 2026-12-03 20:39 (the benchmark; "What session 14 did", "His runs").
   (e) Optional, the two simulations on his own stimulus (read only on the session; minutes on 20
   cores; validation/out/prf_elliptical_recovery_*.json, prf_hrf_recovery_*.json): README
   "Elliptical pRF: what it can recover (simulation)" and the HRF-recovery section, their
   --session commands for the Concatenation.
   (f) Click-through, in the copy ~/prfcopy of item 00.2 (b) (never the real session unless
   opened read-only). Session 13: Analysis > pRF Analysis (v2) shows numWorkers right after restrict,
   20, arrows 1-20, its help naming "20 cores (16 performance, 4 efficiency)"; run with 12: the
   log says "(pRF) This computer has 20 cores (16 performance, 4 efficiency); fitting with up to
   12 processes", then "running on 12 processor(s)"; Activity Monitor: 12 python processes busy
   throughout, no dip every 240 voxels; the dialog again: 12; after restarting the app: 20, and
   ~/.mrDefaults.mat unchanged; View/Modify Params & Recompute: no numWorkers row; Cancel
   mid-run: the processes vanish, nothing installed, the progress bar never went back.
   Session 14: rfType 'gaussian-elliptical' is the last choice (hover: its help); run it with
   levenberg-marquardt on a small ROI: the noise warning and (saving) the save note appear once;
   seven overlays (sigmaRatio in cool, theta and radialDeviation in hsv); click a fitted voxel:
   the title shows sigmaRatio and theta, the RF panel is elliptical; Interrogate inside the ROI:
   pRFPlotROI draws ellipses; a voxel outside the restriction is fitted now and all seven overlays
   update there; Continue on another restriction merges all seven; once with 'gaussian': four
   overlays, circles. 'Set parameter constraints' (defaultConstraints off): rfWidth's minimum is
   one pixel (~0.15), sigmaRatio's 1. Session 14 part 3 (the HRF library): the hrfType row just
   before timelag (hover: its help, the peak times); hrfType 'GLMsingle library', gaussian,
   levenberg-marquardt, quickPrefit, a small ROI: the save note, five overlays (hrfIndex last,
   yellow-green); pRFPlot on a fitted voxel: the HRF panel's title "HRF k of 20 (GLMsingle)", k
   = the overlay's value; a voxel outside the ROI is fitted now and gets its hrfIndex; Shift-click
   with 'canonical': its hrfIndex blank; View/Modify Params shows hrfType; gaussian-hdr with the
   library: refused in the status bar; Continue on another ROI merges hrfIndex; a default run:
   four overlays and the title "lag: 1.00 tau: 0.60".
   (g) Open to his veto (Decisions): session 13's dialog row, every core as the default, the
   pruning on by default; session 14's circle start at R = 1.1, the overlays' colormaps and
   ranges, no restart for nelder-mead-bnd on the R = 1 bound; part 3's: hrfType saved in every new
   analysis (also 'canonical'), the float32 joint prefit, the re-check on every voxel (noise ones
   included), the kernels as one frame's response, the overlay's summer colormap.
000. DONE 2026-12-02 21:13: **the example session's mrLastView.mat restored from his backup**
   (found rewritten by mrPyTools at 17:10:46 that day: he had opened the GUI on the real session
   without --read-only and quit -- his words; the read-only rule held). The file back is MATLAB's
   (its MAT header and size: HANDOFF.local.md, "Backups"); the 26
   tests that read it pass again (the whole suite: 3701 passed, 35 skipped). Five commands in
   this file that had `--read-only` wrapped onto their next line are on one line now all the
   same.
00. **After his runs of 2026-12-01 and 12-02 (session 12 parts 3-8).**
   1. DONE 2026-12-01 21:06-21:12: the three MATLAB re-runs (interp_check part F,
      combinebase_check A2 / B2, mralignfile_check); all agree after session 12 part 5's fixes.
   2. **pRF (v2)** (session 12 parts 5 and 6) **and the read-only rule (part 6)**. His runs of
      2026-12-02 12:45-12:58 ("What session 12 part 7 did"): the GUI tests all pass but one (a
      test's error, fixed); interp_check's part F2f agrees with every inferred rule (DONE); both pRF
      scripts lost parts to two MATLAB-side problems (pRFFit's disppercent in a fresh session, mgl's
      first window), both fixed in the scripts. His re-runs of 15:26-17:04 ("What session 12 part 8
      did"): **(i)-(iii) DONE** -- prffit_check and prf_check complete; on his Mac every prf test
      and 12 of 15 prffit tests passed, the three others were the tests' tolerances (fixed: all 15
      pass here, also with MRPY_SLOW_TESTS=1); the read-only GUI tests pass; mrprint's cache entry
      was old. His confirmation run (21:13): 14 of 15; test_rf_types' prefit correlations of a
      divNorm voxel differed from MATLAB's by 4e-5 at one of 196 grid points, over PREFIT_R_ATOL
      2e-5 (set from the sandbox's OpenBLAS alone, within 2.6e-6): now 1e-4, the model time
      courses' 1e-4 carried to the correlation (tests/test_prf_fit_reference.py docstring).
      His next run (21:50): 14 of 15 again, one step further: the divNorm fit of [60 26 15]
      ended at -0.93199 against MATLAB's -0.93841 -- MATLAB's fit had stopped by fminsearch's
      evaluation limit (1600 = 200 per parameter, exitflag 0), the Mac's too (a restart from its
      end reaches -0.93841; the sandbox's converged at -0.93843): ends of the budget, not minima,
      where the path decides. Such fits are now compared by their improvement on the common
      start alone (`_budget_stop`); 15 of 15 here, also with MRPY_SLOW_TESTS=1.
      DONE 2026-12-02 22:00: **15 of 15 on his Mac** (his pytest cache empty: no failure left
      anywhere). **Left**: the click-through (copies only for what writes; one file per command, a new folder). The
      earlier steps, for the record: (i) the two pRF scripts
      once more -- README "pRF (v2)"; mrLoadRet not running; `addpath(genpath('~/proj/mrTools'))`,
      `addpath(genpath('~/proj/mgl'))`, `addpath ~/proj/mrPyTools/validation`, then
      `prffit_check('<7T retinotopy session>')` (~10 min) and
      `prf_check('<7T retinotopy session>')` (~5 min; opens an mgl window
      nine times: leave it alone); both read only on the session; then `python
      tools/reference_manifest.py --update prffit prf`; (ii) the reference tests with
      `--junitxml=validation/out/prf_ref.xml`; (iii) `python -m pytest -m gui tests/test_gui.py
      -k read_only_window -rs`. The click-through (these lines with the real paths:
      HANDOFF.local.md, "Commands with the real paths"):
      ```
      mkdir ~/prfcopy
      mkdir ~/prfcopy/Raw
      mkdir ~/prfcopy/Raw/TSeries
      mkdir ~/prfcopy/Etc
      mkdir ~/prfcopy/ROIs
      mkdir ~/prfcopy/Anatomy
      cp -n <7T retinotopy session>/mrSession.mat ~/prfcopy/
      cp -n <7T retinotopy session>/Raw/TSeries/Reg01.nii ~/prfcopy/Raw/TSeries/
      cp -n <7T retinotopy session>/Etc/<date>_stim04.mat ~/prfcopy/Etc/
      cp -n <7T retinotopy session>/ROIs/brainRestrict.mat ~/prfcopy/ROIs/
      cp -n <7T retinotopy session>/Anatomy/*_right_WM.hdr ~/prfcopy/Anatomy/
      cp -n <7T retinotopy session>/Anatomy/*_right_WM.img ~/prfcopy/Anatomy/
      cp -n <7T retinotopy session>/Anatomy/*_right_WM.mat ~/prfcopy/Anatomy/
      ```
      (a) `python -m mrpytools.gui <7T retinotopy session> --read-only`,
      Analysis > pRF Analysis (v2): refused in the status bar, no dialog. (b)
      `python -m mrpytools.gui ~/prfcopy`, group Raw, scan 1, load ROI brainRestrict; Analysis > pRF Analysis
      (v2) (right after Correlation Analysis): the dialog (restrict ROI: brainRestrict, quickPrefit
      and prefitOnly ticked), Display stimulus (mlrVol on the stimulus frames), Display HDR; OK ->
      progress bar; Cancel: nothing installed, no python workers left (Activity Monitor); run
      again to the end: overlays r2, polarAngle, eccentricity, rfHalfWidth, ~/prfcopy/Raw/pRFAnal/
      pRF.mat. (c) Interrogate Overlay with pRFPlot on a fitted voxel: time series, model, RF,
      HRF, five stimulus panels following the mouse (the axis stays). (d) levenberg-marquardt with
      defaultConstraints unticked on a small drawn ROI: 'Set parameter constraints' after the
      scan list, before the progress bar. (e) rfType 'gaussian-DoG-CSS' on the small ROI: one
      warning (it fits pRF_DoG_CSS.m; MATLAB's pRFv2 fits divNorm for it, and MATLAB's pRFPlot and
      Continue cannot use the analysis); seven parameters; with diffOfGamma ticked and
      levenberg-marquardt the fits finish. Delete ~/prfcopy in the Finder afterwards.
      Read-only click-through (part 6), `python -m mrpytools.gui <example session> --read-only`:
      Analysis > Correlation Analysis, GLM analysis (v2), Average Time Series, Motion Compensation >
      Full Motion Comp, pRF Analysis (v2): no dialog, the status-bar message; File > Analysis > Save
      and Edit > Group > New Group: the message; View/Modify Params & Recompute on the corAnal: its
      dialog shows the parameters, OK says 'not recomputed'; Edit > Base Anatomy > Transforms >
      sform, OK, Yes: changed in memory, 'nothing saved'; Edit > Scan > View in mlrVol, Controls >
      Save volume into the session folder: a status-bar warning, nothing written (into ~/Desktop it
      writes); a makeFlat click on the flat: refused; Window > New Window: the new window refuses
      too; Quit: mrLastView.mat's date unchanged.
   3. ANSWERED 2026-12-02 (part 6; "Decisions agreed with the user"): 'gaussian-DoG-CSS' runs
      pRF_DoG_CSS.m, with a sign-preserving power (his sixth answer); levenberg-marquardt in double
      (kept); a read-only window refuses every analysis -- every writer (implemented in general);
      'crossval' ignored with a warning (kept); a spline of data with Inf falls back to linear.
   (Earlier: 3. ANSWERED 2026-12-01 -- spline+NaN -> linear, cubic skip, imagesc grey.)
   4. The GUI tests of session 12 part 1: DONE (2026-12-01 21:36, all pass). Left: their
      click-through ("What session 12 did", last bullet).

00-old. **After his runs of 2026-12-01 (session 12 parts 3 and 4).**
   1. Three MATLAB re-runs, each adding cases (README; mrLoadRet and mrAlign not running,
      `addpath(genpath('~/proj/mrTools')); addpath ~/proj/mrPyTools/validation`):
      `mralignfile_check` (initSform / initCodes0 through the Advanced menu's button, 15 more
      str2double texts), `interp_check` (part F), `combinebase_check('<example session>')`
      (parts A2, B2). Then `python tools/reference_manifest.py --update mralignfile interp
      combinebase` and the three suites' tests (`-rs`: read the skip reasons).
   2. DONE 2026-12-01: the GUI tests of session 12 part 1 pass on the work Mac -- the Average and
      crop picker tests at 21:20; the two motion-comp dialog tests, which had pressed 'Set crop
      region' on group Raw (no files on the work Mac; the port's error dialog named the missing
      file), pass at 21:36 on a group with data (2afb496: `_use_group_with_data`). Left: the
      click-through ("What session 12 did", last bullet).
   3. ANSWERED 2026-12-01 (his choices = Claude's recommendations; "Decisions agreed with the
      user"): spline of data with NaN falls back to linear by default; cubic keeps the port's
      zero-weight skip; every auto-scaled image window draws a constant image mid-grey as
      MATLAB's imagesc. Implemented the same afternoon.

0. **mrAlign on the Mac and in MATLAB (session 12 part 2, 2026-12-01).** Status after his runs of
   2026-12-01 morning (part 3 below): steps 1-3 done, the anatomy restored and verified, part 3
   committed; **pending: one re-run of `mralignfile_check` (2 cases), then the click-through (4)**.
   1. DONE 2026-12-01 10:35: the 27 GUI tests of tests/test_gui_align.py pass on the work Mac
      (`cd ~/proj/mrPyTools; source .venv/bin/activate.csh; rehash; python -m pytest -m gui
      tests/test_gui_align.py -rs`).
   2. DONE 2026-12-01 10:36-10:46: the three MATLAB scripts (README "mrAlign validation against
      MATLAB"); their references compared: 119 of 141 agreed at first, and the 22 differences were
      fixed the same morning (part 3) -- mralign 19 of 19, mraligndisplay 41 of 41, mralignfile all
      but 2 that skip until **`mralignfile_check` is run once more** (its initSform / initCodes0
      cases pressed a menu item the .fig does not have -- the script now presses the Advanced
      Alignment Menu's button as MATLAB's users do -- and 15 more str2double texts). Then
      `python tools/reference_manifest.py --update mralign mralignfile mraligndisplay`.
   3. DONE: MATLAB's character size, 7.04 x 15.04 pixels, comes from mraligndisplay_check's record
      (`MATLAB_CHAR_SIZE` in src/mrpytools/align/runner.py; a test pins it).
   4. The click-through. Copies only for anything that writes -- one file per command, `cp -n`
      (see "Commands for the user"; on 2026-12-01 the earlier two-wildcard version of this
      command, split at its line break, overwrote the example session's Anatomy/
      anat01_mr_0050.nii with its .mat; it was restored from his backup; the lines with the real
      paths: HANDOFF.local.md, "Commands with the real paths"):
      ```
      mkdir /tmp/mralign2
      cp -n <example session>/Anatomy/anat01_mr_0050.nii /tmp/mralign2/
      cp -n <example session>/Anatomy/anat01_mr_0050.mat /tmp/mralign2/
      cp -n <example subject>/surfRelax/*_mprage_pp.hdr /tmp/mralign2/
      cp -n <example subject>/surfRelax/*_mprage_pp.img /tmp/mralign2/
      cp -n <example subject>/surfRelax/*_mprage_pp.mat /tmp/mralign2/
      python -m mrpytools.align /tmp/mralign2/*_mprage_pp.img /tmp/mralign2/anat01_mr_0050.nii
      ```
      (title "mrAlign: anat01_mr_0050.nii -> `*_mprage_pp.img`"; `python -m mrpytools.align`
      alone: "mrAlignGUI" and a white square). Controls: the Slice slider (arrow keys 1, trough
      10), Alpha (0.01 / 0.1), the radio buttons (slice direction and slider range), Overlay /
      Transpose / Flip, the fields (Return or Tab), the arrows (click 1, Shift-click 10, Cmd-click
      0.1). Manual Alignment: Set Alignment to Identity, Flip X/Y/Z, Swap XY/YZ/XZ (the fields
      reset to 0), Set sform (three grey 4x4 and an editable srcSform; memory only), Set src to dest
      xform. Compute Alignment: Initialize from Header (qform) (visibly misaligned), Compute Coarse
      Alignment (wait bar, steps drawn, seconds), Compute Alignment (fine: 8-14 s per iteration;
      Stop Computing after a few -> "Keep Computed Xform ?"), Undo Last Alignment, Set / Reset
      Crop Region (the crop selector), Advanced Alignment Menu (modeless, 14 rows; Stop -> "No
      Alignment Computation is running"; its buttons disabled during a run). During a run: Stop
      while "interpolating slices" shows (no iteration runs); close the window in a run's last
      phase (the alignment is kept); Check Alignment's buttons are disabled; Dock > Quit while
      Preferences is open is refused. Check Alignment: Show Mosaic (three images, slider, three
      recompute buttons, OK), Joint Histogram (any key closes it). Talairach: Set Talairach
      Tranform (three views + 'Set Talairach Points': a click moves the red point, setPoint stores
      a yellow one, the currentZ arrows move the axial slice, displayPlane cyan, straighten,
      showPoint; OK **writes** `/tmp/mralign2/*_mprage_pp.mat` and enables Export Talairach;
      Cancel or the dialog's close button saves nothing); load another destination while it is
      open: the tool ends, nothing saved; Load Source while the crop selector is open: the crop is
      not set. File (all **write**: /tmp paths only): Save Alignment (only the sform bytes change;
      reload shows the moved alignment), Save Alignment to File(s), Save Resampled Source /
      Destination, Export Alignment and Import Alignment of it (round trip), Export to
      mrLoadRet-3.1 then Import from mrAlign-4.2 (one voxel off, as MATLAB), Set Base Coordinate
      Frame (`/tmp/mralign2/*_mprage_pp.hdr` and .mat), Write Tif Image; Edit > Preferences (OK
      writes ~/.mrDefaults.mat). The session exports only on a copy
      (`cp -Rc <example session> <session copy>`), mrAlign started in that folder: Export > Export
      to mrLoadRet-4.5 -> "Save alignment to ...?" (the copy's name) -> Yes -> the groups dialog ->
      every scan header gets the
      sform -> "Choose bases to remove" (choose one: afterwards `load('mrLastView.mat')` in MATLAB in
      the copy must work -- README); Talairach > Export Talairach to mrLR4.5 (after a vol2tal).
      `--read-only`: Save Alignment and Set Talairach Tranform refuse in the status bar, before any
      dialog. File > Quit: reopen at the same place and size (MATLAB's mrAlign too); the close
      button saves nothing; closing during a run asks first.
   5. His veto on the calls listed in "What session 12 part 2 did" (last bullet).

1. **The menu round and the dialog gaps' round 1 on the Mac (session 11).** His runs of
   2026-11-30 and their fixes: "Session 11, part 3" above. All six MATLAB scripts are made and
   recorded, and all their tests pass with his files (filemenu_check made again at 14:33,
   mrprint_check at 18:14, its part C, every printed figure, for the first time). The
   GUI tests: his full run after d921b97 gave 155 passed, 4 failed, 1 error, no
   hang; the four were the tests' own assumptions (a real pointer's hover moves; macOS ignoring a
   QMessageBox's title; the example session already holding a base of the scan's name, so newBase
   asks for another name; a synthetic base without curCoords), fixed in 9360da3; after his runs of
   2026-11-30 afternoon his pytest cache lists no failure left (the GUI tests and the morning's
   seven reference entries passed; the last, mrprint's figures, was the test, fixed in 783cb86).
   Left: the click-through. Viewing only (the left flat, group Averages, ROI lV1), one line:
   ```
   python -m mrpytools.gui <example session> --read-only
   ```
   1. ROI > Convert > Convert cortical depth (enabled on a flat or surface base): 'ROI cortical
      depth conversion' (conversionType, referenceDepth, minDepth, depthStep, maxDepth,
      excludeOtherVoxels), then 'Select ROIs to convert cortical depth', lV1. Project through
      depth: lV1 takes the voxels at every depth; ROI > Undo puts it back. Restrict to reference
      depth: only the voxels at the reference depth stay; Undo. On base `*_left_WM`, Restrict
      keeps 986 voxels (MATLAB 963: question (b)). Cancel in the first dialog ends the command.
   2. ROI > Convert > Convert coordinates: 'Select ROIs to convert' (conversionType Convert
      coordinates / Only adopt xform, destinationSpace -- the loaded bases and 'current scan' --,
      a row per ROI with its space): lV1 into 'current scan' -> newROI asks for another name or to
      replace -> the copy in the scan's voxels.
   3. ROI > Show > Set Group: 'Choose ROIs in group' (a checkbox per ROI, all, none, 'begins',
      'contains'): type l + Return in 'begins' -- the ROIs starting with l are ticked and the
      dialog stays open --; OK: only that group is drawn.
   4. File > Base anatomy > Use current scan: 'Choose which frame of 4D file. 0 for mean' -> 1: a
      new current base named after the scan's file (0, the mean of every frame, takes longer).
      File > Base anatomy > Export surface (enabled on a surface base: choose `*_left_WM`): the
      save dialog starts in the session's folder -- **save outside the session**, e.g.
      /tmp/lwm.obj --: a text file of `v` and `f` lines, x mirrored as 256 - x (MATLAB's).
   5. File > ROI > Load from volume directory: the file dialog in the volumeDirectory
      preference's folder (empty: the session's ROIs); choose lV1.mat -> 'Some ROIs are already
      loaded' -> Deal with individually -> newROI's question; Cancel. File > ROI > Import: a note
      that does not wait, then a file dialog for old mrLoadRet ROI files; Cancel.
   6. Edit > Scan > Dicom Info (Cmd-D): 'Dicom parameters', read-only: RepetitionTime 1500,
      EchoTime 22.600000, FlipAngle 65, ... (the scan's dicomInfo, as MATLAB writes it).
   7. Edit > Base Anatomy > Transforms: Paste sform and Copy sform head the submenu (Paste
      first). On anat01_mr_0050 Copy sform, then on `tseries-<date>-<time>` Paste sform: a
      status-bar warning (the pasted matrix implies other voxel sizes, or it is not used until the
      sform code is 1) -- in memory only, not saved. Edit > Base Anatomy > Transforms > sform: the
      4 x 4 grid and sformCode, editable; Cancel.
   8. File > Print...: 'Print figure options' -> OK: a 'Print figure' window -- the flat inside
      its circular mask, white outside (question (e), answered: the masks take the patch's NaN
      outside for black), lV1's smoothed outline with its boxed label, the colour
      bar, the title. Its File menu (in the screen's menu bar while it is in front): Save As...
      /tmp/flat.pdf (vectors) and /tmp/flat.png; Print... (macOS's print dialog; its PDF button
      saves too); Close Window.
   9. Window > New Window: a second window, 30 px down and right, on `*_left_WM` (MATLAB's
      mrOpenWindow: the first anatomy, no analyses, no ROIs). Change its base and scan: the first
      window keeps its own. In the first window start Plots > Calculate Distance (point picking);
      in the second Window > New Window -> 'Another window is in the middle of a command ...' in
      its status bar; Esc in the first ends the picking. The second window's close button closes
      only it (question (a)). Window > New Window again, then File > Quit in the first window: one
      question if anything is unsaved, both close.
   10. Edit > Scan > View in mlrVol (Averages scan 1): 'mlrVol: <file>' (sagittal, coronal, axial)
       and the 'mlrVol coordinates' dialog. Move over the views: X, Y, Z and the value follow.
       Type a Z + Return: the views move and the dialog stays (Esc closes nothing). 'Animate X'
       runs through x (press again to stop). Controls: a Flip button flips at every press
       (MATLAB's first press does nothing), the clip, Display header (a text window). The
       coordinate dialog's close button closes the viewer.
   11. Edit > Scan > Edit Stimfile: "(editStimfile) No stimfiles to load" in the status bar (the
       example session has none).
   Viewing only on the 7T event-related session, one line:
   ```
   python -m mrpytools.gui <7T event-related session> --read-only
   ```
   12. Group Raw, scan 1, Edit > Scan > Edit Stimfile: the 'editStimfile' window (the volume trace,
       every tenth volume numbered, volume 1 in red; the segment traces numbered with the volume
       each trial started in) and the 'Edit Stimfile' dialog. volnum 5: the red line moves; a click
       zooms in twofold, Shift-click out, a double click shows the whole run; Delete volume: the
       later volumes move one back (the axis range kept); Cancel closes both, nothing written.
       Group Concatenation: the dialog's popup lists the ten stimfiles.
   In copies (these save; `cp -Rc <example session> <session copy>`, and the 7T
   copy `<7T copy>` of item 2):
   13. `<session copy>`, Edit > Scan > Transforms > sform: change nothing, OK -> 'Are you sure you want
       to change the sform ...' -> Yes: mrSession.mat saved. Edit > Base Anatomy > Transforms >
       base2scan, OK, Yes: the status bar says the base's change stays in memory until File > Base
       anatomy > Save.
   14. `<session copy>`, Window > New Window; both windows on group Raw, the second on scan 16. In the
       first, Edit > Scan > Delete Scan, scan 1: the second window's scan box reads 15 (the same
       file, renumbered) and it redraws.
   15. `<7T copy>`, Raw scan 1, Edit > Scan > Edit Stimfile: Delete volume, then Save -> the
       question (No preselected) names `Etc/<date>_stim17.mat`, its backup and the file written ->
       Yes: the stimfile rewritten, `<date>_stim17_backup_<backup date>.mat` beside it.
   The dialog gaps' round 1:
   16. In `<session copy>` (since session 12 part 6 a --read-only window refuses the makeFlat click):
       Plots > Interrogate Overlay, makeFlat in
       the interrogator popup, click inside lV1 on the flat: the window 'makeFlat (mrFlatViewer)'
       (the outer surface, the patch in red) and the dialog 'Set parameters for flat patch'
       floating beside the greyed main window; the 3-D window turns with the mouse. Radius 45 +
       Return: the patch shrinks, the name ends in _Rad45.off; x's up arrow: x/y/z snap to the
       surface and the name follows (a short wait cursor); whichSurface Patch: the patch from the
       side, rotate/tilt turn it; patchColoring 'Rostral in red': a top view; 3D Anatomy: slice 127
       with dots; displayROIs with the Inner surface: lV1; close the 3-D window and change a
       popup: it comes back. **End with Cancel** (OK through both dialogs writes a patch into the
       surfRelax folder -- at work the NFS master copy).
   17. `<session copy>`: Analysis > Concatenate Time Series, group Raw, tick projectOutMeanVector (the
       last row), scans 1 and 2; then 'Select source roi(s) from which mean vector will be
       computed' ('Whole scan' first; tick lV1) and 'Select target roi(s) from which mean vector
       will be projected out' (Whole scan): a progress bar, then a new Concatenation scan. In
       group Concatenation, File > Analysis > Load, projectionAnal/projectionAnal.mat: overlays r1,
       r2 and mean_r (cold-hot colours, -1 to 1); Plots > Interrogate Overlay (interrogator
       projectOutMeanVectorPlot), click a voxel: the projection figure in the graph window.
       Cancel in either ROI list ends the command and writes nothing.
   **His answers to questions (a)-(j)** (2026-11-30: "I reviewed all questions and agree with
   your choices"; "Decisions agreed with the user"): kept as the port had them -- (a) a window's
   close button closes only that window; (b) Restrict to reference depth removes only the voxels
   the base shows; (c) positive voxel sizes, the voxel size following a new sform only with code
   1 or 3; (d) Dicom Info's numbers as num2str writes them; (f) Edit Stimfile's redraws show the
   whole run, Save writes only the edited fields; (h) a scan that is a concatenation projected as
   one run; (j) the anatomy makeFlat is given heads its popup. Changed: (e) File > Print's masks
   take a flat's NaN outside for black (`mask_nan` default, `mask_nan=False` / `matlab=True`
   MATLAB's); (i) a concatenation that fails half-way takes out the empty group it made too.
   (g), the graph windows' File menu instead of MATLAB's figure toolbar: enough for now -- he
   named no tool.
2. **GLM_v2 (session 10).** Validated on the Mac on 2026-11-29: the GUI tests and the suite pass,
   and glmv2_check, glmv2plots_check and glmv2tools_check agree with the port ("MATLAB-side
   validation"). Still to do: the click-through below and his questions; optionally
   glmv2plots_check once more (its section N gained 15 num2str probes). The click-through:
   Viewing only, `python -m mrpytools.gui <example session> --read-only`:
   1. ROI menu: Create, Add, Subtract, Combine, Transform, Restrict, ... Transform → expandROI,
      additionalArgs `2,cube` → the ROI list ('All' last, lV1 ticked) → a name (lV1_big): a larger
      ROI; divideROI `2,2,1`, roiSpace Current scan: lV1_001 to lV1_004; `1,disc` grows lV1 in the
      slice plane (MATLAB refuses: documented). The help button shows the function's help.
   2. Plots > Interrogate Overlay, overlay co, then each GLM_v2 interrogator in the popup:
      roiHistogram (click in lV1: "lV1 (602/1572 voxels)"; with ph the x axis runs 0-2π),
      findMaxRoi (a text window), computeTemporalSNR (lV1: "Scan 1: 857 (+/- 10) 92.9 (+/- 30.0)"),
      computeImageSNR (lV1 twice; closing the grey-matter list's window stops it, its Cancel goes
      back to the white-matter list), dummy, roiBaseOverlayPlot (Base `tseries-<date>-<time>` first:
      "ROI anatomy: lV1"; co and ph together: a 2x2 grid whose titles end "[n=...]"; on the flat
      base an error dialog), getMaxRoiHrf ("Wrong type of analysis" with the corAnal).
   3. View > Remove Many Overlays (and Analyses, Base Anatomies): "Select overlays to remove",
      'All' last, the current one ticked; Cancel. Edit > Overlay > Edit Overlay, its 'Set many
      overlays': "Select overlays to modify", the same kind of list.
   In a copy of the 7T event-related session (these save):
   `cp -Rc <7T event-related session> <7T copy>`, then `python -m mrpytools.gui <7T copy>`:
   4. Analysis menu: "GLM analysis (v2)" right after "GLM Analysis". Choose it, group
      Concatenation, design variable location_x_orientation: the dialogs in MATLAB's order (GLM
      parameters, scans, design, statistics; tick "show advanced" for the advanced one, TFCE greyed
      out); in the design dialog the EV names are text fields with +/- rows, and Show Design opens
      two figures -- the experimental design (filled boxes, the legend in its own column right of
      the axes, no light seams between abutting boxes) and the design matrix (column labels turned
      45 degrees below it, no tick numbers, 'Run transitions' dashed). Choosing hrfFslFlobs or
      covCorrection warns "not ported yet" and comes back reset; Cancel goes back one dialog, the
      window's close button ends. OK through: a progress bar with Cancel, then r2, the estimates
      and the P / FDR-adjusted P overlays (saved in the copy's Concatenation folder). Run it again
      and press Cancel during the progress bar: nothing is installed.
   5. glmPlot: Interrogate Overlay, interrogator glmPlot, click a voxel: a 'glmPlot: GLM' window
      (beta and contrast bars, HDR lines with markers and error bars, legends on the right whose
      entries show each line's colour and its markers' colour as drawn) and a '(controls)' dialog.
      'Error bars (voxel)' → 'No error bars' and back; type 2.5 into 'HDR max (voxel)'; click
      inside a shown ROI: a second column; its three error-bar choices; 'Plot the time series...':
      a new window (an ROI's title says how many voxels it averages); untick an EV: the red model
      loses it and its model is subtracted from the black series; close the figure: its dialog
      closes too.
   6. View/Modify Params & Recompute on the GLM analysis: the same dialogs, preset. On the stored
      erAnal: the GLM_v2 dialogs with a deconvolution model; the result replaces the erAnal in the
      view, same name, type deconvAnal (GLM_v2's behaviour).
   7. Analysis > Motion Compensation > Apply MotionComp Transforms: groups MotionComp / Raw /
      MotionComp, motion-compensated scan 1, target scan 1: a progress bar (~20 s), then a new
      MotionComp scan "Full Motion compensation of Raw scan 1: ..." (~500 MB) whose data match
      MotionComp scan 1. Cancel in the motion-compensated list goes back to the group dialog,
      Cancel in the target list back to the motion-compensated list; a list's close button cancels
      the command.
   8. Edit > Overlay > Copy overlay(s)...: 'Choose Scans' (current scan ticked), then 'Choose
      Overlays'; in another group, Edit > Analysis > New Analysis, then Paste Overlay: a scan list
      when the scan counts differ, the overlays named "<name> (from <group>)" and resampled.
   **His questions** (answers change one default or add an option each; docs/differences.md
   has the details):
   - glmPlot's HDR line colours: MATLAB draws each EV's line in the next EV's colour (the black
     baseline takes the first SeriesIndex), while its markers and bars use the EV's own colour
     -- confirmed by his MATLAB run (section F). Kept as MATLAB's (a visible quirk; the legend
     shows both colours). The wave-2 reviewer recommends `consistent_colors=True` as the default
     (line = markers = bars).
   - glmPlot's ROI time series averages every ROI voxel that has an estimate, as MATLAB, not only
     the r2-clipped voxels the column's bars use (the button says "n=6/7"): change?
   - glmPlot's ROI standard error: add MATLAB's commented-out "option 4" (a GLM of the ROI's mean
     time series -- exact under any spatial correlation; option 3 is right only for independent
     voxels)?
   - getMaxRoiHrf's Max Hrf is now in glmPlot's units (the model's peak), so it sits 0.7-3.3%
     above the peak of glmPlot's curve, whose samples each hold one TR of the model and fall off
     the peak (2.2% at TR 1.5 s): acceptable, or match the drawn curve's peak?
   - Saving: a script that computes scans of one analysis with `matlab=True` and others with the
     default merges them under the newer statistics record; refuse that merge too, as a different
     function now is?
   - A `mrpytools check-session` check for scans MATLAB's Apply MotionComp Transforms made from
     within-scan motion compensations (they carry another scan's sform -- misplaced by 5.4 mm in
     the test; the port gives the motion-compensated scan's)?
3. The example data. Done 2026-11-27: the Averages corAnal is MATLAB's again (restored from his
   backup), as the MATLAB check scripts that load it expect. Still open, on the work Mac:
   - **Do not delete** the 7T subject's `surfRelax/*_left_WM_Flat_106_27_84_Rad75.off` (an
     earlier note here called it a stray):
     tests/test_flatmesh.py and test_makeflat.py compare mrPyTools with it as MATLAB's patch, but
     it was rewritten on 2026-11-24 23:54, after those tests were committed, and its
     `#parent_surface` line names a sandbox scratch path (/tmp/fx/...; HANDOFF.local.md): an
     agent's mrFlatMesh run wrote over MATLAB's file (before the data guard existed). Restore
     MATLAB's from the NFS master copy, on the Mac (three commands -- `set FS`, `ls -l`, one
     `rsync -a` --: HANDOFF.local.md, "FreeSurfer subjects"), and run tests/test_flatmesh.py and
     tests/test_makeflat.py. If the NFS copy does not exist, the patch was never MATLAB's: then
     "the 20 MATLAB-made patches" (docs/differences.md, the validation record) are 19, and the two
     tests need another reference.
   - A 0-byte `*_left_WM_Flat_68_91_124_Rad205.off` (2026-11-22) in a doubled subject folder
     inside the example subject's folder (an agent's path mistake; no test uses it; the path:
     HANDOFF.local.md) can be deleted with that folder.
4. **The GUI check (sessions 8 and 9).** The GUI tests pass on the work Mac: all 97 of
   tests/test_gui.py on 2026-11-28 (the 25 of session 9 -- the scene renderer under the main
   window's 3-D views, real mouse events on its canvases, the plugin panel, the registry-built File
   menus -- included), and the whole suite but the section-E test fixed since (the expected
   counts: "Running the tests"). If a 3-D view stays blank all the same -- a surface, the multi-axis
   3-D panel, a viewer, the 3D Viewer, an import preview; vispy logs an OpenGL error -- start the
   window with (one line)
   ```
   env MRPY_SCENE_MESH=vispy python -m mrpytools.gui <example session> --read-only
   ```
   every mesh is then drawn with vispy's own MeshVisual (the same pictures, slower
   recolours: ~24 MB uploaded per overlay change on a hemisphere instead of ~2 MB); tell Claude
   (gui/sceneview.py, "the safety valve"). Notes from the session-8 run: vispy's
   QMouseEvent.pos() deprecation warnings are filtered in pyproject.toml; 33 warnings in
   tests/test_nifti.py + test_combine.py against 13 in the sandbox, not looked at yet.
   **Still to do: the check by hand** -- open the window and try each item yourself; the tests
   cannot judge whether a plot looks right or a dialog makes sense. Window for viewing (it opens on
   the left flat, group Averages, ROI lV1), one line:
   ```
   python -m mrpytools.gui <example session> --read-only
   ```
   for the items that save, a copy of the real folder (`cp -Rc <example session> <session copy>`
   -- of the folder itself, not of the symlink to it (HANDOFF.local.md), which cp would copy as a
   link), then `python -m mrpytools.gui <session copy>`. The surface
   and flat bases name the NFS surfRelax folder (their coordMap.path): at work they read the
   surfaces from there; elsewhere a viewer asks for the folder: the example subject's local
   surfRelax folder (`$MRPY_TEST_SURFRELAX`). An error opens a dialog whose
   Details hold the traceback (also in ~/Library/Logs/mrpytools/mrpytools.log).
   Session 8, viewing only:
   1. Plots > Mean Time Series > Current ROI, Current Scan: window "Mean timeseries, group
      Averages". Plots > Mean Fourier Amp > Current ROI, Current Scan: title with Signal / Noise /
      SNR, a red circle at the stimulus frequency.
   2. Plots > Calculate Distance > Calculate Distance (segments): click 2-3 points on the flat,
      double-click the last: a dialog with the distances in mm (Esc cancels).
   3. Plots > Display EPI Images: a dialog and an image window; step slice and frame, tick
      displayAllSlices (a montage), Animate over frames (press again to stop).
   4. Plots > Flat Viewer: a 3-D window (the folded surface, the patch marked) and a dialog; drag to
      rotate. Then Base popup `*_left_WM` and Plots > Surface Viewer.
   5. Plots > 3D Viewer: lV1 and the voxels of the co overlay inside its clip, in 3-D, with a
      dialog; try Alpha 0.5, roiDisplay Opaque, then rotate (the base slices and ROI lines stay).
   6. Plots > Interrogate Overlay, interrogator searchForVoxel (the field at the bottom right), click
      the image: "Look for voxel"; OK jumps to the volume base and marks the voxel with a dot.
   7. Overlays > Combine/Transform Overlays: coherenceToP with additionalArgs empty, OK: a warning
      and the dialog back with 150.6 filled in; OK, pick co: overlay coherenceToP(co,150.6).
   8. File > Base anatomy > Import surface, `*_left_WM.off` from the surfRelax folder: the dialog
      beside a 3-D preview that follows its choices; Cancel. Same for Import flat.
   9. Edit > Select Plugins: Default and GLM_v2 built in, mlrAnatomy a ticked checkbox (ported in
      session 9), his other MATLAB plugins "not ported"; Cancel.
   In the copy (these save):
   10. Plots > Spike detection, include 1, OK: a progress bar, then a "Spike Detector" figure (four
       panels, a colour bar) and a small dialog; the arrow keys step through the spikes.
   11. Edit > Scan > Copy scan(s)..., Paste Scan (a scan is added), Delete Scan.
   12. File > Export > Overlay to /tmp/co.nii, then File > Import > Overlay of it (a new overlay);
       File > Export > Export Images (writes <session>/Images, shows the montage).
   13. Base `*_left_WM`, interrogator makeFlat, click the cortex, flattenMethod conformal: a
       progress bar, then a new flat base. Its patch file is written into the base's surfRelax
       folder -- at work the NFS master copy, elsewhere the local copy the tests use: delete the
       new `*_conformal.off` afterwards (or skip this item).
   Optional: Motion Correction Matrices on the 7T session's MotionComp group (three panels);
   Import FreeSurfer subject... (the 7T subject's folder); the session guard (the copy
   open in MATLAB and in mrPyTools: New Group in MATLAB, then New Group in mrPyTools -> a question
   naming MATLAB's group; Cancel -> a status-bar warning; Cmd-Q -> the quit question).
   Session 9 (his ~/.mrDefaults.mat selects mlrAnatomy, so the window loads it at start), viewing
   only:
   14. A column right of the image, about a quarter of the window: the Multiple base display panel
       in its top half (etched border, no title): popup `*_left_WM`, MultiDisplay off, Contours
       ticked, the Alpha slider at the right with 1 in the box, Overlay none, Overlay Alpha; no
       plane rows; nothing clipped. Resize: the column keeps a quarter and narrows to ~200 px
       before the window stops shrinking. With Plots > Interrogate Overlay on, moving over the
       image does not widen the window.
   15. View menu: a separator after Remove All Overlays, then Multiple base display (checked):
       unchecking it hides the column and the image widens; check it again.
   16. Base `*_right_WM`; in the panel choose `*_left_WM` and tick MultiDisplay: the left
       hemisphere is drawn too. Drag its Alpha slider and release: translucent on release, the box
       shows the value; with the slider focused the arrow keys step by 0.1, a click in the trough
       by 0.25; typing 2 puts the old value back. Overlay red, then its Overlay Alpha. The colour
       bar is the current surface's.
   17. The surface: hovering fills the readout without lag; dragging turns it and on release
       Rotate/Tilt follow; a drag that ends near its start turns too (no click, no snap back at the
       next slider move); the Rotate/Tilt sliders turn it without a redraw; changing an overlay's
       Max recolours at once; with Interrogate Overlay on the surface does not turn and a click
       runs the interrogator. Tilts beyond 90 now show the brain as MATLAB does.
   18. ROIs on the surface look like MATLAB's: a translucent patch on the faces inside the ROI (no
       halo around it). ROI > Add > Polygon on the surface: clicks add white dots and paths drawn on
       top; a drag turns without adding a vertex; a double click adds one; Esc clears.
   19. The tseries volume: the left hemisphere's contours on the slice (pink WM, blue GM; the
       panel's Contours box, with `*_left_WM` chosen, shows and hides them). Multi: the
       contours on the 2-D panels; readout and clicks in all three panels. 3D: the panel turns
       with the mouse; a multiDisplayed surface is drawn with the slices.
   20. File > Base anatomy: Load, Load from volume directory, Use current scan (grey), --, Export
       surface (grey), --, Import flat, Import surface, Import FreeSurfer subject..., --, Make plane,
       --, Save, Save As.... File > ROI: Load, Load from volume directory (grey), --, Import (grey),
       Import Freesurfer Label, --, Save selected ROI(s), Save Many, Save All.
   21. Make plane (one volume base, the tseries: no dialog): a new current base
       `tseries-<date>-<time>Plane`. Choose it in the panel: the Rotate around and Center rows (X,
       0.0). Click Y: only Y selected, "0" in the box. A click in the rotate slider's trough: 15.0;
       pressing on the thumb without dragging changes nothing; typing 30 + Return turns the plane;
       Center 10 shifts it; choosing another base hides the rows.
   22. File > ROI > Import Freesurfer Label, `<example subject>/label/lh.V1_exvivo.label`,
       then the left GM surface of the example subject's surfRelax folder: a new ROI lh.V1_exvivo on the left
       hemisphere (9,786 voxels; it is not saved unless you save ROIs).
   23. Start ROI > Add > Rectangle, then click MultiDisplay: the tool ends (as for any command).
   24. Optional (one line) -- looks the same, slower recolours:
       ```
       env MRPY_SCENE_MESH=vispy python -m mrpytools.gui <example session> --read-only
       ```
   In the copy (these save): 25. Uncheck View > Multiple base display, quit, reopen the copy: the
   panel comes back hidden, the item unchecked. 26. File > Import > Group, choose a session,
   Cancel: the panel and its View item are still there.
5. **His existing data**: `mrpytools check-session <session>` on sessions with flats imported
   through MATLAB's File > Import flat (affected bases: `mrpytools fix-base-origin
   Anatomy/<flat>.img`, then load `<flat>_originFixed`) and on sessions where MATLAB's Delete Scan
   was used (auxParams shift: reported, not fixed automatically).
6. Optional, his call: tell the mrTools maintainers about the MATLAB errors in docs/differences.md
   (FreeSurfer surface offset, makeFlat's start point, the statistics audit, and now Delete Scan's
   auxParams, coherenceToP, the Import flat menu offset, importTSeries' frame periods).

### MATLAB-side validation (MATLAB R2025b, mrTools on the path, mrLoadRet not running)

README.md has each procedure and each suite's test file (tests/_reference.py lists them: phase0's
is tests/test_session_reference.py, the others tests/test_<suite>_reference.py); the end of every
pytest run lists what is missing. After each script: `python tools/reference_manifest.py --update
<suite>`, then that suite's tests with `--require-reference -rs` (per suite: on the whole suite
it fails while phase0/4/5/motion are missing), and commit the manifest. A reference file made
again on one computer must be copied to the others (or they show it as differing from the
manifest).

- First: `addpath ~/proj/mrPyTools/validation; m = referenceMeta('test', {'x'})` -- mrToolsCommit
  should be 40 hex characters (empty: git is not on MATLAB's PATH).
- **Done 2026-11-29 on the work Mac** (R2025b Update 7, mrTools 987169c094): glmv2_check and
  glmv2plots_check, recorded in the manifest. glmv2: everything agrees -- glmAnalysis end to end
  (30 tests: the 12 box configurations, the ROI runs, and since then the same runs forced into
  three slice blocks and three ROI batches), the core functions, the dialogs' params (3 tests,
  after two test-side fixes: MATLAB's ROI state per case, Recompute's stored stimDuration default)
  and glmPlot (13 tests) once the port followed what section F recorded: the bars' x limits are
  MATLAB's automatic ones (tick-aligned, they depend on the column's width: a one-constant model
  of MATLAB's tick spacing, fitted at section F's window size); plotStims widens the y limits
  one side after the other (the top by 24%); R2025b reads markers back as 'square'/'diamond';
  the HDR line colours are shifted as modelled (each EV's line in the next EV's colour, its
  markers in its own); getEstimates of an ROI with no voxel in the clip does not error (the
  column keeps the voxel's title); `legendString(h>0)` (glmPlot.m:560) does not error but picks
  no EV on graphics handles, so MATLAB's time-series legend and checkboxes have no EV (`matlab=
  True` reproduces it; Show Design's identical line, getGlmEVParamsGUI.m:388, presumably the
  same: the port names the EVs, docs/differences.md). glmv2plots: the numbers agree; the
  failures were the test (loadScan's command-window lines in MATLAB's text), the recording
  (R2025b's Visible is an OnOffSwitchState object, which the MAT reader cannot decode: the script
  now saves char(...)) and one port bug -- mlab.num2str padded a column for a minus sign that
  MATLAB's int2str does not ('-24 -121  -77'; it also renamed eventRelatedGlm's contrast
  overlays: 'c 1 -1' now, as MATLAB, was 'c 1  -1').
- glmv2plots_check made again on 2026-11-29 (09:59, recorded): the Visible fix works; its
  section N (num2str of 33 probes) showed the two num2str rules above, fixed.
- glmv2tools_check made on 2026-11-29 (11:25, his third try, recorded in e6a0ad0: the mrErrorDlg
  stand-in let it finish): everything agrees but one documented difference -- quoted text in ROI >
  Transform's arguments fails in MATLAB (str2num gives [] for text, parseArguments quotes it
  again); the port passes the text, and the test skips that case.
- roimenu_check made on 2026-11-29 (21:34, his run, recorded in the manifest): its 6 tests pass
  -- ROI > Convert (26 conversions, the dialogs), convertROI and Set Group agree with MATLAB.
- **Done 2026-11-30 morning on the work Mac** (R2025b Update 7, mrTools 987169c094, mrPyTools
  f6a8a53; recorded in the manifest): mrprint_check (its parts A and B pass, 4 tests; part C, every mrPrint figure, never ran in
  MATLAB -- found later that day, made again at 18:14 below), mlrvol_check,
  flatviewer_check, editstimfile_check -- their failures fixed in 226e081, all pass now: MATLAB
  R2025a+ draws default-coloured lines in the 'gem' palette ([0.066 0.443 0.745], [0.866 0.329
  0], ...: the car trigger line; getMaxRoiHrf's two lines confirm it) -- mlab.COLOR_ORDER, one
  place for every port site; R2025b draws editStimfile's figure at 559 x 481 whatever its saved
  position says; the automatic y limits allow 4 intervals in the two-row figure and 1 in the
  seven-row one (one interval: the data's own range); mlrVol's second row, after
  displayInterpolated and setToIdentity, was redrawn outside the figure the script harvests (the
  overlays match the port pixel for pixel); MATLAB's adjustAlignment works on its {} (no
  error); flatviewer: with YDir 'reverse' MATLAB reports camera up [0 -1 0] for the picture the
  port draws -- the view-state model agrees with MATLAB at every recorded step.
- **Done 2026-11-30 afternoon** (mrPyTools cd97c89; recorded in the manifest): filemenu_check and
  projection_check, after cd97c89 replaced `fopen('all')` (an error since R2025a) with
  openedFiles. Four failures, fixed in 765e537: projection's warped case (MATLAB's warpAffine3
  moves an edge point in by 1e-8 -- now reproduced, the data agree to the bit) and its legend's
  trailing blank; filemenu's pixdim(6:8) (the test session's own) and two dicomInfo cases that
  read scan 2's leftover auxParam in MATLAB (the script clears it now). filemenu's part A was
  skipped: MATLAB's readdicomheader failed on the dump's CRLF line (now a crash case; the dump is
  also read line by line).
- **Done 2026-11-30, 14:33** (mrPyTools 4531e74, recorded): filemenu_check made again -- all 12
  tests pass, part A whole and line by line, the three crash dumps, 'none' and the blank-dump
  case included (details: "Session 11, part 3").
- **Done 2026-11-30, 18:14** (recorded): mrprint_check made again, after its part C (every
  mrPrint figure and dialog) had never run -- part B deletes its view, the only one, and
  deleteView then clears MLR, so part C's mrOpenWindow from the temporary folder found no
  session (its tests skipped with "Dot indexing ...", which the morning's report missed). The
  script makes MLR again from the session first and records each part's error stack. All 7
  tests pass: every printed image equals MATLAB's to 3.3e-16 (details: "Session 11, part 3").
  Nothing of session 11 is left to run in MATLAB.
- **Optionally**, with mrLoadRet not running, after `addpath(genpath('~/proj/mrTools')); addpath
  ~/proj/mrPyTools/validation`: `glmv2plots_check('<example session>',
  '<7T event-related session>')` once more
  (section N gained 15 probes: large whole numbers in arrays, non-integer arrays with Inf), then
  `--update glmv2plots` and tests/test_glmv2plots_reference.py tests/test_mlab.py.
- Done 2026-11-28 on the work Mac (R2025b Update 7, mrTools 987169c094): anatomy_check (the
  mlrAnatomy port; `anatomy_check('<example session>',
  '<example subject>/surfRelax')`), recorded in the manifest. All 56 contour sets
  agree bit for bit (numpy's solve gives MATLAB's mldivide here; the tests would still compare the
  geometry within 1e-9 and the chaining on MATLAB's own points if a platform differed); section E
  showed that a uicontrol writes a number given as its String with '%g', not num2str's text as
  the panel model assumed, and that num2str keeps at most 16 significant digits: both fixed, all
  11 tests pass.
- Done 2026-11-27 on the work Mac (R2025b Update 7, mrTools 987169c094): plots_check, spikes_check,
  combine_check, export_check, render3d_check, recorded in the manifest. The first comparison
  failed in 5 tests, none a port error in the numbers: a multi-line title MATLAB returns as a
  cell of lines; imwrite's Orientation tag and SHORT StripByteCounts (io/tiff.py now writes
  imwrite's file byte for byte); MATLAB's montage resizing to the screen since R2018b (kept at
  full resolution here, documented); betainc refusing NaN (reproduced). All 8 present suites now
  compare and pass with --require-reference.
- Missing: phase0 and motion (made and compared in earlier sessions, on another computer; the
  files are not on the work Mac -- if a computer has them, `--update phase0 motion`; motion's
  comparison of 2026-11-21 predates warpAffine3's edge move of 765e537, so compare it again);
  phase4 and
  phase5 (never run). phase0 first needs, in the venv, one line:
  `mrpytools roundtrip <example session> /tmp/mrpy_phase0_copy` (the folder phase0_check reads);
  phase4 runs twice (README.md).
- Optionally re-run phase1, phase2 and glm so the manifest records the mrTools commit.
- Load files written by mrPyTools in mrLoadRet (never checked for analyses): corAnal.mat,
  erAnal.mat, glmAnal.mat, GLM_v2's glmAnalStats/<name>.mat (with glmPlot on it) and a Recompute's
  deconvAnal, Combine/Transform overlays (they carry params.mrpytoolsStatistics), a
  saved surface base, makeFlat flats (`_conformal` / `_distance`), the exported NIfTIs, a plane
  base (Make plane) saved with File > Base anatomy > Save, and mrLastView.mat's viewSettings.panels
  (MATLAB's mrOpenWindow should hide a panel mrPyTools saved hidden); since session 11 also a
  stimfile saved by Edit Stimfile (MATLAB's editStimfile and getStimvol on it), an image saved
  from View in mlrVol (with its .mat), ROIs made by ROI > Convert and File > ROI > Import, and
  mrSession.mat after the Transforms dialogs.

### Development candidates (roughly in the order they'd pay off)

0. **pRF (v2): more speed, then model comparison** (session 13's review ranked these after what
   it did). Speed: a batched Jacobian for 'levenberg-marquardt' (its n+1 finite-difference
   evaluations as one matrix product through the lean objective: 1.7-2.3x on LM, measured on a
   prototype); a two-pass workflow (prefitOnly, then the nonlinear fit only for voxels above a
   prefit-r2 threshold: 2.5-5x when 20-40 % are kept; the others keep the prefit's values);
   voxel-lockstep batching of the optimizers (each voxel keeps its exact sequence of points, the
   evaluations of B voxels grouped into one product: ~3x more, an estimate; 1-2 weeks, rewrites
   fminsearch/fminsearchbnd/lsqnonlin's control flow); opt-in switches that change numbers, recorded
   in the analysis params (a 2x down-sampled stimulus 2.3x with ~0.05 deg shifts; looser
   nelder-mead tolerances 1.4-2.1x); a switch for the zero-pixel pruning alone (bit-identical
   nelder-mead ends with an aperture at 1.5-2.2x instead of 2.4-3.5x). Whole-brain estimates on
   his Mac after session 13 (20 workers ~9x one; synthetic voxels, a third good / weak / noise):
   gaussian nelder-mead ~10 ms/voxel before (500k voxels ~1.5 h), about half to a third with the
   lean objective -- his re-run of tools/prf_bench.py (Open items 0000) gives the real figure;
   divNorm stays hours. **Model comparison across rfTypes** (his eventual goal, 2026-12-03): the
   fits save r2 per voxel; with the series length and each model's free parameters (plus the
   scale and offset) that gives AIC/BIC under Gaussian residuals -- but the concatenation's
   detrending and high-pass filter remove degrees of freedom and the residuals are
   autocorrelated, so AIC/BIC would be overconfident; cross-validation across runs (fit on some
   runs, r2 on the left-out ones: pRFGUI's crossval, which MATLAB uses only in the cluster split
   runner) is the more robust route. **Proposal written 2026-12-04 at his request:
   notes/08_prf_model_comparison.md** (cross-validated prediction across runs as the primary
   criterion -- 4 balanced folds, cvR2 with the training amplitude, the HRF chosen on training
   data, per-run sign-flip tests within a subject and random effects across subjects --, a
   model-recovery simulation with his stimulus first, whitened AICc/BIC and random-effects BMS as
   cross-checks; five decisions for him at its end). **Session 14 part 5**: his decisions taken,
   crossval.py and the V1 truths built; divNorm with the library has poles (notes/08's last
   section) -- the simulation follows his choice of divNorm (Open items 0000a). Since session 14 'gaussian' and 'gaussian-elliptical'
   are an exactly nested pair (R = 1 is 'gaussian' bit for bit): the natural first comparison --
   and Silson et al.'s own (their correction compared variance explained, t(11) = 2.10) --; the
   simulation tool's circles give the null distribution of the elliptical model's gain for a
   stimulus. Elliptical follow-ups: rewrite the AFNI paragraph from his run (Open items 0000 (a));
   optionally restart nelder-mead-bnd when it ends on sigmaRatio's bound (halves the weak-ellipse
   collapses for ~25 % more evaluations); a MATLAB model file (pRF_elliptical.m) only if he wants
   MATLAB's pRFPlot/Continue to read these analyses (it would need his gru pRFFit's prfModel).
   HRF-library follow-ups (session 14 part 3): skip the re-check below an r2 (it refits noise
   voxels for nothing); for models that convolve after their nonlinearity each (grid point, HRF)
   response is a linear map of the grid point's drive -- using it would shrink the joint prefit
   ~10x (memory and the per-voxel choice: 19.6 -> ~3 ms at 1,244 frames), a driver change; the GUI
   process keeps the 0.76 GB joint prefit during the fits (could be released after the workers'
   files are written); the workers could return optim_info (refit counts) and per-voxel times;
   pRFFit's getModelResponse could take an arbitrary kernel (the simulation tool swaps a library
   kernel temporarily for its SPM truths).
1. **The rest of the dialog gaps** -- ROUND 2 DONE in session 12 (cubic/spline, the Average and
   Motion Compensation dialogs with the crop picker, Combine's baseSpace/exportToNewGroup; see
   "What session 12 did"); what is left of it: Apply MotionComp's frame-by-frame output write, the
   interp_check / combinebase_check results. The text below is the pre-session-12 list, kept for
   its details (his decision of 2026-11-29: "after the menu items"; round 1
   -- Concatenate's projectOutMeanVector and makeFlat's 3-D viewer -- done in session 11 part 2):
   options inside ported dialogs that are refused or typed instead of drawn (docs/differences.md
   rows say where each stops). Analysis > Motion Compensation: the 'cubic' and 'spline' warps
   (NotImplementedError now; MATLAB's interpn) and motionCompGUI's crop region drawn on the image
   (six typed numbers now) -- the dedicated figure GUIs of Average and Motion Compensation
   (averageTSeriesGUI, motionCompGUI's per-scan table; mrTools 987169c094 has no
   concatTSeriesGUI) could come with it; Combine/Transform Overlays' baseSpace and
   exportToNewGroup (flat maps: resample to the flat's base space, combine, project back or export
   to a new group; the checkboxes are disabled now). Left out by his decision: Concatenate's tSense
   notch from the GUI. A check script where MATLAB can make references (motion_check's suite is
   missing on the work Mac: re-make it then), and the usual implement / review / fix loop. Small
   ones that fit in: 'cubic' / 'spline' interpolation for Export, importOverlay and mlrVol
   (render/imgproc.py interp3 has nearest and linear).
2. GLM_v2's later steps (his "core first" decision; each a dialog option that now warns "not
   ported yet"): correlated-noise correction (covCorrection: GLS with the noise model the
   effective degrees of freedom already build), spatial smoothing, saturation (nonLinearity)
   correction, bootstrap tests and intervals, TFCE, hrfFslFlobs (needs FSL's basis files);
   permutation tests error in MATLAB itself (computeRandP undefined). Also: the statistics record
   per scan (scanParams) rather than per analysis, so that a merge keeps each scan's; the
   remaining plain lists that MATLAB asks with selectInList (grep select_from_list); moving the
   ROI menu's other items (Combine, Restrict, Undo, Remove, Find Current ROI) into the /ROI
   registry section (notes/05's rule); Cancel and background running for the motion compensation
   commands (Apply MotionComp Transforms' temporary-file pattern).
3. DONE (session 12 part 5): pRFv2 -- his choice of the three. Left of it: his MATLAB runs and decisions (Open items 00).
   (Old note:) pRF as a plugin. His MATLAB has pRF, pRFNext and pRFv2: ask which. Agree the validation rule
   for non-deterministic fits first (notes/07).
4. FreeSurfer's mris_flatten as a fourth flattening method (one registration in
   flatmesh/methods.py; FreeSurfer is installed on the work Mac).
5. Clean-ups the session-8 and session-9 agents suggested: one helper for the overlay colour-range
   rules (render/overlay.py and plot/render3d.py duplicate them); roi/draw.py's _flat_mask_space vs
   render/basespace.py; select_scans out of plot/plots.py; brighten into mlab; the other num2str
   copies (analysis/stimvol.py, reconcile._num2str) onto mlab.num2str; core/paramsinfo.py ignores
   'enable=0' and gui/paramsdialog.py a checkbox's 'editable'; a `close_if_last` option for
   delete_view; `mrpytools check-session` could report scans whose frame period differs from their
   file's header (what MATLAB's importTSeries left behind); Export for Analysis writes MAT v7
   where MATLAB writes v7.3 (an HDF5 writer needs h5py, a compiled package: his decision); the 20
   warnings the work Mac shows in tests/test_nifti.py + test_combine.py beyond the sandbox's 13
   (numpy 2.5 / macOS libm; not looked at: `python -m pytest tests/test_nifti.py
   tests/test_combine.py -q -W ignore::UserWarning` lists them).
   From session 9: the main window's own sliders (Scan, Slice, Gamma, Rotate, Tilt, Min/Max,
   Alpha) still jump to a click in the trough on macOS where MATLAB steps -- the panel's
   PanelSliderStyle (gui/paneldock.py) could serve them, his call; a multiDisplay surface's overlay
   is recomputed at every slice step of the multi-axis view (~22 ms: an overlay memo keyed on the
   clamped slice would make a step ~37 ms); with the panel shown at the default 1180 px width
   long Base/Magnet readouts are cut until the window is widened (a wider default?); ROI patches
   for type-3 (mlrLife) surfaces, as MATLAB, none.
6. notes/07 open points: view_get's overhead and the clip min/max computed twice; renderer stages
   before any GPU work; an import-direction (layering) test; colormaps in the registry; an
   overlay-level Merge guard; viewGet's reads of GUI widget state (gui_state) moved onto the view.
7. Phase 7 polish (PLAN.md §4).
8. mrAlign follow-ups (after his Mac/MATLAB runs, Open items 0): what the three reference files
   show (the guessed MATLAB behaviours); speed of the fine alignment (8-14 s per iteration on the
   real pair in the sandbox: a dedicated trilinear interpolation would save ~1.5 s, the intensity
   correction's convolutions another chunk); MATLAB_CHAR_SIZE once measured; MATLAB's mutual-
   information registration is not ported (unreachable in MATLAB: no menu item, 'not yet
   implemented'); robust_mest could share est_motion3's block solver; two copies of estFilIntGrad
   (analysis/registration.py, align/numerics.py: 4e-16 apart) could become one.

## How we work (validated in sessions 7 to 11)

- **Fable sub-agents implement, independent Fable reviews check, the main session integrates.**
  The user asked for Claude Fable (the Agent tool's `model: "fable"`) wherever possible; if that
  model is not offered, use the strongest available and say so. Session 8's loop: two implementation agents per wave on disjoint files (general-purpose,
  `model: "fable"`; 35-65 min, 500-800k tokens each), then a read-only review per step (`Plan`
  type, `model: "fable"`, given the MATLAB files; 15-30 min), then fixer agents per file area.
  Every review found real problems (10-23 findings each, including data-safety bugs and two
  statistics errors); reviewers sometimes misdiagnose, so fixers verify each finding first.
  Session 9 ran the same loop with a Qt-free wave, then the GUI wave, reviews running in parallel
  with the next implementation (read-only, told which methods another agent is editing), and a
  checkpoint commit after each step that passed the whole suite. For a GUI review, give the
  reviewer the files as they were before (git show into a scratch folder: agents cannot run git)
  and the diff.
  Session 10 (GLM_v2): wave 1 Qt-free (4 implementers, 4 reviews, 4 fixers), wave 2 the driver,
  glmPlot and the figure/GUI pieces (3, 3, 3). Decisions a review raises that change what a
  scientist reads go to the user with a recommendation (AskUserQuestion; he answered the four
  statistics questions at once); smaller ones the main session decides and records here as
  "open to his veto". Fixers sometimes go beyond the brief (session 10: one ported GLM_v2's
  Copy/Paste Overlay, another moved a legend): their reports say so, and the main session checks
  that part against MATLAB before committing.
  Session 11 (the menu round): three waves of two implementers on disjoint features, each wave's
  two reviews started as soon as its implementers finished (one review per feature, given the
  MATLAB files and the port's files), two fixers, then the whole suite and a commit; the next
  wave's implementers ran while the previous wave was reviewed. Shared GUI files
  (gui/mainwindow.py, gui/paramsdialog.py, tests/test_gui.py) were split by region in the briefs.
- **Briefs** state the goal, the files the agent owns and those it must not touch -- for shared
  files, the region ("append at the end of tests/test_gui.py", "insert before the Guard section of
  docs/differences.md") --, the MATLAB sources, what is already validated, the rules and the report
  wanted. Agents report the edits they need in files they don't own (a Suite line in
  tests/_reference.py, README rows, test expectations that change when a placeholder is enabled);
  the main session applies them, runs the whole suite and commits per wave with a sectioned
  message.
- **Rules every sub-agent brief needs**: no git at all (any git command can leave a
  `.git/index.lock` that only allow_cowork_file_delete can remove); never touch the NFS path;
  commands are cut off at ~180 s, so tests file by file; **each agent runs the test script with its
  own TMPDIR** (the script deletes every pytest temp dir under $TMPDIR before and after a run);
  **never write into the example data, also not from ad-hoc scripts** (cor_anal, save_analysis,
  the drivers and makeFlat save by default); ad-hoc scripts and their files go into the agent's
  own TMPDIR, never the repository (session 11 found a stray tiny_stim01.mat in its root);
  ~3.9 GB RAM shared by all agents; Python 3.10.
- **Validate against MATLAB's own output first**: a stored analysis or file in an example session
  is a complete reference. Otherwise a check script that calls mrTools' own functions and saves
  `validation/reference_<suite>.mat` with `save(f,'ref','-v7')` and `ref.meta =
  referenceMeta(mfilename, {args})`, never one that runs an analysis driver (which would write into
  the session); register the suite in tests/_reference.py and README.md.
- **The GUI cannot run in the sandbox.** GUI work ends with the user's `python -m pytest -m gui
  tests/test_gui.py -rs` plus a click-through list. The GUI test fixture fails a test whose
  callbacks raised. What can run here since session 9: vispy rendering (tools/sandbox_gl, "Claude
  sandbox notes") -- a scene renderer change can be checked pixel for pixel and upload for upload
  -- and the logic of Qt code through a fake PySide6; neither proves real Qt behaviour (events,
  focus, styles, layouts), so GUI tests still have to run on the Mac.
- **"Done" includes the GUI entry point**: say how a feature is reached in the window, or that it
  is API-only.
- **Commands for the user** (shell lines he pastes into tcsh): each must be harmless if it is cut
  at any space or line break -- one source per `cp` / `rsync` / `mv`, the destination last, `cp
  -n` (never overwrite), no wildcard that can expand to two files of the same folder, never a
  command wrapped over two lines in a message or this file, no `rm -rf` on a path that a cut could
  shorten; copies into a NEW folder (`mkdir` without -p). Why: on 2026-12-01 Claude's
  `cp <example session>/.../anat01_mr_0050.* <example subject>/.../*_mprage_pp.* /tmp/mralign/`
  was split after its first wildcard (this file printed it on two lines), which ran `cp
  anat01_mr_0050.mat anat01_mr_0050.nii` in his example session (restored from his backup).
  The data's folders appear in this file's commands as placeholders ("Start here", step 3): put
  in the real path (HANDOFF.local.md) before giving him a command -- never a placeholder (in
  tcsh, `<` and `>` redirect).
- Every deviation from MATLAB goes into docs/differences.md.
- The package uses numpy only (its own MAT-file layer, griddata, sparse solvers, Dijkstra, special
  functions): scipy is a compiled package the sandbox cannot get. Tests use scipy for a few
  cross-checks when installed. Ask the user before adding a compiled dependency.

## Decisions agreed with the user (don't re-ask)

- Python + PySide6 desktop app; vispy for 2-D slices and surfaces (no PyVista).
- Read **and write** mrTools session directories so MATLAB keeps working on them.
- Scope is set session by session; GLM_v2's core is ported (session 10), every menu item
  (session 11); the dialog gaps are next (his decision), pRF the next big candidate.
- GUI = mrLoadRet **as modified by GLM_v2**: same controls and rows, Qt layouts, native macOS
  look; **coordinate readout always visible** (clicks run the interrogator only when Interrogate
  Overlay is on). Shortcuts: mrLoadRet's Ctrl+key as Cmd+key, except Cmd-Q = Quit (Contiguous
  Voxels = Cmd-Option-Q) and Cmd-W = Close Window (Subtract Polygon = Cmd-Shift-W).
- Scripting API: `view_get(v,'curScan')` with MATLAB names and 1-based numbers, snake_case aliases.
- **MATLAB bug policy**: keep visible quirks; fix crashes and data errors. The test is "does it
  change a number a scientist reads off a plot or an overlay?" The user reads the MATLAB source
  critically and will challenge a reproduced "quirk". For data errors with real consequences:
  **fix by default, keep a switch that reproduces MATLAB, and provide a tool for existing data**
  (`fix_freesurfer_offset` + `mrpytools fix-surface-offset`; `fix_start_point`; Delete Scan's
  auxParams + `mrpytools check-session`; `fix_menu_import` + `mrpytools fix-base-origin`).
- What the user sees should match his MATLAB as it runs (flats use matlabPyrTools' blur.m, which
  his path picks; by this rule the 3D Viewer uses MATLAB's colour scaling by default --
  `colors='main window'` gives the main window's -- a main-session call, open to his veto).
- Interactive plot windows extend FigureSpec, driven by modeless params dialogs, all logic
  Qt-free -- not bespoke Qt windows (2026-11-25); 3-D windows follow the same idea (the scene spec).
- makeFlat's distortion readout: a checkbox, off by default (2026-11-25).
- FreeSurfer binaries are not required (mri_convert is done in Python). An optional feature may
  call FreeSurfer when it is installed (the mris_flatten idea).
- The architecture (notes/07, notes/05): MATLAB-behaviour helpers in `mlab`; anything the core asks
  of the user through `mlr.ui`; an analysis, interrogator or menu command is one registration in
  `plugins/`; analyses run as prepare/compute/install with compute in the background; tests run
  with stored arrays read-only (strict mode).
- The mlrAnatomy port (2026-11-28, his answers): the fascicle controls are not ported (only
  PluginAlt/mlrLife makes fascicle bases); File > ROI > Import Freesurfer Label runs mrUtilities'
  mlrImportFreesurferLabel (MATLAB's plugin item only prints 'Not yet implemented'); **one 3-D
  renderer**: the main window's 3-D views draw scenes (gui/mainscene.py) with gui/sceneview.py,
  as the viewers and the 3D Viewer do; the panel is docked on the right of the main window as
  MATLAB's, toggled by its View menu item, built on a Qt-free model of mlrAdjustGUI's panels
  (core/panels.py).
- Main-session calls of session 9 under the bug policy, open to his veto (docs/differences.md):
  the current base's colour bar where MATLAB leaves the last multiDisplay base's
  (`matlab_colorbar=True`); refreshMLRDisplay.m:1073's GM contours only with WM contours kept
  (`gm_requires_wm=False`); ROIs on surfaces drawn as MATLAB's patches (no halo); the multi-axis
  3-D panel's true proportions and pixel-centred slice textures (invisible on his data); MATLAB's
  slider trough semantics for the panel's sliders (not yet the main window's); the Base anatomy
  imports, Make plane and Import Freesurfer Label disabled while an analysis computes, like every
  registry command.
- The GLM_v2 port (2026-11-28, his answers): **"core first"** -- glmAnalysis with its dialogs,
  every design option, hrfDoubleGamma / hrfBoxcar / hrfDeconvolution, OLS, contrasts with T and F
  tests, FDR/FWE, the overlays, glmPlot, Recompute; later: covCorrection/GLS, spatial smoothing,
  nonLinearity correction, bootstrap, TFCE, hrfFslFlobs. **Both Analysis menu items**: "GLM
  Analysis" (eventRelatedGlm) and "GLM analysis (v2)" (MATLAB with GLM_v2 relabels glmMenuItem, so
  eventRelatedGlm has no item there: a documented deviation). **All the other GLM_v2 parts now**:
  the eight interrogators, ROI > Transform, Apply MotionComp Transforms, mrSliceExport (session 8's
  Export Images).
- GLM_v2 statistics (2026-11-28, his answers; all "fix by default, `matlab=True` reproduces
  MATLAB"): effective degrees of freedom from the per-run preprocessing (Satterthwaite) for the T
  and F tests of a concatenation; roiBaseOverlayPlot's modified t-test (Clifford-Richardson-Hemon
  / Dutilleul) in every scatter panel; getMaxRoiHrf's amplitudes in glmPlot's units; the
  'Multiple-stage Step-up' overlay as adjusted p.
- Main-session calls of session 10, open to his veto (docs/differences.md): stimCell2Mat's events
  no longer spill into the next run; expandROI's sphere and disc include distance r (`<=`, as the
  cube fix and strel); GLM_v2's Recompute takes over erAnal and eventRelatedGlm analyses (GLM_v2's
  own behaviour: "GUI = mrLoadRet as modified by GLM_v2"); Recompute keeps the statistics an
  analysis records; saveAnalysis' Merge refuses another function's analysis
  (`fix_function_mismatch=False`); glmPlot keeps MATLAB's shifted HDR line colours
  (`consistent_colors=True` -- his question, Open items 2), draws no legends when the clicked voxel
  has no estimate (as MATLAB), combines an old analysis' HRF components with 'Or' (the statistics
  dialog's default) and titles an ROI's time series with the number of voxels it averages; Show
  Design's legends in panels of their own beside / below the axes, as MATLAB's; Copy/Paste Overlay
  as GLM_v2's (scans chosen, resampled into another group's scan space); Cancel in Apply MotionComp
  Transforms' and computeImageSNR's lists goes back as MATLAB's, the close button cancels.
- The menu round (2026-11-29, his answers): port **every remaining menu item, all four groups in
  one round**, in this order -- the ROI menu (Convert cortical depth, Convert coordinates, Show >
  Set Group); the small File/Edit items (Use current scan, Export surface, File > ROI > Load from
  volume directory / Import, Dicom Info, GLM_v2's Copy / Paste sform); File > Print and Window >
  New Window; Edit Stimfile and View in mlrVol. **The dialog gaps after the menu items**, as the
  following round (Development candidates 1).
- Main-session calls of session 11, open to his veto (docs/differences.md; his questions (a)-(g),
  answered 2026-11-30 -- below --, were the ones that change what he sees most): the fixes by default with their
  switches (Restrict's shown voxels; surfaces' dims; `MATLAB_PIXDIM_SIGNS`; the voxel size
  following an sform only with code 1 or 3; Dicom Info's num2str; mrPrint's ROI labels, colour bar
  labels and NaN mask; `MATLAB_OTHER_VIEWS`; mlrVol's canonical magnet, extra spaces, header
  rotation, crop sform, Swap / Flip, shiftY / shiftZ; Edit Stimfile's traces from the file's time
  base; `MATLAB_PLANE_SURFACE_DIMS`); modeless dialogs keep Return in their text fields and ignore
  Esc, as MATLAB's (which have no key handler) -- Esc no longer cancels mlrVol's Controls, 'Look
  for voxel', Edit base info or the viewers' dialogs, which are modal in MATLAB; in modal dialogs
  Return in a field with a callback runs it and stays; out-of-range edits put the old value back;
  New Window opens 30 px from the asking window, the other windows resync after menu commands,
  busy windows refuse session commands, one analysis at a time; mrPrint's upsampling edges as his
  Apple-Silicon MATLAB computes them and a 4096 x 4096 memory guard; the Transforms dialogs keep
  unedited numbers exactly (MATLAB rounds to 6 decimals); Edit Stimfile's Save question with No
  preselected and its Export to a MAT file (there is no base workspace); mlrVol's Save guard and
  its two-volume mode as API only.
- The dialog gaps' round 1 (2026-11-29, his words): "adding the projectOutMeanVector filter to
  Concatenate tSeries. We can leave out the tSense notch. After that, work on the makeFlat 3-D
  viewer", with Fable agents (the Agent tool's `model: "fable"`).
- Main-session and fixer calls of round 1, open to his veto (docs/differences.md; his questions
  (h)-(j), answered 2026-11-30 -- below): projectOutMeanVector's fixes by default with `matlab=True` (warped
  scans in the base scan's grid; the ROI write-back; a NaN or empty source mean stops the run;
  rollback on any failure half-way; script params without projectOutMeanVectorParams refused);
  mrDispOverlay's interrogator rule as MATLAB's (`fix_interrogator=True`); the Fortran-order /
  in-place memory savings (bit-identical); makeFlat's viewer floating beside the window as the
  import previews do, 'Find file' asked after OK (MATLAB's field indices overwrite other fields),
  reopening a closed viewer window (MATLAB errors), a mouse turn shown in the rotate/tilt rows at
  the next edit, the view-state model until flatviewer_check part C answers.
- Main-session call of 2026-11-30, open to his veto: MATLAB's default colours in the port follow
  his MATLAB (R2025b): the R2025a+ light-theme 'gem' palette (mlab.COLOR_ORDER;
  COLOR_ORDER_R2014B kept for reference).
- Main-session calls of 2026-11-30 afternoon, open to his veto (docs/differences.md): warpAffine3's
  'linear' moves an edge point in by 1e-8 as myCinterp3.c does (invisible; it makes the warped
  data agree with MATLAB's bit for bit), while its single-slice failure (all badVal) and its NaN
  from a neighbour of weight 0 stay fixed, without a switch; `read_dicom_header(matlab=True)`
  raises where MATLAB's eval fails on a CRLF text value and where no line is read.
- Session 11's questions (a)-(j), his answers of 2026-11-30 (he agreed with Claude's leanings):
  kept -- New Window's close button closes one window (a), Restrict removes only the shown voxels
  (b), positive voxel sizes and the code 1/3 rule (c), Dicom Info's num2str (d), Edit Stimfile's
  whole-run redraws and its Save of the edited fields (f), a concatenation projected as one run
  (h), the given anatomy first in makeFlat (j); changed -- mrPrint's masks see a flat's NaN
  outside (e: `mask_nan` default; `mask_nan=False` / `matlab=True` MATLAB's), a failed
  concatenation takes out the empty group it made (i); the graph windows' File menu is enough
  for now (g).
- Session 12 part 1 (2026-11-30, night): he said "continue" and agreed the Fable loop ("use the
  most advanced Fable agents, as before"); with no item named, Development candidates 1 (dialog gaps
  round 2) was done. Calls open to his veto: "What session 12 did" (cubic/spline unverified until
  interp_check; Slice Time Correction (only) shows the Full Motion Comp dialog since motionCompGUI
  cannot start in mrTools; Combine's baseSpace fixes with `matlab=True`; a same-name overlay
  refused).
- **mrAlign** (2026-11-30, his words before sleeping): "While I am asleep, could you create a full
  port of mrAlign? Again, please use Fable agents." Ported in full overnight (session 12 part 2):
  a program of its own (`python -m mrpytools.align`), every menu and control of mrAlignGUI.fig,
  the bug policy as everywhere (fixes by default, `matlab=True` reproduces MATLAB where a number or
  a file changes). The calls made without him are listed in "What session 12 part 2 did" (last
  bullet) and docs/differences.md "mrAlign": all open to his veto.
- His answers of 2026-12-01 afternoon (session 12 part 4; each his choice of Claude's
  recommendation): **spline interpolation of data that hold a NaN falls back to linear** -- exactly
  what the same function gives for 'linear', with a warning "(interp3) Data with NaN interpolated
  with 'linear' instead of 'spline' (MATLAB's spline would drop every slice holding a NaN;
  matlab=True reproduces it)" said at most once a minute per text
  (render/interpn.py `SPLINE_NAN_REPEAT_SECONDS`); `matlab=True` or
  `render.interpn.MATLAB_SPLINE_NAN = True` give MATLAB's dropped slices; **cubic keeps the port's
  zero-weight skip** (MATLAB's NaN halo with `matlab=True` / `MATLAB_CUBIC_NAN`); **every
  auto-scaled image window uses MATLAB's automatic colour limits**, a constant image mid-grey
  (plot/figure.py: `Image(clim=None)` = `auto_clim`).
- **pRF (v2)** (2026-12-01, his words and answers): "I don't want to port the main pRF analysis.
  Instead, I want to port version 2, which is currently a plugin" (gru/plugins/pRFv2), with Fable
  agents; scope "Core + Levenberg-Marquardt" (no cluster splitting); stimulus images saved and
  drawn ("Both"); validation on his retinotopy session
  (the 7T retinotopy session, read only); fits checked "exact model, derived
  tolerance" (model time courses, HRFs, prefit grid and objective to rounding, the same prefit
  point, parameters and r2 within derived tolerances, parameter recovery on synthetic data).
- **His six answers of 2026-12-02** (session 12 part 6; asked again after an accidental 'go back'
  rewound the conversation; each but the first his choice of Claude's recommendation):
  (1) **'gaussian-DoG-CSS' runs pRF_DoG_CSS.m** (MATLAB's pRFv2 runs pRF_divNorm for it, prfModel's
  catch-all): `models.DOG_CSS_MODEL = "pRF_divNorm"` or `matlab=True` give MATLAB's divNorm; one
  analysis holds one model -- pRFPlot computes an analysis' own model (from d.paramsInfo's names,
  else the params' rows), Continue fits new voxels with the model of the file the merge joins
  (divNorm for his MATLAB analyses, with a message) and refuses before computing when the view's
  analysis and the file disagree, when the analysis holds two models or parameter sets, or when
  the settings' parameters differ; saveAnalysis' Merge refuses two models (filesave.MergeRefused,
  reported as a warning); the run's warning says MATLAB's pRFPlot and Continue cannot use the
  analysis it saves. (6) **pRF_DoG_CSS.m's power keeps the drive's sign**, `sign(x)*|x|^exponent`,
  still after the HRF (the file's `power` is complex wherever the convolved drive is negative --
  a dominant surround, a difference-of-gammas HRF's undershoot -- which made every diffOfGamma fit
  fail, stopped levenberg-marquardt early and never fitted a negative surround):
  `models.DOG_CSS_LITERAL_POWER = True` / `matlab=True` give the file's formula (NaN there).
  (2) **levenberg-marquardt computes its model in double** (kept; `fit.MATLAB_LM_SINGLE`, now also
  reaching the worker processes). (3) **A window opened with --read-only writes nothing into the
  session** -- every analysis and every other writing command refuses before its dialog
  (plugins/registry.py `writes_session`, gui/mainwindow.py), the writers refuse whatever calls
  them (io/writeguard.py `ReadOnlySessionError`, a status-bar warning); main-session calls open to
  his veto: View/Modify Params & Recompute shows the parameters and refuses only the recompute;
  Edit > Base Anatomy > Transforms > sform / base2scan change the base in memory (nothing saved);
  makeFlat and Import FreeSurfer subject's conversion stay refused although they write outside the
  session (the subject's surfRelax folder, at work the NFS master copy). (4) **'crossval' ignored
  with a warning** (kept: only pRFv2's cluster runner reads it). (5) **A spline of data holding
  +-Inf falls back to linear**, as NaN does ("Data with Inf interpolated with 'linear' instead of
  'spline' (MATLAB's spline would be NaN everywhere; matlab=True reproduces it)"); main-session
  call open to his veto: a time series is decided once -- any NaN or Inf in any frame makes the
  whole series 'linear', one warning per series (motion compensation, slice-time correction, Apply
  MotionComp Transforms, Average, Concatenate). Also a main-session call: lsqnonlin's quad1d takes
  MATLAB's `sign(0)` as +1, so a reflected step from a parameter sitting exactly on its bound is
  computed (MATLAB stops with "Square root error in trdog/quad1d"; `optim.MATLAB_QUAD1D` /
  `matlab=True` keep MATLAB's error).
- **His answers of 2026-12-03** (session 13, pRF speed): "I use all of the rfTypes and will
  eventually want to write code to do formal model comparison, comparing the different rfTypes
  (given the number of free parameters in each model)" (Development candidates 0); the lean
  objective and the zero-pixel pruning: "you may try" -- done, on by default (`fit.LEAN_OBJECTIVE`;
  the MATLAB reference tests pass with it); "make the number of cores a settable parameter ...
  and print out the max number of cores based on the machine" -- pRFGUI's port-only row
  numWorkers (after restrict, default all usable cores, remembered for the session, never saved
  into the analysis) and the run's line "(pRF) This computer has 20 cores (16 performance, 4
  efficiency); fitting with up to N processes". Main-session calls open to his veto: the extra
  dialog row (it departs from "same controls and rows" above); the default of every core,
  efficiency cores included (his bench: 20 workers 10.9 ms/voxel against 12.1 with 16); the
  pruning on by default (it moves single-precision nelder-mead ends within the optimizer's
  tolerance wherever a stimulus has an aperture; no switch for it alone yet).
- **His answers on the elliptical model, 2026-12-03** (session 14; each his choice of Claude's
  recommendation): rfType 'gaussian-elliptical' (model pRF_elliptical) with the corrected
  Conv_PRF_6 parameters (Silson et al. 2018 / J Neurosci 38:9303) inside pRFv2's machinery; the
  rfHalfWidth overlay = the equal-area SD rfWidth*sqrt(sigmaRatio); extra overlays sigmaRatio,
  theta and radialDeviation (degrees); a per-voxel shape grid after the circular prefit; AFNI is
  installed on his Mac (the AFNI reference check); after the evidence on needles: **"Floor at 1
  pixel"** -- rfWidth's default minimum one stimulus pixel. Main-session calls open to his veto:
  sigmaRatio's minimum 1 (AFNI's domain, so that the canonical form keeps every bound) with the
  circle start at R = 1.1 (nelder-mead-bnd's flat transform at R = 1); no restart of
  nelder-mead-bnd on the R = 1 bound; the overlays' ranges and colormaps (sigmaRatio cool [1 4];
  theta, radialDeviation hsv [-90 90]); prefitOnly stays circular; theta in radians in the
  parameters, degrees in its overlays.
- **His answers on the HRF library, 2026-12-03** (session 14 part 3; both his choice of Claude's
  recommendation): (1) **an HRF option for every rfType** -- fitParams.hrfType 'canonical' (as
  before) or 'GLMsingle library' -- not a new rfType; gaussian-hdr keeps its fitted HRF and
  cannot be combined with the library; (2) **each voxel's HRF chosen by a joint prefit** over the
  prefit grid x the 20 HRFs, the nonlinear fit with that HRF fixed, then a re-check of the 20 at
  the fitted parameters and at most one refit. Main-session calls open to his veto: hrfType is
  saved in every new analysis's params ('canonical' too; MATLAB ignores it; old analyses without
  it are 'canonical'); the joint prefit stored as float32 (0.76 GB on his concatenation with the
  full prefit); the re-check on every voxel (it refits some noise voxels for nothing: a cut by r2
  is a candidate); the kernels are one stimulus frame's response (getcanonicalhrflibrary(step,
  step)); the hrfIndex overlay's summer colormap and [1 20] range.
- **His answers on model comparison, 2026-12-04** (session 14 part 5, on notes/08's five
  questions; all his choice of the recommendation): (1) cross-validation across runs as the
  primary criterion; (2) 4 folds; (3) cvR2 with the amplitude from the training fit, cvr next to
  it; (4) the ROIs lV1 and rV1, from FreeSurfer's V1 labels (V1_exvivo.thresh); (5) the
  model-recovery simulation first. His example: gaussian-css vs divNorm, both with hrfType
  'GLMsingle library', each choosing its own HRF per voxel. Sessions mixing stimulus types: the
  folds stratified by stimulus type and direction (every training set holds every type), the
  difference reported per type too; leave-one-type-out is a stricter secondary check.
- **His answer on divNorm for the comparison, 2026-12-04** (session 14 part 5; his choice of the
  recommendation): **add a port-only divNorm that divides before the HRF** (Aqil et al.'s /
  prfpy's order) and use it for the CSS comparison with the library; MATLAB's 'divNorm'
  (pRF_divNorm.m: HRF first) stays as it is.
- **His answers on the tutorials, 2026-12-04** (session 15; AskUserQuestion): (1) **build
  `mrpytools init` with MATLAB's mrInit dialogs first**, then the tutorial (he chose this over the
  recommendation to write the tutorial on the script route first); (2) **the reader's own files**
  -- generic instructions for any dcm2niix output, no fixed dataset (not mrTools'
  retinotopyTutorial.tar.gz, not synthetic data); (3) **Markdown in docs/tutorials/**, a test
  running each tutorial's code; (4) **written for newcomers, with "If you know MATLAB mrTools"
  notes**. Main-session calls of session 15, open to his veto (docs/differences.md, "mrInit's
  dialogs and `mrpytools init`"): per-scan rows by a state class (motioncompgui's pattern), not
  generic `group=` support in the dialog; the shared dialog commits a pending text before an
  arrow, push button, checkbox, popup or OK acts; `overwrite=` for scripts; the new warnings;
  `mrpytools init` refuses a Raw/TSeries holding .nii.gz; the dotted-name hint keeps the file's
  extension; Ctrl-C ends `mrpytools init`; Esc in a modal dialog's text field still cancels the
  dialog (documented, not changed).
- **His answers on tutorials 2-3, 2026-12-05** (session 15 part 2; all his choice of the
  recommendation): two tutorials (2 motion compensation, 3 alignment); alignment's main path =
  mrTools' two-step route (session anatomy -> canonical volume, Save Alignment; Reload Source as
  Destination; the mean of MotionComp scan 1, Initialize from Header; Export to mrLoadRet-4.5 to
  all groups) with a box for sessions without an anatomy; slice-time correction: the tutorial
  advises unticking it unless the slice order matches the site preference -- no code change
  (reading dcm2niix's SliceTiming would be a later, port-only feature). Main-session calls open to
  his veto (docs/differences.md): Save Alignment / Set Base Coordinate Frame refuse a non-base
  `<image>.mat`; Save Alignment refuses a destination with sform_code 0 and warns for 2/4 (saves);
  '~' expanded in volumeDirectory; motion compensation's nanmean warning silenced (bit for bit).
- **His answers on setStimfile, 2026-12-05** (session 15 part 3): (1) **three ways to reach it**
  -- `mrpytools set-stimfile [session]` with MATLAB's listing and prompt, a script function
  `set_stimfile(session, association=...)`, and a window dialog Edit > Scan > Set Stimfiles... (he
  chose this over the recommendation of terminal + script only); (2) **MATLAB's traps fixed by
  default** (his choice of the recommendation). Main-session / fixer calls open to his veto
  (docs/differences.md, section "setStimfile"): a link that is not a listed mgl stimfile is kept
  (-1 / "Keep: ..."), not replaced by the by-order guess; stimfile 00 not typeable; one save
  instead of one per scan; Scan Info's rows and help texts made MATLAB's.
- **His answers on tutorial 5, 2026-12-06** (session 17): data = **tutorial 4's session** (my
  recommendation); scope = **"Everything"** -- the core plus HRF models, ROI-based tests and the
  other GLM_v2 interrogators (NOT my recommendation, which was the core: he wants the full picture
  in one tutorial; a core path stays first); **GLM_v2 saveName: a script's given name is kept**,
  only Recompute uses the analysis' own, an empty/invalid name refused before computing,
  `matlab=True` = MATLAB's replacement (my recommendation); **the F-test dialog stays MATLAB's**
  ((EVs - 1) orthogonal rows), scripts may give any full-rank matrix, a rank-deficient one is
  refused (my recommendation). Main-session / fixer calls open to his veto: glmPlot's "Cannot plot
  old deconvolution analysis" on every click kept (MATLAB's); numberContrasts/numberFtests reset
  to the matrices' counts with a warning; missing F-test names become 'fTest n'; 'Block' durations
  fixed by default (found while writing the tutorial).
- **His answers on tutorial 4, 2026-12-05/06** (session 16; all his choice of the
  recommendation): tutorial 4 = **event-related analysis**, **deconvolution** first (GLM_v2 gets its
  own tutorial later); **the model detrended like the data by default** in eventRelated, the old
  GLM and GLM_v2, `matlab=True` keeps MATLAB's (the bias: my simulation, peaks -1.4 % on average,
  up to -4.3 %; events early in each run -7 %, -21 % at worst; 'Detrend only' -10 to -20 %);
  **getStimvol's event-time and AFNI stimfiles ported**; **set-stimfile flags a stimfile whose
  volume count does not fit its scan and its first guess skips one** (mrInit's rule). Main-session
  / fixer calls open to his veto (docs/differences.md): the record's version field
  (`mrpytoolsStatisticsVersion` = 2, also on 'matlab' records), Recompute of an older 'corrected'
  warns and applies the detrend, Merge warns when records differ (no record = 'matlab'); old
  concatInfos without filterType read params.filterType (0/1/2) from their .mat; stimfile pairing
  refused (also the last run) with `stimvol = {}` as the way to include a run without events;
  **his answer of 2026-12-06 (part 2): an Average whose stimfiles differ is allowed -- a warning,
  not a refusal** ("one might want to create an average for a different purpose"): getStimvol takes
  the first's events (MATLAB's) and warns once how the others differ, check-session notes it
  without counting it; set-stimfile's expectation (totalFrames
  + totalJunkedFrames) / volTrigRatio; load_analysis takes an absolute path as the file and warns
  past an unreadable one; MATLAB's dialog titles.
- **His answers on loadROITSeries, 2026-12-05** (session 15 part 5; both his choice of the
  recommendation): (1) **the view's ROIs are never changed** -- MATLAB's getROICoordinates
  installs each ROI struct with viewSet newROI and writes the view back to MLR.views from
  loadROITSeries' stale copy (the last ROI read from a file stays in the view's ROI menu, a struct
  named like a loaded ROI replaces it); the port computes from the struct; (2) **matched voxels
  outside the target scan get NaN time series** (MATLAB's loadTSeries fails, or in one case reads
  the neighbours' series silently), then MATLAB's NaN rule (dropped, or kept with keepNAN).
  Main-session / implementer / fixer calls open to his veto (docs/differences.md, section
  "loadROITSeries"): options as Python keywords as well as MATLAB's getArgs strings, a Python
  keyword that is no option raises TypeError (strings keep getArgs' 'Unknown argument'); unknown
  option strings are ignored -- MATLAB's getArgs assigns them in the function's workspace, so
  'scanList=[1 2]' or 'groupNum=2' change MATLAB's call (a port line says how to give them);
  options MATLAB does not use in a call are not read; text values of keepNAN / straightXform /
  matchScanNum read as numbers / true / false (MATLAB: any text is true; '1' is scan 49) with
  `matlab=True` for MATLAB's; a path whose last part names a loaded ROI is the file `<path>.mat`
  when it exists, else the loaded ROI (MATLAB crashes); 'V1.5' is looked up as V1.5.mat (MATLAB's
  stripext loads ROIs/V1.mat; `matlab=True`); an ROI named with one character gives its own
  voxels (MATLAB: the current ROI's; `matlab=True`); two structs in a list no longer repeat the
  earlier ROIs (`matlab=True`); a previous result passed back in has its old output fields taken
  off (`matlab=True`); scans or groups that do not exist, an unknown loadType, matchScanNum 0 /
  fractions / vectors and an unknown matchGroupNum raise ValueError before anything is read; the
  returned structs are copies (MATLAB's value semantics).
- **His answers on mrDispOverlay, 2026-12-07** (session 18; AskUserQuestion): (1) **open the
  window in-process** (my recommendation): `mr_disp_overlay(map, 1, 2)` opens the mrLoadRet
  window on the session with the map, fully interrogable; in IPython or Jupyter (Qt's event loop,
  %gui qt) the window stays live and the prompt returns, as in MATLAB; `get_mlr_view()` gives its
  view for later calls; a plain `python script.py` waits until the window is closed, like
  matplotlib's show(); (2) **a terminal command too** (NOT my recommendation, which was "File >
  Import > Overlay is enough"): `mrpytools disp-overlay <session> map.nii --scan 1 --group Raw
  --name myMap` for maps made by other programs. Main-session / implementer / fixer calls open to
  his veto (docs/differences.md, "mrDispOverlay in the window (2026-12-07)"): `v=None` opens the
  window (MATLAB's code does so for [] too, though its help says [] means "don't display") and
  `show=False` stands for MATLAB's two outputs; the first call in IPython without an event loop
  turns Qt's on itself (as matplotlib's pyplot does); each call without a view opens another
  window (MATLAB's mrLoadRet does); the plain `python` prompt waits like a script; under another
  toolkit's loop (pyplot's macosx) it waits, with advice (%matplotlib qt before plotting, or %gui
  then %gui qt) -- his osx experiment may change that; no chdir (the window opens on the
  process' session); every refusal before the window opens (MATLAB opens mrLoadRet, then fails);
  a scan out of range refused (MATLAB only warns and installs no overlay); a call from another
  thread refused; `show=True` + saveName = MATLAB's saveName call, then the window; maps copied
  (MATLAB's value semantics), `d` installed as given; option strings' values read as numbers,
  not evaluated ('clip=0.1 -0.1' is MATLAB's 0); an unknown option string ignored with a line;
  the temporary view deleted with the session kept (`delete_view(..., keep_session=True)`);
  **read-only sticks to the folder for the process** (a data-safety fix: core/mlr.py, with
  `open_session(folder, read_only=...)`); **save_analysis prints MATLAB's 'Saving
  <file>...done'** for every analysis; the CLI's defaults (scan 1, group 1, an existing save file
  refused without --overwrite, --read-only with --save-name refused).
- **His answers on the mr_disp_overlay guide, 2026-12-08** (session 18 part 2; both my
  recommendation): **a task-organised user guide page**, docs/mr_disp_overlay.md (not a tutorial
  6), with **examples computed from data** (tSNR, correlation with the stimulus model, a
  difference of conditions), tested like the tutorials. Main-session calls open to his veto: once
  any session closed read-only in the process, an implicit open (mr_globals: new_view,
  mr_disp_overlay's window with no session open) is read-only for every folder, with a warning
  (core/mlr.py); `load_scan` with a group name puts the number into d.groupNum (MATLAB the name);
  cmap names of mrTools' grays-then-colours colormaps give 0 grays and 256 colours; the page's
  figure recipe uses vispy.io.write_png (matplotlib is not in his venv); the page's length (696
  lines, the reviews' additions included).
- **His answers on tutorials 6-7, 2026-12-08** (session 19; AskUserQuestion, all my
  recommendations): (1) **continue tutorials 1-3's 'Retinotopy' session**: tutorial 6 averages
  (CCW / contracting reversed and shifted) and runs corAnal, tutorial 7 fits pRFs on a
  concatenation of the same runs from their mglRetinotopy stimfiles; (2) **the pRF voxels: an ROI
  drawn on slices** (restrict row), an ROI from corAnal's coherence in a script later; (3) **pRF:
  core path, then "Going further"**; no surfaces or flat maps until their development is done.
  **His answers on the pRF stimulus coordinates, 2026-12-08**: (a) **fix MATLAB's N/(N-1) stretch
  by default** (NOT my recommendation, which was to keep MATLAB's), then (b) **label the pixels in
  the degrees mgl drew them in** (my recommendation; MATLAB's labels use the calibration's
  imageWidth): positions and sizes 0.8 % (x) / 2 % (y) smaller than MATLAB's on his 7T stimuli;
  `matlab=True` keeps MATLAB's grid. Main-session calls open to his veto: every pRF model drops
  the runs' totalJunkedFrames by default; prefitOnly's r2 is the fit's own; the driver registers
  its merge function; the stimulus cache keys the linked stimfiles; Average refuses fractional
  shifts and reads U+2212 as minus; mr_globals opens folders read-only after any read-only
  session (session 18 part 2); the data-length message kept as MATLAB's; the tutorials' lengths
  (729 and 934 lines). **His request of 2026-12-09, "please correct the upsidedown stimulus"**:
  Display stimulus shows the images as they were presented (MATLAB's pRFGUIDispStimulus flips
  them once more: upside down in mlrVol), `matlab=True` keeps MATLAB's; with it, a call of mine
  open to his veto: pRFPlot's and dispModelFit's RF / stimulus panels number their y axis upwards
  (MATLAB's imagesc of flipud(...') in axis ij: right-side-up pictures, y ticks upside down).
- **His decision on the public repository, 2026-12-10** (session 20): the repository is public;
  no subject code, scan date, data path or personal detail in any tracked file (code, tests, docs,
  this file, commit messages) -- the data are named by their roles, the private details live in
  HANDOFF.local.md and tests/local_data_paths.json (both not in git). His words on the coded
  identifiers: they are impossible to link to an actual individual, he wants every mention out of
  the repository, but "its not absolutly critical to remove them from the git history": the
  history is left unless he asks (Open items 00000 (l)).
- **His answers on the public repository's details, 2026-12-11** (session 20 part 2): his
  e-mail stays as the commits' author ("thats public anyway"); docs/gui_mockup.html's two renders
  of the example session stay ("they don't contain PII"). Don't re-ask.
- **His answer on local optima, 2026-12-04** (his choice of the recommendation): a port-only
  pRFGUI option -- models that contain the Gaussian are also fitted from the Gaussian's fitted
  point (divNorm-neural at surround gain 0, CSS at exponent 1, ...) and the better fit is kept;
  **on by default for divNorm-neural, off by default for MATLAB's models** (CSS matches MATLAB
  unless it is checked); the comparison runs both CSS and divNorm-neural with it on; then the
  simulation again.
- viewGet / viewSet coverage (checked 2026-12-01 against every `case` label of mrTools' viewGet.m,
  its volumeGet, and viewSet.m): viewSet's 149 names all ported; viewGet's 291 of 294 -- the
  three left, `roiCacheID`, `baseCacheID`, `overlayCacheID` (mrCache's keys for MATLAB's display
  caches), **not to be ported** (his decision: the port does not need them; docs/differences.md
  "Display performance").
- Import name `mrpytools`; repo github.com/elimerriam/mrPyTools (`~/proj/mrPyTools`).

## Facts about the user's setup

- MATLAB **R2025b**; tcsh; a vision-science lab (HANDOFF.local.md). Prefers concise answers with
  exact commands to run.
  Wants design-level judgment too, not only the next port.
- The work Mac (tools/prf_bench.py, 2026-12-03): **Apple M1 Ultra, 20 cores (16 performance + 4
  efficiency), 128 GB**, macOS 27.2; numpy's BLAS is Accelerate -- pinning BLAS to one thread per
  process changes nothing there (within ~5 %), unlike OpenBLAS in the sandbox (10x); pRF fits
  scale to all 20 cores (old objective, gaussian nelder-mead, synthetic: 98.6 ms/voxel with 1
  worker, 18.5 with 8, 12.1 with 16, 10.9 with 20).
- On the work Mac (his home folder: HANDOFF.local.md): FreeSurfer installed; mrPyTools' venv
  `~/proj/mrPyTools/.venv` (miniforge's Python 3.13; numpy 2.5.5, PySide6 6.12, pyqtgraph 0.14.0,
  vispy 0.17, pytest-qt 4.5). The GUI writes its log to `~/Library/Logs/mrpytools/mrpytools.log`.
- Data on the work Mac (local copies; the originals of the FreeSurfer subjects are on the NFS
  mount; the example session's master copy is in his cloud backup; the paths, and the symlink the
  MATLAB commands use for the example session: HANDOFF.local.md): **the example session**
  (retinotopy, corAnal, two MATLAB-made flat bases; **its Raw and MotionComp groups list 16 scans
  each whose files are not in the work Mac's copy** -- no Raw/ or MotionComp/ folder; only
  Averages (1 scan) and Retinotopy (2 scans) hold time series: a test that reads Raw data fails
  there with "File .../Raw/TSeries/... not found" -- tests/test_gui.py `_use_group_with_data`
  picks a group with data, 2026-12-01);
  **the 7T event-related session** (carries MATLAB's erAnal, has a MotionComp group);
  **the 7T retinotopy session** (36 GB, the pRFv2 port's data
  since 2026-12-01: Raw 1-8 mglRetinotopy runs, 120x120x52, 4 x 168 + 4 x 143 frames, TR 1.5 s,
  stimfiles `Etc/<date>_stim04`..12 with MATLAB-saved pRFStimImage; Raw 9-10 an MT localizer;
  Concatenation 1 = Raw 1-8, 3.7 GB float32; ROIs brain, brainRestrict; a pRFNext analysis --
  another plugin's; read only for the tests: fixture prf_session_dir, the data guard watches it;
  connect it in the sandbox; never load a whole scan there); **the example subject** (1 mm; its
  anatomy header stores pixdim(6:8) = 0) and **the 7T subject** (0.7 mm): FreeSurfer subjects with
  MATLAB-made surfRelax folders and flat patches. The cloud-linked subject's surfRelax folder is a
  symlink into cloud storage: leave it alone.
- `~/.mrDefaults.mat` is shared with MATLAB: it sets e.g. his scanner's magnet and coil names
  (HANDOFF.local.md), pulseSequence 'epi', selectedROIColor 'black' (the tests use MATLAB's
  defaults instead), selectedPlugins = Default, GLM_v2, mlrAnatomy, pRF, pRFNext, gru, pRFv2 (so
  the GUI loads mrPyTools' mlrAnatomy at start: the panel shows; the others are MATLAB-only).
  core/prefs.py save_prefs re-reads the file and replaces only the named preferences; Select
  Plugins never drops MATLAB plugin names.
- On the Mac the vispy canvas did not deliver hover moves; the readout uses Qt hover events.
- The MATLAB sources in ~/proj (porting and validation): mrTools (github.com/justingardner/mrTools;
  the references were made with commit 987169c094), mgl (glm_check), matlabPyrTools (its blur.m
  is first on his MATLAB path: flats) and jgMatlab (getcolor/getsymbol).

## Running the tests

On the Mac (tcsh):

```
cd ~/proj/mrPyTools
source .venv/bin/activate.csh
rehash
python -m pytest -rs                           # everything, GUI tests included
python -m pytest -m gui tests/test_gui.py -rs  # GUI tests only
python -m pytest tests/test_plots_reference.py --require-reference -rs   # one MATLAB suite, strictly
```

(`--require-reference` fails a missing or unrecorded reference: use it per suite, since phase0,
phase4, phase5 and motion are missing everywhere.) Expected on the work Mac now, derived from the
sandbox's run of 2026-11-30 evening (with his nineteen reference files, mrprint's made again):
about 2834 passed (2670, the 5 scipy cross-checks, the 159 GUI tests), 25 skipped -- the four
missing suites' 22 tests and the 3 roisConfidenceInterval comparisons MATLAB itself fails (its
figures, its deconvolution path).

The tests find the data through five environment variables -- `MRPY_TEST_SESSION` (the example
session), `MRPY_TEST_ER_SESSION` and `MRPY_TEST_PRF_SESSION` (the 7T event-related and
retinotopy sessions), `MRPY_TEST_SURFRELAX` (the example subject's surfRelax folder) and
`MRPY_TEST_FREESURFER` (the 7T subject's folder) -- or, for any not set, the entries of
tests/local_data_paths.json (not in git; on the work Mac it holds all five: HANDOFF.local.md;
its format: tests/_example_data.py); a data set not configured, or not there: its tests skip.
`MRPY_TEST_ER_FULL=1` checks every slice of the 7T event-related analysis.
tests/conftest.py sets `MRPY_STRICT_ARRAYS`, `MRPY_MRDEFAULTS` and `MRPY_LOG_FILE` itself, prints
the MATLAB reference status at the end, and fails the run if a test changed anything in the
example session, the 7T sessions or the two FreeSurfer subjects (the example subject, the 7T
subject) -- `MRPY_CHECK_DATA=0` turns that off. If test_gui.py reports only
"1 skipped", the venv is not active.

In the Claude sandbox (Ubuntu VM, Python 3.10, no pytest, no PyPI): `bash <mnt>/mrPyTools/
tools/sandbox_tests.sh setup` once per VM boot (it copies pytest from the Mac's venv, and tomli/
exceptiongroup from the same venv or ~/proj/mrtools-python's, into /tmp/pp-<uid>), then `... a-d`,
`... e-f`, `... g1`, `... g2`, `... g3`, `... g4`, `... h-m`, `... n-p`, `... q-r`, `... s-s`, `...
t-z` as eleven separate commands (20-110 s each; any letter range works, g1-g4 are file lists in
the script; give parallel runs their own TMPDIR), or `... tests/test_x.py -k name -x` (the script
already passes -q). Expected on 2026-11-30 evening: 283 + 409 + 89 + 76 + 170 + 134 + 542 + 218 +
311 + 247 + 191 = 2670 passed, 31 skipped (the missing MATLAB reference suites -- phase0,
phase4, phase5, motion: 22 --, glmv2plots' three roisConfidenceInterval comparisons MATLAB
fails, 5 scipy cross-checks, test_gui.py). A part cut off by the ~180 s limit (exit 124, no summary line):
split its letter range. pytest's short summary shows only the first line of an assertion message:
re-run a failing test with `-x`.

## Setting up another machine (e.g. home)

Switching computers -- leaving one: the session commits its work and HANDOFF.md, the user pushes
(the sandbox cannot), and the git-ignored files below that this computer has but the other lacks
are copied (validation/reference_*.mat and validation/out/). Arriving: `git pull`; after a change
to pyproject.toml, `pip install -e '.[test,gui]'` in the venv; then `python
tools/reference_manifest.py` says which reference files are here and whether they are the
recorded ones.

1. Code: `git clone https://github.com/elimerriam/mrPyTools.git ~/proj/mrPyTools` (or `git pull`).
2. Python env: Python 3.10 or newer (the work Mac's venv is miniforge's 3.13; Apple's
   /usr/bin/python3 is 3.9, too old). In tcsh (in bash: `source .venv/bin/activate`, no rehash):
   ```
   cd ~/proj/mrPyTools
   python3 -m venv .venv
   source .venv/bin/activate.csh
   pip install -e '.[test,gui]'
   rehash
   python -m pytest              # data/MATLAB tests skip until steps 3-5
   ```
3. Example session (3.7 GB, not in git; master copy in his cloud backup): copy it from there,
   without its MotionComp folder, into the same layout as on the work Mac -- a local folder and
   a symlink to it, which the MATLAB commands use (the three commands: HANDOFF.local.md,
   "Backups") --, then tell the tests where it is (and where the other data sets are):
   tests/local_data_paths.json (not in git; its format: tests/_example_data.py) or the
   environment variables ("Running the tests").
   Open the GUI with `python -m mrpytools.gui <example session> --read-only` (without
   --read-only, quitting saves mrLastView.mat, and the tests rely on the original file). The 7T
   event-related session (13 GB) goes into the same layout as on the work Mac (HANDOFF.local.md;
   ask the user where its master copy is).
4. FreeSurfer subjects, local copies of what the tests and imports need (from the NFS mount, on
   the Mac, never from the sandbox -- away from work, copy the work Mac's local copies of the
   example subject and the 7T subject instead; the cloud-linked subject is a cloud link, leave
   it): the example subject's surfRelax, surf and mri folders, the 7T subject's surf and
   surfRelax folders and its mri/T1.mgz -- the commands (one `mkdir -p`, `set FS` to the NFS
   master copy, then one rsync per source): HANDOFF.local.md, "FreeSurfer subjects".
   (One source per line on purpose: cut after a second source, a three-source rsync would copy
   into $FS, the NFS master copy -- see "Commands for the user" in "How we work".)
5. MATLAB reference files (git-ignored, about 170 MB): the work Mac has nineteen,
   `validation/reference_{phase1,phase2,glm,plots,spikes,combine,export,render3d,anatomy,glmv2,
   glmv2plots,glmv2tools,roimenu,filemenu,mrprint,editstimfile,mlrvol,projection,flatviewer}.mat`,
   and
   `validation/out/mrinit/` (48 kB, written by phase1_check, needed by test_phase1_reference's
   mrInit test). Copy them into ~/proj/mrPyTools/validation/ (validation/reference_manifest.json
   records the files' SHA-256, so `python tools/reference_manifest.py` confirms the copies), or
   make them again with the check scripts ("MATLAB-side validation", README.md), then `--update`
   and commit the manifest -- and copy them back to the work Mac. Without the files their tests
   skip, and the end of every pytest run says which.
6. MATLAB sources in ~/proj: `git clone https://github.com/justingardner/mrTools.git ~/proj/mrTools`
   (the references were made with commit 987169c094: `git -C ~/proj/mrTools checkout 987169c094`
   to reproduce them), and mgl, matlabPyrTools and jgMatlab as on the work Mac (copy them).

## Claude sandbox notes (for the assistant)

- The NFS warning in "Start here" is not theoretical: connecting the NFS master copy of the
  FreeSurfer subjects (HANDOFF.local.md, "Never connect") and listing it wedged the VM's
  virtiofs share ("the VM's host file share is not responding"); only a restart cleared it, and
  until then only the host-side file tools worked. Cloud-storage folders (his backups, the
  cloud-linked subject) cannot be mounted in the shell either: use local copies.
- Every shell command is cut off at ~180 s (whatever timeout_ms says); `/tmp` does not survive a
  VM restart (re-run `tools/sandbox_tests.sh setup`). pytest's tmp is `$TMPDIR` (`/sessions/<id>/
  tmp`), not /tmp; one full run leaves ~1.5 GB and the disk has ~3 GB free, and a full disk shows
  up as hundreds of OSErrors that look like code bugs (the script cleans up).
- ~3.9 GB RAM: never hold a whole 4-D time series as double. Don't use `ulimit -v` when a script
  memory-maps a large NIfTI (mmap needs the file's size in address space).
- A TMPDIR for the test script must have no dot in its path (`mktemp -d /tmp/saXXXXXX`, not
  plain `mktemp -d`'s `tmp.XXXX`): getext keeps MATLAB's whole-path search, and two export tests
  of part e-f fail under a dotted directory (session 13). Sub-agents' scratch folders: tell each
  to use its own and never `rm -rf` a pattern in the shared TMPDIR (one fixer deleted the other's
  `tmp.*` folders that way, 2026-12-03).
- No PyPI or GitHub from the sandbox; web_fetch is blocked for every host, web_search works.
- **vispy can draw in the sandbox** (session 9): tools/sandbox_gl/fakegl.py imports vispy from the
  repository's .venv (the Mac venv's pure-Python parts run on the sandbox's Python), gives vispy's
  'osmesa' backend an OpenGL context made with GLX pbuffers on Xvfb (Mesa's llvmpipe, OpenGL 4.5)
  and puts a fake PySide6 in place -- enough to import gui/sceneview.py and gui/multiview.py and
  draw scenes offscreen: `canvas.render()` gives the pixels, tools/sandbox_gl/rec.py records what
  reaches the GPU. `timeout 170 xvfb-run -a python3 -I tools/sandbox_gl/example_render.py` is the
  smoke test. It checks rendering and a drawer's logic, not Qt (widgets, events, focus, styles):
  those run only on the Mac. Agents in session 9 also built throwaway fake-PySide6 harnesses for
  the panel's logic (/tmp; not kept).
- Tests must not assume a path stored in a session is missing (a surface's coordMap.path exists
  on the Mac but not in the sandbox) or depend on which preferences file is present.
- `copy.copy` on a MatStruct shares the field dict (it uses __slots__): use `.copy(deep=False)`.
- numpy differs: the work Mac has 2.5.5, the sandbox 2.2.6. Under 2.5, `float()`/`int()` of a
  one-element array with ndim > 0 raises TypeError (2.2 only warns: pyproject.toml and the
  sandbox's pytest.ini turn that warning into an error, so the sandbox catches it -- use
  `.item()` or index first), and `np.fix`, `np.typename` and `np.char.chararray` are deprecated
  (use `np.trunc`). `np.where(mask, <Python int>, <array>)` with an int that does not fit the
  array's type wraps silently in 2.2 and raises OverflowError in 2.5: assign into a typed array.
  Check the Mac venv's numpy source (readable under `.venv/lib/python3.13/site-packages/numpy`)
  when in doubt.
- The Mac's libm rounds differently from the sandbox's: accuracy tests need bounds that hold
  across platforms (derived from the documented error model, e.g. specfun's 2*eps times the
  prefactor's terms), not the error measured here -- tcdf at 158 degrees of freedom measured
  1.6e-14 here and moves by up to 1.3e-13 when lgamma is off by one ulp.
- To see which tests failed in the user's last Mac run without asking him: the repository's
  `.pytest_cache/v/cache/lastfailed` (pytest's cache, written by his runs; the sandbox runs with
  the cache disabled, so it stays his). Entries stay until those tests pass again, and a run made
  while agents were editing files (compare the file's mtime with theirs) can list failures of
  half-edited code: ask for the output of a run on a committed state.
- The VM (and its /tmp) can outlive a session, and the next session runs as another user who can
  neither read nor delete the previous one's /tmp files: tools/sandbox_tests.sh uses /tmp/pp-<uid>.
- Parallel agents share the sandbox: give each its own TMPDIR for the test script, and tell them
  never to call a saving function (cor_anal, save_analysis, drivers, makeFlat) on the real session.
- ~/proj/mrtools-python is an older, separate Python reimplementation (not ours); ~/proj/CLAUDE.md
  describes that one, and its conventions do NOT apply here.
- MATLAB validation scripts: mrErrorDlg stops in the debugger (keyboard) when the verbose
  preference is 'No', not catchable by try/catch -- install a stand-in that raises (glmv2tools_check
  made no file twice until it had one); mrLoadRet's CloseRequestFcn is mrQuit (disconnect it in
  scripts); MATLAB's exist('X','file') searches the path. Save R2025b's OnOffSwitchState values and
  other graphics properties with char(...) (the MAT reader cannot decode MCOS objects); evalc's
  text includes loadScan's command-window lines; R2025a+ docks new figures (undock them where
  sizes matter); a timer that must act inside a modal dialog has to poll until the dialog is up and
  re-arm itself; put ~/.mrDefaults.mat back as it was (delete it if the script made it);
  fopen('all') errors since R2025a -- use openedFiles (filemenu_check and projection_check
  stopped at it on 2026-11-30).

## Validation record

| what | against | agreement |
|---|---|---|
| Phase 0/1 (I/O, viewGet/viewSet, mrInit) | phase0/1_check.m | every probe equal |
| Phase 2 renderer | phase2_check.m, 14 renders | 0 pixels beyond tolerance |
| motion compensation estimators and preprocessing | motion_check.m | ~1e-13 |
| corAnal | the session's stored corAnal.mat | co 2.3e-10, amp 1.1e-13, ph 3.3e-12 |
| event-related deconvolution | the 7T session's stored erAnal.mat | r2 bit-identical; ehdr within one float32 ulp |
| GLM (canonical HRF) | glm_check.m | hrf 4.7e-16, design 9.4e-16, ehdr 2.8e-14, r2 1.7e-14 (contrast SEs differ by the documented dof fix) |
| .off surface import | the session's stored `*_left_WM.mat` | coordMap within 1e-6 |
| FreeSurfer import | the 7T subject's MATLAB-made surfRelax | .off and curvature vertex for vertex; volume data, qform, sform identical |
| importFlatOFF | the session's two stored flat bases (made by makeFlat) | files byte-identical; coordinates within 8.6e-14 voxel (MATLAB's File > Import flat menu path is one voxel off for the example subject: fixed on purpose, docs/differences.md) |
| mrFlatMesh / makeFlat | the 20 MATLAB-made patches | vertex sets and triangles identical; 19 files byte-identical (but for the parent path line) |
| Mean Time Series, Mean Fourier Amp, Motion Correction Matrices, Calculate Distance | plots_check.m (2026-11-27) | 5 tests, values within 1e-10 relative; titles identical |
| spike detection, Display EPI Images | spikes_check.m | the same spikes (773, 524, 75, 40 in four cases); z within 1.7e-13; the figure and the composed EPI images |
| Combine/Transform Overlays | combine_check.m | 13 tests: the 14 functions, 107 MATLAB expressions (and 4 with two outputs), the distributions, combineTransformOverlays itself |
| File > Import / Export | export_check.m | 11 tests: exported overlay, ROI and per-slice images identical (0 values differ); imwrite's TIFF byte for byte; Export for Analysis; importOverlay |
| 3D Viewer (renderIn3D) | render3d_check.m | 9 tests: the cubes, edges and faces, colours and alphas, base slices and surfaces |
| Flat / Surface Viewer | the stored bases | coordinates equal the bases' coordMaps |
| mlrAnatomy: Make plane, surface contours, getBaseSurface, the label import, uicontrol defaults (session 9) | anatomy_check.m (2026-11-28); before it, literal transcriptions of the MATLAB code inside the tests and the real surfRelax files (lh.V1_exvivo.label: 9,786 voxels, as an independent computation) | 11 tests: plane vertices and resliced data, the installed plane base, the label ROIs' voxels in MATLAB's order, all 56 contour sets bit for bit, the multiDisplay surface's vertices, the controls' defaults; a number as a uicontrol's String and num2str's 16-digit cap fixed after the first run |
| SurfaceMesh, the scene renderer's mesh (session 9) | vispy's own MeshVisual, both drawn on Mesa in the sandbox (tools/sandbox_gl) | 0 of 307,200 pixels differ on `*_left_WM` |
| GLM_v2: the core, dialogs' params, glmAnalysis, glmPlot, the interrogators, ROI > Transform, Apply MotionComp Transforms (session 10) | glmv2_check, glmv2plots_check and glmv2tools_check (2026-11-29: glmAnalysis end to end in 12 configurations, ROI runs, three-block and three-batch runs, the dialogs' params, glmPlot's figures and controls; the interrogators' texts and figures; expandROI, divideROI, transformROIs, applyMotionCompTransform); before them literal transcriptions of the MATLAB code inside the tests, the 7T session's stored erAnal and MATLAB's own motion compensation of it | all agree (one documented difference: quoted text in ROI > Transform's arguments). Apply MotionComp Transforms: the transforms MATLAB stored beside each MotionComp scan, applied to its Raw scan, give that scan -- 1 of 377.4 million values differs, by one float32 step (a halfway case) |
| GLM_v2 statistics fixes (session 10) | null simulations: tools/glmv2_null_simulation.py (the 7T design through concatTSeries' preprocessing, 200,000 voxels), tools/roibaseoverlay_null_simulation.py (4000 runs per condition) | effective df: every T and F test 4.9-5.1% at p < .05 (MATLAB's n-p-1: 5.2-8.8%); roiBaseOverlayPlot's modified t-test 3.0-5.2% (MATLAB's p: 52-89% for smooth images) |
| ROI > Convert, Show > Set Group (session 11) | roimenu_check.m (his run, 2026-11-29 21:34: 26 conversions, the dialogs, convertROI, Set Group with MATLAB's own callbacks); before it literal transcriptions of convertROICorticalDepth.m inside the tests (synthetic flats and surfaces; lV1 on its flat and on the left surface) | 6 tests pass: every conversion, dialog and Set Group state as MATLAB's (with the documented fixes reproduced by `matlab=True`) |
| File / Edit items: Use current scan, Export surface, Import ROI, Dicom Info, Copy / Paste sform, the Transforms dialogs (session 11) | transcriptions of the MATLAB code (readdicomheader on a dump of every kind of line, mlrExportOFF's text, importROI's conversions); the example session's dicomInfo; filemenu_check.m (his runs, 2026-11-30 afternoon: made again at 14:33 after part A had failed in MATLAB on the dump's CRLF line) | 12 tests pass: readdicomheader on the whole dump and on each of its 26 lines (2 fail alone in MATLAB, as the port's matlab=True), the three dumps MATLAB fails on, Use current scan, Dicom Info's cases (scan 2's leftover auxParam cleared now; 'none' and viewGet 3d of the blank dump as MATLAB's), Import ROI, Copy / Paste sform, the Transforms dialogs, Export surface |
| File > Print... (session 11) | strel's published neighbourhoods (strel('disk',5): 69 pixels in 9 x 9, 6 strels of 18), brute-force morphology, a statement-by-statement transcription of getROIPerimeterRGB; mrprint_check.m (his run, 2026-11-30) | 7 tests pass (his run of 18:14, after the script's part C had never run: part B's deleteView cleared MLR): the morphology, upSample/upBlur/blur, getROIPerimeterRGB's 14 cases; all 11 printed images equal MATLAB's to 3.3e-16 (flat, volume, non-square flat; smoothed outlines, upsampling, a mask by ROI), the ROI lines, labels, titles, colour bars and dialog rows as MATLAB's; the four whichROIisMask cases MATLAB fails on fail in matlab=True too; the documented fixes (and the colour bar labels' blanks) are the only differences |
| Window > New Window (session 11) | Qt-free routing and busy-window tests (tests/test_windows.py), GUI tests with two windows (his runs, 2026-11-30: they pass after d921b97 and 9360da3's test fix) | -- |
| Edit Stimfile (session 11) | hand computations of makeTraces.m; the 7T session's ten stimfiles; a save round trip read back by getTaskParameters' logic; Save's writer on hand-built, compressed and MCOS-holding MAT files; editstimfile_check.m (his run, 2026-11-30) | 10 tests pass (after 226e081: the R2025a+ default colour of the trigger line, the figure size R2025b chooses, the automatic y limits' interval counts) |
| View in mlrVol (session 11) | transcriptions of mlrVol.m (every pixel of every view maps back to its voxel, six kinds of qform); mlrvol_check.m (his run, 2026-11-30) | 8 tests pass (after 226e081: two steps' second row redrawn outside the harvested figure compared on row 1; adjustAlignment without MATLAB's assumed error) |
| Concatenate's projectOutMeanVector, mrDispOverlay, projectOutMeanVectorPlot (session 11 part 2) | literal transcriptions of projectOutMeanVector.m and concatTSeries' order inside the tests (synthetic sessions: warped, unequal runs, concatenations of concatenations, ROI and whole-scan targets), GLM_v2's noise model applied to the voxels' input (float32 precision); projection_check.m (his run, 2026-11-30 afternoon: 11 concatenations, the dialogs, 18 figures) | 14 tests pass (after 765e537: warpAffine3's 1e-8 edge move reproduced -- the warped concatenation's data then equal MATLAB's to the bit, its projection magnitudes to 3e-13 --; the legend's trailing blank) |
| makeFlat's 3-D viewer (session 11 part 2) | makeFlatFromRadius on the example subject against an independent Dijkstra and patch cut (distances bit for bit; radii 75, 45, 1, below eps); makeFlat's params unchanged (tests/test_makeflat.py); flatviewer_check.m (his run, 2026-11-30: A the radius patches, B mrFlatViewer driven through its dialog, C a real flat's view states) | 5 tests pass: A bit for bit; B and C the same pictures at every step (the test now reads MATLAB's camera with its YDir) |
| pRF (v2): the stimulus redraw (session 12 parts 5-8) | prf_check.m part A (his runs, 2026-12-02 12:53 and 16:04: MATLAB R2025b, mgl 3) | the port's 'metal' renderer equals MATLAB's redraw on stim04-07: 0 of 3,483,648 pixels differ each; the saved mgl 2 images against the 'opengl' renderer: 0.007-0.040 % (docs/differences.md) |
| pRF (v2): the fitting core and the application (session 12 parts 5-8) | prffit_check.m and prf_check.m (his runs, 2026-12-02 15:36 and 16:04) | HRFs, model files, scaleAndOffset, filtering, residuals to 1e-11-1e-12; fminsearchbnd, lsqnonlin; 26 voxels x 3 algorithms and 7 rfTypes x 5 voxels within the derived tolerances (tests/test_prf_fit_reference.py); pRF_DoG_CSS.m directly; the probe = the original pRFFit; stim cells, dialogs, pRF on both groups, pRFPlot, getVoxelRestriction (tests/test_prf_reference.py) |
| interpolation: the Inf rules inferred from F2e (session 12 part 6) | interp_check.m part F2f (his run, 2026-12-02 12:49) | every probe as inferred |
| setStimfile, groupInfo's text, scanInfo's stimfile rows (session 15 part 3) | setstimfile_check.m (his run, 2026-12-05 15:31: MATLAB R2025b, the lab's gru setStimfile.m) | 25 tests: groupInfo's printouts, setStimfile's text and saved links in 22 cases (its traps as predicted, the port's fixes compared case by case), scanInfo's rows -- after one fix (an unknown group's two lines, session 15 part 4) |
| loadROITSeries with every option, getROICoordinates' struct form, getROICoordinatesMatching, getArgs (session 15 part 5) | loadroitseries_check.m (his run, 2026-12-05 21:43: MATLAB R2025b, mgl's disppercent on his path) | 85 tests over 87 cases: printouts line by line, every field of every struct returned (coordinates, time series, transforms, concatInfo, framePeriod, nFrames), MATLAB's 19 crashes, the matlab=True switches, MATLAB's side effect on the view's ROIs -- after the port's progress line followed mgl's disppercent |
| getStimvol's stimfiles of every kind (event times, AFNI, stimvol, mgl), concatenations, averages, volTrigRatio, supersampling (session 16) | stimvol_check.m (his run, 2026-12-06 12:52: MATLAB R2025b) | 55 tests over 52 cases: stimvols, names, durations and messages as MATLAB's; MATLAB's misplaced events for a run without a stimfile and its 11 crashes, each where predicted; an average whose stimfiles differ: MATLAB's events, the port's warning added |
| mrDispOverlay's installs and returns, getMLRView, evalargs' option strings (session 18) | dispoverlay_check.m (his run, 2026-12-08 10:17: MATLAB R2025b) | 71 tests over 66 cases: every overlay and analysis field, the saved file and its variable, the view afterwards, the messages (mgl's disppercent with a warning inside it), MATLAB's 10 crashes and its own error, each where predicted -- after a second review corrected three predictions before his run |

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
