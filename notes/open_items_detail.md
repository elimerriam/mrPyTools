# Open items in full: run logs, commands and click-through checklists

Moved out of HANDOFF.md's "Open items" unchanged on 2026-12-16 (session 21), when
HANDOFF.md kept the run logs of every item next to what was left. HANDOFF.md's "Awaiting
the user" lists what is left, under these item numbers; this file has each item's history,
its commands and its click-through checklist. The data are named by their roles and
placeholders (`<example session>`, ...): the real paths are in HANDOFF.local.md (not in
git). New items are written into HANDOFF.md; finished ones may be moved here.

## Item (p): session 23, mrAlign's "Compute Alignment with" ANTs / AFNI / FSL FLIRT / FreeSurfer bbregister (2026-12-23)

What exists: src/mrpytools/align/external.py (new, Qt-free), align/runner.py
`AlignmentRunner.start_external`, the submenu in align/state.py `MENU_TAGS`;
tests/test_align_external.py (117 tests: 90 need no program, 24 run the real FLIRT, 3dAllineate,
align_epi_anat.py, bbregister and ITK where they are installed, 3 run antsRegistration), the
new parts of tests/test_align_runner.py, tests/test_gui_align.py and tests/test_tutorials.py;
docs/differences/mralign.md (its last section: the frames, each program's matrix convention,
what was measured); tutorial 3, "Other registration programs". Built and tested in Claude Code
on the work Mac, whose sandbox could run FSL, AFNI and FreeSurfer but not his ANTs (it is in his
conda folder, which that sandbox cannot read): **antsRegistration has never been run** (the
conversion of its transform is checked against ITK itself, through SimpleITK in FSL's Python).

(a) The tests, on his Mac (venv active, in the repository's folder). ANTs first -- three tests,
each a known motion recovered by the real antsRegistration (to 1 mm with 6 degrees of freedom,
to 1.5 mm with 7 and 12):
```
python -m pytest tests/test_align_external.py -k real_ants -rs -v
```
"SKIPPED ... antsRegistration was not found" means the search did not find it: tell it where
(tcsh; the folder that holds antsRegistration), then run the line above again:
```
setenv MRPY_ANTS_BIN ~/miniforge3/bin
```
A failure prints the run's messages (the command line among them). The conversion of ANTs'
matrix is checked against ITK itself (below), so a failure would point at the command line or
at the file antsRegistration writes (its name, the transform's type): **the ANTs item is not to
be used until these three pass** -- give the output to the next session. An error of 1-3 mm
means only that the test's bound is too tight for ANTs' optimiser on this phantom. Then
everything of the feature, and the window:
```
python -m pytest tests/test_align_external.py tests/test_align_runner.py tests/test_align_manual.py tests/test_tutorials.py -rs
```
```
python -m pytest -m gui tests/test_gui_align.py -rs
```
The first takes about four minutes where all the programs are installed (align_epi_anat.py on
a head and bbregister on fsaverage take a minute each). In the session's sandbox, at its end
(2026-12-23): 114 passed, 3 skipped (antsRegistration) for tests/test_align_external.py; 274
passed, 1 skipped for the window (30, run without a display: QT_QPA_PLATFORM=offscreen), the
runner, the menus, computeAlignment's own tests, the tutorials' name checks and the
repository-rule tests.

(b) The click-through, in a window that writes nothing (`python -m mrpytools.align --read-only
<canonical volume> <session anatomy>`, then the same with a MotionComp run's file as the source,
choosing 0 for its mean):

1. **Compute Alignment > Compute Alignment with**: four items; each opens its dialog. Are the
   rows, their defaults and the help texts (the ? of each row) what he would expect of the
   program?
2. **FSL FLIRT** with the defaults: a wait bar "FSL FLIRT is running (0:03)", then the image
   moves; the terminal shows the program found, the command line and how far the alignment
   moved. **Undo Last Alignment** goes back. Check Alignment > Show Mosaic on the result.
3. **AFNI**, program 3dAllineate, then align_epi_anat.py (a minute or two: it strips the
   skull). With Reverse Contrast ticked in the Advanced Alignment Menu the cost's default is
   lpc+ZZ, without it lpa+ZZ.
4. **FreeSurfer bbregister** with the canonical volume (in its `surfRelax` folder) as the
   destination and the mean EPI as the source: the subject's folder is filled in; the terminal
   says "The destination matches the subject's mri/orig.mgz (correlation ...)". Compare its
   result with mrAlign's own Reverse Contrast alignment of the same pair.
5. **Stop Computing** (or the wait bar's Cancel) during bbregister: it ends within a second,
   the alignment is unchanged, nothing is asked.
6. A program he does not have, or `MRPY_FSLDIR` set to a wrong folder: the warning says where it
   looked.
7. **ANTs**, once (a) has passed.

(c) The calls made without him (open to his veto):

- **Linear registration only**, started from the alignment shown; the result replaces the
  alignment as Compute Alignment's does (Undo Last Alignment). Nonlinear warps are left out: an
  xform cannot hold one.
- The menu: a submenu of Compute Alignment, "Compute Alignment with", its items in the order he
  named the programs; the Advanced Alignment Menu is left as MATLAB's.
- AFNI: one item, with 3dAllineate (the default) and align_epi_anat.py as a choice of its
  dialog.
- The defaults: 6 degrees of freedom with Rigid-body Alignment on; the cost / contrast from
  Reverse Contrast (AFNI lpc+ZZ or lpa+ZZ, bbregister t2 or t1; FLIRT corratio and ANTs mutual
  information either way); **no search** -- FLIRT -nosearch, 3dAllineate -onepass, bbregister
  --init-header: the programs refine the alignment shown.
- The roles: ANTs' fixed image is the destination; AFNI's base is the source (the cost on the
  source's grid, as mrAlign's own and as align_epi_anat.py does).
- AFNI gets a destination resampled by the port (trilinear) when the two images are not
  parallel, because AFNI ignores a header's rotation.
- The crop region, Ignore Zero Voxels and Robust Alignment are not used by the programs.
- Stop leaves the alignment as it was (no "keep?" question); the wait bar shows the elapsed
  time, not a fraction.
- A result is refused (an error) when it is not a usable matrix or, with 6 degrees of freedom,
  not a rigid body; one that moves the source's centre by more than 100 mm, turns it by more
  than 90 degrees, mirrors it or scales it beyond 0.5 ... 2 is asked about.
- A 6-degree run asks about a current alignment that is not a rigid body only after an
  alignment computed with scaling; otherwise it says so and starts from the nearest rigid
  body.
- bbregister runs with `NO_FSFAST` set (FreeSurfer's set-up script would otherwise create
  `~/matlab/startup.m` when there is none), and asks before it runs on a destination that
  matches the subject's volume better a few millimetres away than where its header puts it.
- The temporary files are in the system's temporary folder and removed; kept after a failure
  and on request.
- Where the programs are looked for, and the four variables `MRPY_ANTS_BIN`, `MRPY_AFNI_BIN`,
  `MRPY_FSLDIR`, `MRPY_FREESURFER_HOME`; no row in Edit > Preferences.
- The tests with the real programs run by default wherever the programs are installed (about
  three minutes more on his Mac).

(d) **A finding beside the task, for his decision: mrAlign's own rigid-body estimation works in
voxels.** computeAlignment estimates a rotation and a translation in the (reduced) source's
voxel coordinates (estMotion3 gets no voxel sizes), so with source voxels that are not cubes
its "rigid-body" result is not a rigid-body transformation in millimetres. Measured in the port
(which follows MATLAB's computeAlignment line by line and agrees with it on the reference
pair, whose voxels are cubes), on a synthetic head, Compute Coarse Alignment then Compute
Alignment from the headers, the error at the source's corners:

| source voxels | motion | from the truth | off a rigid body |
|---|---|---|---|
| 2.5 x 2.5 x 2.5 mm | 3 degree tilts and a shift | 0.15-0.36 mm | 0.000 mm |
| 2.5 x 2.5 x 3 mm | the same | 0.7-2.4 mm | 0.6-1.6 mm |
| 1.5 x 1.5 x 4.5 mm | a rotation in the slice plane only | 0.28 mm | 0.03 mm |
| 1.5 x 1.5 x 4.5 mm | a 3 degree tilt out of the slice plane | 1.9-3.5 mm | 0.7-0.8 mm |

(3dAllineate from the same starts: 0.03-0.08 mm.) It matters for thick-slice inplane anatomies
and for runs aligned directly. Not checked in MATLAB itself (the session could not read the
MATLAB sources): a synthetic pair with non-cubic source voxels through validation/
mralign_check.m would show it. If MATLAB does the same, the project's rule for a data error
applies -- fixed by default (the estimate made in millimetres), `matlab=True` reproducing
MATLAB -- but it changes every alignment of such a source, so it is his call. Until then: a
6-degree external run after mrAlign's own alignment of such a source says that the current
alignment is not a rigid body and starts from the nearest one.

**Decided and done, 2026-12-23/24 (his decision: a session started for it).** The cause is
MATLAB's too: read in mrTools' public sources (github.com/justingardner/mrTools, master --
the local copy cannot be read in that app), estMotion3.m has no voxel-size input, builds its
rotation columns from `meshgrid(1:size(vol1,2), ...)` index grids, and computeAlignment.m
composes its `M` unscaled (`xform = xform * M`). **Fixed by default**: estMotion3 gets the
sizes of the voxels it works on and estimates the rigid-body motion in units of length
(analysis/registration.py `est_motion3(..., voxel_size=)`, `voxel_size_scale`; align/compute.py
`AlignmentRun(..., matlab=None)`, `MATLAB_VOXEL_RIGID`); cubes take MATLAB's call unchanged,
bit for bit; `matlab=True` reproduces MATLAB. The table's cases after the fix (the same
phantom, from the headers, coarse then fine): 2.5 x 2.5 x 3 mm 0.2-0.5 mm from the truth over
eight phantoms (MATLAB's way 0.7-2.8), 1.5 x 1.5 x 4.5 mm 0.08-0.12 mm (3.3-3.6), all rigid
in mm to 1e-13 mm; docs/differences/mralign.md's first table has every figure. Tests:
tests/test_align_compute.py's last section (13 tests: a noise-free volume recovered to 3e-15
voxel, the phantoms, cubes bit for bit, `matlab=True` against the transcription of
estMotion3.m, voxels that differ in all three dimensions, a padded stack, Reverse Contrast).
One independent review (read-only): no defect in the numerics; its test gaps and the tool's
faults taken up. **Still his: MATLAB's own run** (not blocking; README, "mrAlign validation
against MATLAB"; suite `mralignvoxels`, 4 tests that skip until then) -- in the venv, a folder
that does not exist yet:
```
python tools/mralign_voxels_pair.py /tmp/mrpy_align_voxels
```
then in MATLAB (mrLoadRet and mrAlign not running; about a minute), after
`addpath(genpath('~/proj/mrTools')); addpath ~/proj/mrPyTools/validation`:
```
mralign_check('/tmp/mrpy_align_voxels/destination.nii', '/tmp/mrpy_align_voxels/source.nii', 200, 'reference_mralignvoxels.mat')
```
then
```
python tools/reference_manifest.py --update mralignvoxels
```
```
python -m pytest tests/test_align_voxels_reference.py --require-reference -rs -s
```
(the fourth argument keeps `reference_mralign.mat`, the real pair's, as it is). Expected, if
MATLAB does what its source says: MATLAB's alignment about 4.2 mm from the true one and 1 mm
off a rigid body, mrPyTools' default 0.2 mm; the port with `matlab=True` making MATLAB's
steps. The test file could only be exercised against a stand-in made by the port itself: a
first failure there may be the test's. **Calls made without him (open to his veto)**: the
voxel sizes are the header's `pixdim(2:4)` times the reduction factors; sizes equal to 1e-5
count as cubes; a run says once that it estimates in millimetres ('disp': the log and the
status bar); the window has no switch for MATLAB's estimate (a script's `matlab=True`, or
`compute.MATLAB_VOXEL_RIGID = True`); a source without usable voxel sizes is estimated in
voxels, and said. **Found beside it, his decision (HANDOFF, Development candidates 8)**:
motion compensation estimates its rigid-body motion in voxels too (estMotionIter3 /
estMotionInterp3 call estMotion3 the same way, in MATLAB and here) -- measured without noise:
a 1 degree nod on 2 x 2 x 3 mm voxels leaves 0.5 mm at the volume's corners where cubes leave
0.2, 3 degrees 1.5 mm; and the Rotation fields turn the destination's voxel coordinates (no
rigid-body rotation on a destination whose voxels are not cubes; the canonical volume's
usually are).

(e) **The reviews.** Two independent reviews were started -- one of the conversions, with the
real programs; one of the process handling and the window -- and he stopped both before they
reported (each new shell command of an agent asks him for an approval in that app). Their
experiment scripts were there; the main session ran thirty of them and took up what they
showed. **No reviewer's written report exists: an independent review of align/external.py is
still owed** (the next session, in an environment where agents can run).

- Confirmed right, beyond the tests: FLIRT's convention for 48 header pairs (every handedness,
  ten axis orders, oblique, affine truths: 0.0001 mm); AFNI's for sixteen (0.0002 mm), also
  that a header up to the 0.0057 degrees the code treats as cardinal costs 0.003 mm;
  FreeSurfer's LTA of both types for six (0.0002 mm); **the ANTs path against ITK** (SimpleITK
  in FSL's Python: the frames, a transform written by ITK, ITK's resampling, FreeSurfer's
  `lta_convert --outitk`, and a real ITK registration recovered to 0.13-0.27 mm) -- now a test;
  the real dialog's every popup entry, checkbox and text through `check_params`; Stop, close
  and Quit at every moment of a run in the window (no process, no temporary folder left); a
  temporary folder with a space in its path; a FreeSurfer without its license (the run says
  so); FLIRT and AFNI write nothing into the home folder.
- Found and fixed: **a Stop Computing arriving exactly when the run starts to count as
  computing was lost**, and **one arriving while the result was read was ignored** -- the
  alignment was replaced although the user had been told "Cancelling" (the order of the two
  flags; the stop flag looked at before it is cleared); **bbregister created
  `~/matlab/startup.m`** when the user had none (FreeSurfer's set-up script, which bbregister
  sources: `NO_FSFAST` is set now); the error box showed the first 1000 characters of a text
  that began with the command line, so the cause was cut off (now: what happened, the kept
  folder, the lines that look like the cause, the last lines, the command); the "not found"
  warning named the variable to set after 160 characters, the status bar shows 120 (now it
  comes first, with tcsh's `setenv`); **bbregister's destination check passed a destination
  whose header was up to 2 cm off** (correlation 0.6-0.97 against a least of 0.5: now a
  destination that correlates better 4 mm further along an axis is asked about -- 3 mm or
  more is noticed); a result that mirrors the source or turns it by more than 90 degrees was
  kept without a word (now asked about); an LTA of type 1 was read with the LTA's own source
  geometry (now with the frame the file was written with); the first search for a program
  could hold the window for 30 s per install that does not answer, without a sign (15 s now,
  with the wait cursor).
- Found and left (HANDOFF, Development candidates 8): mrAlign killed from outside leaves the
  program running to its end and its temporary folder in place; computeAlignment's own run has
  the first of the two Stop races too; 9 degrees of freedom scale along the source's axes in
  AFNI, and FLIRT's results with 9 were 3-8 mm off on the phantom; FLIRT ends 1-3 mm from the
  truth on synthetic pairs whatever its options (its own optimiser).
- Also changed by the main session after the builder's report: a 6-degree run asks about a
  current alignment that is not a rigid body only after an alignment computed with scaling
  (computeAlignment's flag); otherwise it says so and goes on -- with source voxels that are
  not cubes it would have asked after every alignment of mrAlign's own ((d)); the program's
  last word stays in the status bar for 20 s.

## Item (o): session 22, tutorial 8 (ROIs) and its film (2026-12-20)

What exists: docs/tutorials/08_rois.md; docs/tutorials/08_rois_video (index.html, sixteen scene
files in compositions/, README.md; in his working folder also assets/plates/*.mp4 and
preview.mp4, which git ignores); tools/roi_tutorial (the generator, README.md);
tests/test_tutorial_rois.py (sandbox part tut8: 3 passed). `hyperframes lint` (0.10.57): no
error, no warning; `hyperframes timeline --json` reads sixteen scenes back to back, 415 s.
**Not done: the render.** It needs a headless Chrome, and the sandbox's safety check refused to
unpack and run one (not to be worked around; he can ask for it by name).

(a) The render, on his Mac (Node.js 22.19 or later -- `node --version` -- and FFmpeg):
```
cd ~/proj/mrPyTools/docs/tutorials/08_rois_video
```
```
npx hyperframes@0.10.57 doctor
```
```
npx hyperframes@0.10.57 lint
```
```
npx hyperframes@0.10.57 render --quality draft --output renders/roi_tutorial_draft.mp4
```
```
npx hyperframes@0.10.57 render --quality delivery --output renders/roi_tutorial.mp4
```
(0.10.57: the version the project was linted with here.) The first use downloads the hyperframes
package and may download a headless Chrome; the page loads GSAP from a CDN. To send no usage
statistics: `setenv HYPERFRAMES_NO_TELEMETRY 1` (tcsh) first. What to
look at in the draft, against preview.mp4: (1) the words sit where the preview has them -- the
kicker, the title, the numbered steps in the right-hand column, no line running off the frame
or into the picture (the HTML's lines were wrapped with the fonts' own widths; the browser's
kerning makes them a little shorter); (2) each step lights up when the preview's does, and the
last one stays lit to the scene's end; (3) the plates play (no frozen or black footage: they
were encoded with a keyframe a second, which HyperFrames asks for) and fade from and to the
ground between scenes; (4) the cards (the opening, "Part 2", the end). If something is off,
`npx hyperframes@0.10.57 snapshot --at 20,45,120,300` writes stills (a new folder under
.hyperframes/artifacts/snapshots/) that a later session can read.

(b) Tutorial 8: his read; the script of "The numbers, in a script" on a session of his (it
opens read-only and saves nothing: needs the canonical volume and the session anatomy the
tutorial names, or his own names in their place); the click-through of part 1 is item (n)'s
(the same tools).

(c) His decisions: flat maps and surfaces in a tutorial now (HANDOFF, Open items (o) (3)); where
the footage lives; whether the film should have a voice (HyperFrames can add one; it is silent,
with every word on screen).

How it was checked here: every scene's steps assert what they did (corner counts, the corner
under the pointer, what the arrow keys moved, the brush's size, the count's words, no voxel in
two ROIs after Draw Around Other ROIs, the surface point picked up and put down); part 2's
numbers are measured in `scenes2.facts` with assertions (the voxels kept are the best covered,
the counts are round(n x volume ratio), ROI > Undo restores); one independent check of all 63
statements and the texts in the pictures against the code and MATLAB's (its report: 52 right,
10 imprecise, 1 wrong -- the end card named this tutorial before it was written --, and scene
3's corner nudge, which moved the whole outline: the arrow keys' step is a screen pixel, not an
image pixel; all changed, the scene rebuilt with assertions); a second independent review, of
the written tutorial, the two READMEs, the test and the film as changed (24 findings: the film's
footage is not in git and the text now says so; Undo after a conversion only for the selected
ROI; the script's block moved to the volume's middle; Convert coordinates' two dialogs; when
Only adopt xform is right; the greyed-out menu item; the pRF's own restriction rule; two texts
cut off in the pictures -- the key sheet's last row, the struct card's note -- which now carry
assertions that they fit; the house style; a stronger test); contact sheets and single frames
of every scene looked at.

## Item (n): session 22, the ROI polygon and line tools' editable corners (2026-12-19)

Nothing of it has run in a real window: the sandbox ran the Qt-free state machine
(tests/test_roi_tools.py), the window's tool code under a fake Qt with a real offscreen image
view (tools/sandbox_gl/fakeqt.py, example_roi_tool.py), and the new GUI tests' steps mirrored
that way on nineteen image shapes and canvas sizes.

(a) The GUI tests, the whole file (venv active, in the repository's folder; keep the mouse off
the window meanwhile):
```
python -m pytest -m gui tests/test_gui.py -rs --junitxml=validation/out/gui22.xml
```
New: test_polygon_corners_are_edited_before_the_polygon_is_accepted (the tool through the
window: handles, cursors, the status bar, Backspace, the first corner, Return, the ROI's voxels),
test_polygon_tool_on_real_mouse_events (Qt's own events on the canvas: clicks, a drag, a double
click that drags, a double click that ends), test_polygon_tool_follows_the_roipolygonmethod_preference.
Changed: test_calculate_distance_picks_points_on_the_flat and
test_calculate_distance_busy_cursor_covers_the_computation_only (a release after the double
click, which now ends the picking; a guard timer so that they cannot wait for ever),
test_draw_roi_rectangle_polygon_and_undo (a release before Esc). The three new ones stop with
"the image is too small on the screen for this test" if the tseries volume is shown smaller than
12 pixels per fifth of its width or height: widen the window's default then.

(b) The other tests:
```
python -m pytest -m "not gui" -rs --junitxml=validation/out/session22.xml
```

(c) The click-through, in a window opened read-only (`python -m mrpytools.gui <example session>
--read-only`: an ROI lives in the view, nothing is written unless it is saved):
1. A volume base, an overlay shown. **ROI > Create > Polygon**, a name; click five or six
   corners: a white outline with a dark edge, a white square on each corner, the outline running
   on to the pointer; the status bar says the clicks and keys.
2. The pointer on a corner: the square grows and turns yellow, the cursor is a hand, the outline
   no longer runs to the pointer. Drag it; let go.
3. The pointer on an edge: a fainter yellow square. Drag from there: a new corner comes out of
   the edge. A click on an edge instead adds a corner at the end (the outline shows it before
   the click), as a click anywhere does.
4. Backspace with the pointer on a corner removes that corner; away from the corners, the last.
5. Esc while a corner is dragged puts it back; Esc with nothing held cancels the drawing.
6. A click on the first corner: the outline closes and stays (the status bar says so). Clicks
   away from it add nothing, a click on an edge adds a corner, corners still drag. Backspace
   away from the corners opens it again.
7. Return: the ROI takes the pixels inside. **ROI > Undo** takes them back.
8. Again, ending with a double click where the last corner goes: the polygon is applied (with
   roiPolygonMethod 'getpts'). And: place a corner and at once press on it again and drag -- it
   only moves. A double click on an older corner or on an edge applies nothing.
9. A right-click adds a last corner and applies; a corner dragged past the image's border stops
   at it.
10. The feel of the distances with his mouse and with the trackpad: 6 pixels to take a corner, 4
    an edge, 5 make a drag (roi/tools.py PICK_PX, EDGE_PX, CLICK_PX). A polygon's corners cannot
    be clicked closer than 6 pixels to one another: press farther away and drag the new one in.
11. A flat map with a bright overlay: the outline shows on it; the same gestures.
12. The window resized in the middle of a drawing: the corners are still taken where they are
    drawn.
13. **Edit > Preferences**, roiPolygonMethod (its help text): 'roipoly' -- a double click closes
    the outline, Return or a double click away from it applies --; 'getptsNoDoubleClick' -- only
    Return applies. The preference is saved into ~/.mrDefaults.mat, which MATLAB reads too: put
    it back to what it was.
14. **ROI > Create > Line**: every click a point, also back on an older point; a point dragged;
    a point dragged out of a segment; a double click ends. **Plots > Calculate Distance** on a
    flat: the same picking, the distances as before; the status bar's prompt names the keys.
15. A surface base: the polygon tool as before (vertices, the click inside to finish).

(d) What to tell: anything that feels wrong in (c) -- the calls made without him are listed in
HANDOFF.md, "His calls, open to veto". (Which of Development candidates 0a he wants next: answered
2026-12-19 -- zoom and pan, then all six offered.)

**(a) and (b) are done** (2026-12-19, commit 10da99b): gui22.xml 206 of 206; session22.xml 5075
passed, 31 skipped, 0 failed. (c) is open.

### Zoom and pan of the 2-D image (the same session, commits 61f8432 and fffeede)

The tests (venv active, in the repository's folder; keep the mouse off the window meanwhile):
```
python -m pytest -m gui tests/test_gui.py -rs --junitxml=validation/out/gui23.xml
```
```
python -m pytest -m "not gui" -rs --junitxml=validation/out/session23.xml
```
New GUI tests: test_image_zoom_with_the_wheel_and_the_view_menu,
test_image_pan_by_dragging_and_scrolling, test_roi_polygon_in_a_zoomed_view. Their events are
made by the tests: they show how the code reads Qt's events, not what his devices send -- that is
this click-through (a window opened read-only on any session, a volume slice or a flat map):

- (z1) **Trackpad**: a pinch zooms about the pointer; a two-finger scroll moves the zoomed image,
  with momentum, and stops at the image's edges; on the fitted image a scroll does nothing and
  the status bar says how to zoom; Command + scroll zooms.
- (z2) **A mouse with a wheel**, if he uses one: a notch zooms about the pointer by 1.25. With
  "natural scrolling" on, away from the hand zooms out (the system's direction as it comes): is
  that the way he wants it? (One line to turn it: `event.inverted()` in gui/imageview.py `_wheel`.)
  A Magic Mouse scrolls as a trackpad does: it moves the image, Command makes it zoom.
- (z3) **Space held over the image**: the pointer becomes a hand, a drag moves the image, no
  click reaches the window; Space released: the pointer is as before. Space in a text box still
  types a space. The middle button, if he has one, drags the image too.
- (z4) **View > Zoom In / Zoom Out / Zoom to Fit**, Cmd =, Cmd +, Cmd -, Cmd 0; the status bar
  says the zoom; at the closest view 8 image pixels span the canvas' smaller side.
- (z5) The zoom stays over another slice, scan, overlay, an ROI shown or hidden; another base or
  another slice orientation shows the whole image; back from a surface or the multi-axis display
  the same base is as it was left.
- (z6) The window resized while zoomed: the same zoom and place.
- (z7) **ROI > Create > Polygon on a zoomed image**: corners are taken within 6 screen pixels at
  any zoom; zoom and move the image in the middle of the drawing (pinch, scroll, Space + drag):
  the corners stay on the image, the outline's dark edge stays one pixel wide, the rubber band
  ends at the pointer. A corner held while the image is pinched stays held.
- (z8) The mouse readout (the coordinates under the image) and Interrogate Overlay on a zoomed
  image: the voxel under the pointer.
- (z9) Backspace pressed with the pointer over the image and no tool active: nothing changes
  (before, vispy reset the view to the image's first pixel until the next redraw -- also on the
  surface and in the multi-axis display: try it there too).

### The six drawing features (the same session, commits 49ff204 to 7f32beb)

The tests are the two commands above with `gui24.xml` and `session24.xml` (run them once for
everything: zoom and pan and these). **Done, 2026-12-20, commit f83a5af: gui24.xml 216 of 216,
none skipped (the keys' test ran); session24.xml 5176 tests, none failed, 31 skipped.** New GUI
tests:
test_closed_polygon_is_dragged_whole_and_nudged_with_the_arrow_keys,
test_roi_tool_tints_the_pixels_it_would_take_and_counts_them,
test_freehand_tool_traces_an_outline_that_becomes_a_polygon, test_brush_paints_and_erases_voxels,
test_draw_around_other_rois, test_surface_polygon_point_is_picked_up_with_m_and_put_down,
test_roi_tool_keys_through_qts_shortcuts (the arrow keys and the tools' letters the way Qt takes
them, with View > Arrow Keys on and with a text field focused: it skips itself when the test
window is not the active window -- a skip there says the keys were not tested, not that they
work). The GUI run should count 216 tests. By hand
(a window opened read-only; a volume slice or a flat map unless a surface is named):

- (d1) **ROI > Create > Polygon**, a few corners, a click on the first one: the outline is
  closed. The pointer inside it shows four arrows; a drag from there moves the whole outline,
  and it stops at the image's edge.
- (d2) The arrow keys: with the pointer on a corner that corner moves a pixel a press (ten with
  Shift) and stays the keys' corner though it leaves the pointer; with the pointer elsewhere
  the whole outline moves. Before the first corner the arrow keys are View > Arrow Keys' (if
  that is on): is taking them over during a polygon right for him?
- (d3) While drawing, the pixels inside the corners are tinted in the ROI's colour and the
  right end of the status bar counts them; the tint follows a dragged corner; F hides and
  shows it. Is 35 % the right strength over his overlays? (gui/imageview.py FILL_ALPHA.)
- (d4) **ROI > Create > Freehand**: hold the button and trace a region, let go: an outline with
  handles, to adjust and accept with Return. Are there too many corners or too few? (roi/tools.py
  SIMPLIFY_PX: 1.5 screen pixels.) Zoomed in, the outline follows the trace more closely.
- (d5) **ROI > Create > Brush**: paint; ] and [ change the size (the circle around the pointer);
  a stroke with Option or Command held unpaints; Backspace takes back a stroke; Return applies.
  **ROI > Subtract > Brush** on the same ROI rubs voxels out.
- (d6) **ROI > Draw Around Other ROIs** (checked), ROI > Show > All Perimeter: draw a second ROI
  that laps over the first one's edge -- the tint stops at the first ROI, the status bar says
  how many pixels were left out, and the two ROIs share a border and no voxel. With ROI > Show
  > Selected the other ROI does not count: is "only the ROIs shown" the rule he wants?
- (d7) A surface base, **ROI > Create > Polygon**: click three or four boundary points; put the
  pointer near one and press M: the point comes to the pointer and goes with it, its paths too;
  turn the surface with a drag meanwhile; a click puts the point down; Esc instead puts it back.
  Then finish as before (Option- or right-click inside). Is M-and-click good enough, or should
  it be a real drag (more work: notes/06)?
- (d8) Calculate Distance and ROI > Create > Line: the arrow keys move a point or the line;
  no tint for Calculate Distance.
- (d9) The 2-D tools while zoomed: all of the above on an image zoomed and moved.

## Awaiting the user (as of the end of session 21)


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
   DONE 2026-12-15 15:58-16:02 (validation/out/session20b.xml): **102 of 102**, nothing skipped;
   his answer: the r2 = 0 fix stays (Decisions, "His answers of 2026-12-15"). **Left**: (1).

   (m) **Session 21 (the second design review's restructurings; notes/09_design_review_2.md)**:
   on his Mac, venv active. The non-GUI suite (pRF's engine, its records and the guard rails touch
   many files) and the GUI tests (test_gui.py's `_background_tsstats` helper changed: the
   Time Series Statistics scan list is selectInList's now):
   ```
   python -m pytest -m "not gui" -rs --junitxml=validation/out/session21.xml
   ```
   ```
   python -m pytest -m gui tests/test_gui.py -rs --junitxml=validation/out/gui21.xml
   ```
   Then a look at what changes on screen (all toward MATLAB): the overlay Min/Max boxes write
   'NaN' / 'Inf' / '1e+16' (were 'nan' / 'inf' / all digits); the depth, rotate and tilt boxes 5
   significant digits below 1 (a depth of 1/6: '0.16667' -- do the 44 px depth boxes show it
   whole?); Concatenate's "Select Scans" and Time Series Statistics' scan list end with an 'All'
   entry (the same scans ticked as before); a scan whose description is MATLAB's `[]` is listed
   '1:run01.nii (' as MATLAB lists it (pRF's "Choose scans", Concatenate's warp base-scan popup,
   File > Import > Group); the Average dialog reads '1,000' as 1000 and refuses '1_0'; a `[]` in
   the Average and Edit Overlay dialogs shows '' (was 'NaN'). Open to his veto (main-session
   calls, notes/09 and docs/differences/prf.md): **pRF's provenance records** are kept per scan in
   `d.mrpytoolsProvenance` (flat fields: the settings the fits used) and **only warn, never
   refuse**; the record's field names are the switches' (`fit_MATLAB_LM_SINGLE` true for a
   `matlab=True` LM fit, the value the fit used); the Gamma and Alpha boxes keep MATLAB's plain
   num2str ('0.5', where mlrGuiSet writes '0.500000': one line to change, if he wants MATLAB's).

0000a. **Model comparison (session 14 part 5, 2026-12-04)**. DONE: his choice of divNorm ((a):
   the port-only 'divNorm-neural', built), the model-recovery simulation, his choice on local
   optima (the option nestedStart, built, reviewed, fixed) and the simulation again (notes/08
   "Second run"). **Open**: (1) his veto or not on the refinement "'auto' is off with plain
   nelder-mead"; (2) his runs on the Mac: the GUI tests (`python -m pytest -m gui
   tests/test_gui.py -rs`: the rfType list and the nestedStart row changed), the pRF tests
   (`python -m pytest tests/test_prf*.py -rs`), the click-through (the nestedStart row and its
   tooltip; a divNorm-neural run with levenberg-marquardt on an ROI: the note, d.nestedStartWon;
   a divNorm + library run: the poles warning). (The optional simulation with --full-prefit and
   (3), the builds that followed -- the cross-validated mode, built in session 21 and kept here,
   the comparison tool, the real data -- went with the model comparison to a separate repository
   on 2026-12-22: HANDOFF.md, Open items (m).) Also open to his veto: crossval.py's calls
   (notes/08 "Implementation status").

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
