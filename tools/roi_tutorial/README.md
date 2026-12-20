# The ROI tutorial's film: how it is made

`docs/tutorials/08_rois_video` is a [HyperFrames](https://github.com/heygen-com/hyperframes)
project: HTML that HyperFrames renders to an MP4. This folder makes it.

Each scene of the film is two things:

- **a plate**: a full-frame video of what the program shows -- the image area, drawn by
  mrPyTools' own window code, the status bar's text, the pointer, the keys pressed and the menu
  items chosen -- or a diagram drawn from the program's numbers;
- **its words** -- a kicker, a title, numbered steps -- as HTML laid over the plate, lit in turn
  by a GSAP timeline.

Nothing here touches anyone's data: the session the film plays on is made up (`phantom.py`,
`world.py`), in a temporary folder, with a preferences file of its own.

| File | What it does |
|---|---|
| `phantom.py` | a schematic head defined by formulas: scalp, skull, a folded cortical ribbon; one patch of it is the film's "visual cortex", with a made-up retinotopic map |
| `world.py` | that head as an mrTools session: a 1 mm canonical volume, a 2.5 mm anatomy and a 3 mm scan aligned to it, a flat map and a surface of the patch, the map as an overlay |
| `stage.py` | the program's main window code and image view run without a display (the fake Qt of `tools/sandbox_gl`, vispy on Mesa under Xvfb), fed the events a user's mouse and keys give |
| `director.py` | a scene's actions sent to the stage frame by frame; writes the plate, a preview and the scene's track (its words and when each step begins) |
| `scenes0.py`, `scenes1.py`, `scenes2.py` | the scenes: the cards, part 1 (drawing), part 2 (coordinates). Part 2's words carry numbers measured from the session (`scenes2.facts`), with assertions; part 1's steps assert what they did |
| `diagrams.py` | part 2's diagrams, drawn from the ROI's coordinates, the images' sforms and the voxels the program's resampling keeps |
| `paint.py`, `words.py` | the plate's layout and drawing; the words' layout (wrapped with the fonts' own widths, so that the preview and the HTML agree line for line) |
| `run.py` | plays scenes and records them |
| `build_html.py` | writes `index.html` and `compositions/*.html` from the tracks, and copies the plates into the project |
| `preview.py`, `sheet.py` | one film of the previews; a contact sheet of a scene's sample frames |
| `fonts.py` | Inter and JetBrains Mono as TrueType files, from a HyperFrames install |

## Making it

`stage.py` needs the sandbox's display stand-in (`tools/sandbox_gl`: Linux, Xvfb, Mesa; its
`fakegl.py` and `fakeqt.py` say how), so the plates are made there, not on the Mac. It also needs
Pillow, ffmpeg and xvfb-run; `fonts.py` needs fontTools and brotli, and a HyperFrames package to
take the fonts from: `NODE_MODULES/hyperframes` below is where `npm install hyperframes` put it
(`node_modules/hyperframes`). From the repository's folder:

```sh
python3 -B tools/roi_tutorial/fonts.py NODE_MODULES/hyperframes
xvfb-run -a python3 -I -B tools/roi_tutorial/run.py tools/roi_tutorial/out c00_title s01_polygon s02_zoom s03_move s04_freehand
xvfb-run -a python3 -I -B tools/roi_tutorial/run.py tools/roi_tutorial/out s05_brush s06_around s07_surface c08_part2 s08_voxels s09_grids
xvfb-run -a python3 -I -B tools/roi_tutorial/run.py tools/roi_tutorial/out s10_depth s11_resample s12_data s13_remember c14_end
python3 -I -B tools/roi_tutorial/build_html.py tools/roi_tutorial/out docs/tutorials/08_rois_video
python3 -I -B tools/roi_tutorial/preview.py tools/roi_tutorial/out docs/tutorials/08_rois_video/preview.mp4
```

`run.py OUT all` records every scene in one go (about twelve minutes; the three commands above
keep each under the sandbox's ten). The scenes before the last one named that are not named are
played without drawing, in under a second each: they leave their ROIs for the ones that follow.
A scene's assertion that fails stops the run: the footage would not show what its words say.

What git keeps: this folder's code, and the project's `index.html`, `compositions/` and
`README.md`. What it does not (`.gitignore`): `out/`, `fonts/`, and the project's
`assets/plates/` (65 MB of video), `preview.mp4`, `renders/` and `.hyperframes/`.

## Changing it

- **Words**: `META` in `scenes0.py`, `scenes1.py`, `scenes2.py`; then record the scene again (its
  timing follows its words: a step stays the current one for its words / 3.2 + 0.7 seconds) and
  run `build_html.py`. A character outside the bundled Inter's Latin set stops `build_html.py`.
- **Actions**: the scene's function. Image coordinates are the flat map's (x = column, y = row);
  `World.border(x, m)` gives the row of an area border of the made-up map.
- **After a change, check**: `python3 tools/roi_tutorial/sheet.py tools/roi_tutorial/out s03_move`
  writes a contact sheet; `npx hyperframes lint` in the project folder checks the HTML;
  tests/test_tutorial_rois.py checks the project's structure and the numbers the written
  tutorial quotes from it. The written tutorial (docs/tutorials/08_rois.md) quotes four numbers
  from the film (V1's voxels, drawn and projected, on its grid and in the scan): change them
  there when they change here.
