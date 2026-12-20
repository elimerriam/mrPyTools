# The film of tutorial 8: regions of interest

A seven-minute film, without sound, of [tutorial 8](../08_rois.md): drawing ROIs with the new
tools, then where an ROI's coordinates live and how they reach other images. It is a
[HyperFrames](https://github.com/heygen-com/hyperframes) project: `index.html` mounts sixteen
scenes (`compositions/`), each a video (`assets/plates/`: the program at work, a diagram or a
card) with its words laid over it in HTML. HyperFrames renders it to an MP4.

## Render it

Rendering needs the sixteen plates in `assets/plates/` (`c00_title.mp4` to `s13_remember.mp4`).
Neither they nor `preview.mp4` are in git (65 MB and 20 MB): a fresh clone has none,
`hyperframes lint` then reports a missing file for every scene, and a render shows the words
over an empty frame. Make them first (`tools/roi_tutorial/README.md`: on Linux), or copy
`assets/plates/` from a computer that has them. `preview.mp4`, made with the plates, is a draft
of the film to look at before rendering: the plates with the words drawn at the same places.

You also need Node.js 22.19 or later and FFmpeg. In a terminal:

```sh
cd ~/proj/mrPyTools/docs/tutorials/08_rois_video
npx hyperframes@0.10.57 doctor
npx hyperframes@0.10.57 lint
npx hyperframes@0.10.57 render --quality draft --output renders/roi_tutorial_draft.mp4
npx hyperframes@0.10.57 render --quality delivery --output renders/roi_tutorial.mp4
```

(Change `~/proj/mrPyTools` if mrPyTools lives somewhere else.) `doctor` says what is missing; the
first render may download the headless Chrome HyperFrames draws with. `draft` is fast and good
enough to check the film; `delivery` is the one to keep. The words are drawn in Inter, which
HyperFrames brings along; the page loads GSAP from a CDN, so the render needs the network.
0.10.57 is the version the project was checked with (`lint`: no error, no warning); without
`@0.10.57` npx takes the newest release, which may render the same project differently.

To look at one scene, or at single frames:

```sh
npx hyperframes@0.10.57 render -c compositions/s03_move.html --quality draft --output renders/s03_move.mp4
npx hyperframes@0.10.57 snapshot --at 20,45,120,300
```

(`snapshot` writes PNGs of the film at those seconds, and one of its end, into a new folder
under `.hyperframes/artifacts/snapshots/` each time.)

HyperFrames' command-line tool sends usage statistics to its maker unless told not to (its
first run only shows a notice). To turn that off for a terminal, set this before the commands
above. In tcsh:

```sh
setenv HYPERFRAMES_NO_TELEMETRY 1
```

In zsh or bash:

```sh
export HYPERFRAMES_NO_TELEMETRY=1
```

(Only the values 1, true, yes and on switch it off: `echo $HYPERFRAMES_NO_TELEMETRY` should
print 1.) The tool may also print notices about updates, "skills" for AI coding tools and
feedback: none is needed for a render.

## Change it

The words of a scene are in its file, one line of text a `<div>`, placed line by line; the times
its steps light up are in the script at the file's end, in seconds from the scene's start.
Small changes can be made there. For anything that changes a line's length, or the footage,
change `tools/roi_tutorial` and build again: the files here are written by its `build_html.py`.

| Scene | What it shows |
|---|---|
| `c00_title`, `c08_part2`, `c14_end` | the cards |
| `s01_polygon` | a polygon whose corners are handles: drag a corner, drag an edge, Backspace, the tint, Return |
| `s02_zoom` | zoom and pan in the middle of a drawing |
| `s03_move` | close the outline, move all of it, the arrow keys |
| `s04_freehand` | trace, let go, edit |
| `s05_brush` | the brush, its size, unpainting, the eraser |
| `s06_around` | Draw Around Other ROIs |
| `s07_surface` | on a surface: M picks up a point |
| `s08_voxels` | an ROI is a list of voxels |
| `s09_grids` | every image has its own grid |
| `s10_depth` | on a flat map, an ROI is one voxel deep |
| `s11_resample` | on another base: resampled, its volume kept |
| `s12_data` | from an ROI to its data |
| `s13_remember` | what to remember, and the keys |

Nothing in the film is a subject's data: the head is made up (`tools/roi_tutorial/phantom.py`).
The film does not show the dialogs (the new ROI's name and colour; Convert cortical depth's two):
[the text](../08_rois.md) says what to answer.
