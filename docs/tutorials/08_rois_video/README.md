# The film of tutorial 8: regions of interest

A seven-minute film, without sound, of [tutorial 8](../08_rois.md): drawing ROIs with the new
tools, then where an ROI's coordinates live and how they reach other images. It is a
[HyperFrames](https://github.com/heygen-com/hyperframes) project: `index.html` mounts sixteen
scenes (`compositions/`), each a video of the program at work (`assets/plates/`) with its words
laid over it in HTML. HyperFrames renders it to an MP4.

The plates are not in git (65 MB): they are made by `tools/roi_tutorial` (its README says how),
and `preview.mp4`, made with them, is a draft of the film to look at before rendering.

## Render it

You need Node.js 22.19 or later and FFmpeg. In a terminal:

```sh
cd ~/proj/mrPyTools/docs/tutorials/08_rois_video
npx hyperframes doctor
npx hyperframes lint
npx hyperframes render --quality draft --output renders/roi_tutorial_draft.mp4
npx hyperframes render --quality delivery --output renders/roi_tutorial.mp4
```

(Change `~/proj/mrPyTools` if mrPyTools lives somewhere else.) `doctor` says what is missing; the
first render downloads the headless Chrome HyperFrames draws with. `draft` is fast and good
enough to check the film; `delivery` is the one to keep. The words are drawn in Inter, which
HyperFrames brings along; the page loads GSAP from a CDN, so the render needs the network.

To look at one scene, or at single frames:

```sh
npx hyperframes render -c compositions/s03_move.html --quality draft --output renders/s03_move.mp4
npx hyperframes snapshot --at 20,45,120,300
```

(`snapshot` writes PNGs of the film at those seconds into `.hyperframes/artifacts/snapshots/`.)

HyperFrames' command-line tool sends usage statistics to its maker unless told not to. To turn
that off, set `HYPERFRAMES_NO_TELEMETRY` to 1 before the commands above: in tcsh
`setenv HYPERFRAMES_NO_TELEMETRY 1`, in zsh or bash `export HYPERFRAMES_NO_TELEMETRY=1`.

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
