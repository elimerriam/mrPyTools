"""GLM_v2's plotStims (Plugin/GLM_v2/newGlmAnalysis/plotStims.m, with its subfunction
plotFrame) and mrUtilities' randomColors, as FigureSpec items (plot/figure.py), for
plotExperimentalDesign (the design dialog's Show Design button, analysis/glmv2/dialogs.py) and
glmPlot.

``plot_stims(stimOnsets, stimDurations, framePeriod, colors, ylim, runTransitions)`` takes a
stimulus matrix -- one column per stimulus type (EV), one row per (sub)frame, non-zero where the
stimulus is on -- or MATLAB's cell of onset vectors with their durations (stimCell2Mat), and
returns a :class:`StimsPlot`: what MATLAB draws into the axes, computed Qt-free. MATLAB groups
the frames by the set of stimuli that are on (``unique(stimOnsets,'rows')``) and draws each run
of frames with the same set as one patch from ``framePeriod*first`` to ``framePeriod*last``
seconds, from far below to far above the axes' y limits (their range below and above them):
filled in the stimulus' colour for a lone stimulus, in diagonal stripes of each stimulus' colour
for several at once (plotFrame); the run transitions are dotted black lines at the end of each
run but the last; the x axis is 'Time (s)' from 0 to the matrix' length in seconds, the y limits
widen by a fifth of their range below, then by a fifth of the widened range above
(plotStims.m:46-47, one after the other).

Each stimulus' patches are one 'fill' :class:`~mrpytools.plot.figure.Trace` in its colour:
its polygons NaN-separated (each closed by repeating its first vertex), filled without edges
and opaque -- plotFrame's ``patch(..., 'edgecolor','none', 'facecolor', color)``, its
'faceAlpha',.5 commented out -- so a window draws MATLAB's filled boxes and stripes (the
patches of different stimuli never overlap: their order does not show). The polygons
themselves are also kept in ``StimsPlot.patches`` in MATLAB's drawing order; the run
transitions are the panel's dotted vertical lines (``StimsPlot.vlines``). :func:`stims_panel`
puts it all into a :class:`~mrpytools.plot.figure.Panel`, with MATLAB's legend (the stimuli
drawn -- a filled box each, as MATLAB's legend shows a patch --, then 'Run Transitions') in the
axes when asked; :func:`stims_legend_panel` puts that legend into a panel of its own instead
(:func:`legend_panel`: no axes, only the legend), as plotExperimentalDesign places it beside the
axes, in the eighth of the figure's width right of them (getGlmEVParamsGUI.m:395-396).
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field

import numpy as np

from ...mlab import cell_items, hsv, iscell, mround
from ...plot.figure import BLACK, Panel, Trace

__all__ = ["StimsPlot", "plot_stims", "plot_frame", "stims_panel", "stims_legend",
           "stims_legend_panel", "legend_panel", "random_colors"]


# ----------------------------------------------------------------------------- randomColors.m
def random_colors(n_colors) -> np.ndarray:
    """``cmap = randomColors(nColors)`` (mrUtilities): ``nColors`` RGB rows of ``hsv(nColors)*.7``
    taken in an order that keeps adjacent events' colours apart -- the cycle steps by
    ``round(nColors/2)`` and moves on past colours already used."""
    n = int(n_colors)
    if n <= 0:
        return np.zeros((0, 3))
    step = int(mround(n / 2))
    cycle_index = 0
    color_cycle = []
    for _ in range(n):
        cycle_index = (cycle_index + step) % n
        while cycle_index in color_cycle:
            cycle_index = (cycle_index + 1) % n
        color_cycle.append(cycle_index)
    cmap = hsv(n) * .7
    return cmap[np.asarray(color_cycle, dtype=int), :]


# -------------------------------------------------------------------------------- plotFrame
def plot_frame(left, right, bottom, top, colors) -> list:
    """``h = plotFrame(axesHandle, left, right, bottom, top, colors)``: the patches of one block
    of frames as ``(x, y, color, k)`` -- the polygon's vertices, its colour, and ``k``, the row
    of ``colors`` (0-based) it was drawn in. One colour: the rectangle. Several: for colour k
    of n, a stripe from the top edge to the left edge (its vertices ``[left+w*(k-1) top;
    left+w*k top; left top-h*k; left top-h*(k-1)]``, w and h the block's width and height over
    n) and one from the bottom edge to the right edge -- diagonal stripes across the block."""
    colors = np.atleast_2d(np.asarray(colors, dtype=float))
    if colors.shape[0] == 1:
        return [(np.array([left, right, right, left], dtype=float),
                 np.array([top, top, bottom, bottom], dtype=float), tuple(colors[0]), 0)]
    n = colors.shape[0]
    stripe_width = (right - left) / n
    stripe_height = (top - bottom) / n
    out = []
    for k in range(1, n + 1):
        c = tuple(colors[k - 1])
        out.append((np.array([left + stripe_width * (k - 1), left + stripe_width * k, left, left]),
                    np.array([top, top, top - stripe_height * k, top - stripe_height * (k - 1)]),
                    c, k - 1))
        out.append((np.array([left + stripe_width * (k - 1), left + stripe_width * k, right, right]),
                    np.array([bottom, bottom, top - stripe_height * k,
                              top - stripe_height * (k - 1)]), c, k - 1))
    return out


# --------------------------------------------------------------------------------- plotStims
@dataclass
class StimsPlot:
    """What :func:`plot_stims` draws.

    * ``traces``: one 'fill' Trace per stimulus drawn (stimulus order), its patches filled in
      its colour, without edges, NaN-separated; ``stim_traces[k]`` is stimulus k's Trace (None
      when it never appears) and ``drawn[k]`` whether it appears -- MATLAB's ``hStims > 0``,
      which picks the legend's entries;
    * ``patches``: ``(x, y, color, stimulus)`` per patch (closed polygons, 0-based stimulus
      index), in MATLAB's drawing order (later on top);
    * ``transitions``: the run transitions' times (s) -- MATLAB's ``hTransitions`` is empty when
      there are none -- drawn as ``vlines`` (dotted black);
    * ``xlim`` = (0, rows * framePeriod), ``ylim`` the given limits widened by a fifth of their
      range below, then by a fifth of the widened range above (plotStims.m:46-47: the top gains
      24% of the original range), ``bottom`` / ``top`` how far the patches reach, ``xlabel``
      'Time (s)'.
    """
    traces: list
    stim_traces: list
    drawn: list
    patches: list
    transitions: list
    xlim: tuple
    ylim: tuple
    bottom: float
    top: float
    xlabel: str = "Time (s)"
    vlines: list = field(default_factory=list)


def _stim_matrix(stim_onsets, stim_durations, run_transitions):
    """``stimCell2Mat(stimOnsets, stimDurations, runTransitions)`` (the core's port)."""
    from .design import stim_cell2mat
    out = stim_cell2mat(stim_onsets, stim_durations, run_transitions)
    return out[0] if isinstance(out, tuple) else out


def _same_size(durations, onsets) -> bool:
    """``all(size(stimDurations) == size(stimOnsets))`` for cells (or matrices)."""
    if iscell(onsets) != iscell(durations):
        return False
    if iscell(onsets):
        return len(cell_items(onsets)) == len(cell_items(durations))
    return np.shape(onsets) == np.shape(durations)


def plot_stims(stim_onsets, stim_durations=None, frame_period=None, colors=None, ylim=(0.0, 1.0),
               run_transitions=None) -> StimsPlot:
    """``[hStims, hTransitions] = plotStims(stimOnsets, stimDurations, framePeriod, colors,
    axesHandle, runTransitions)``.

    ``stim_onsets``: a frames x stimuli matrix (non-zero = on) or a cell (list) of onset vectors
    (frames, 1-based) -- converted with stimCell2Mat, applying ``stim_durations`` when they have
    the same size (otherwise they are ignored, as MATLAB does); ``frame_period`` the duration of
    one row in seconds (default 1); ``colors`` one RGB row per stimulus (default
    :func:`random_colors`); ``ylim`` the axes' y limits before the stimuli are drawn (MATLAB
    reads them from the axes: [0 1] for a new one); ``run_transitions`` n x 2 (first and last
    row of each run). Returns a :class:`StimsPlot`."""
    if frame_period is None or (np.size(frame_period) == 0):
        frame_period = 1.0
    frame_period = float(np.ravel(np.asarray(frame_period, dtype=float))[0])
    rt = None if run_transitions is None or np.size(run_transitions) == 0 else \
        np.atleast_2d(np.asarray(run_transitions, dtype=float))
    if stim_durations is not None and (np.size(stim_durations) == 0 if not iscell(stim_durations)
                                       else False):
        stim_durations = None
    if stim_durations is not None and not _same_size(stim_durations, stim_onsets):
        stim_durations = None
    if iscell(stim_onsets):
        stim_onsets = _stim_matrix(stim_onsets, stim_durations, rt)
    onsets = np.asarray(stim_onsets)
    if onsets.ndim == 1:
        onsets = onsets.reshape(-1, 1)
    n_rows, n_stims = onsets.shape
    if colors is None or np.size(colors) == 0:
        colors = random_colors(n_stims)
    colors = np.atleast_2d(np.asarray(colors, dtype=float))

    y0, y1 = (float(ylim[0]), float(ylim[1])) if ylim is not None else (0.0, 1.0)
    span = y1 - y0
    bottom, top = y0 - span, y1 + span
    # the bottom lowered by a fifth of the range, then the top raised by a fifth of the range
    # from that lowered bottom (plotStims.m:46-47, one after the other: 24% of the original)
    lo = y0 - .2 * span
    new_ylim = (lo, y1 + .2 * (y1 - lo))

    on = onsets != 0                                     # logical(stimOnsets)
    patches = []
    if n_rows:
        patterns, which = np.unique(on, axis=0, return_inverse=True)   # unique(...,'rows')
        which = np.ravel(which)
        for p_index in range(patterns.shape[0]):
            pattern = patterns[p_index]
            if not np.any(pattern):
                continue
            # blocks = reshape(find(diff([0;whichPatterns;0]==iPattern)),2,[])-1
            edges = np.flatnonzero(np.diff(np.r_[0, (which == p_index).astype(int), 0])) + 1
            blocks = edges.reshape(-1, 2).T - 1
            stims = np.flatnonzero(pattern)
            if stims.max() >= colors.shape[0]:
                raise IndexError("Index in position 1 exceeds array bounds (colors has "
                                 f"{colors.shape[0]} rows, stimulus {stims.max() + 1}).")
            for b in range(blocks.shape[1]):
                for x, y, c, k in plot_frame(frame_period * blocks[0, b], frame_period * blocks[1, b],
                                             bottom, top, colors[stims, :]):
                    patches.append((x, y, c, int(stims[k])))

    stim_traces, drawn, traces = [None] * n_stims, [False] * n_stims, []
    for k in range(n_stims):
        mine = [(x, y) for x, y, _c, s in patches if s == k]
        if not mine:
            continue
        # plotFrame's patches: 'edgecolor','none', the face opaque ('faceAlpha' commented out)
        xs = np.concatenate([np.r_[x, x[0], np.nan] for x, _ in mine])[:-1]
        ys = np.concatenate([np.r_[y, y[0], np.nan] for _, y in mine])[:-1]
        t = Trace(xs, ys, "fill", tuple(float(v) for v in colors[k]), alpha=1.0, edgecolor=None)
        stim_traces[k], drawn[k] = t, True
        traces.append(t)

    transitions = []
    if rt is not None:
        for i_run in range(rt.shape[0] - 1):
            transitions.append(float(rt[i_run, 1]) * frame_period)
    return StimsPlot(traces=traces, stim_traces=stim_traces, drawn=drawn, patches=patches,
                     transitions=transitions, xlim=(0.0, n_rows * frame_period), ylim=new_ylim,
                     bottom=bottom, top=top, vlines=[(x, BLACK, ":") for x in transitions])


def stims_legend(sp: StimsPlot, legend, transition_label="Run Transitions") -> list:
    """The legend entries of ``sp`` as plotExperimentalDesign makes them
    (getGlmEVParamsGUI.m:388-394): a Trace per stimulus drawn -- its fill, which a legend shows as
    a filled box -- labelled with its ``legend`` name (``legendStrings = EVnames(h>0)``), then,
    when there are run transitions, plotStims' dotted black line (':k') labelled
    ``transition_label``."""
    out = []
    for k, t in enumerate(sp.stim_traces):
        if t is None:
            continue
        label = str(legend[k]) if legend is not None and k < len(legend) else ""
        out.append(dataclasses.replace(t, label=label))
    if sp.transitions:
        out.append(Trace(np.array([np.nan]), np.array([np.nan]), "line", BLACK,
                         label=transition_label, linestyle=":"))     # plotStims' ':k'
    return out


def stims_panel(sp: StimsPlot, row=0, col=0, *, title="", legend=None,
                transition_label="Run Transitions", **kwargs) -> Panel:
    """A :class:`~mrpytools.plot.figure.Panel` showing ``sp``: its filled patches, the run
    transitions as dotted black vertical lines, MATLAB's limits and x label. ``legend``: one
    label per stimulus (plotExperimentalDesign's EVnames); the stimuli drawn get theirs
    (``legendStrings = EVnames(h>0)``) and, when there are run transitions, a black entry
    ``transition_label`` follows -- a legend in the axes (:func:`stims_legend_panel` puts it
    beside them, where plotExperimentalDesign does). Other keyword arguments go to the Panel
    (rowspan, colspan, tag, ...)."""
    if legend is None:
        traces = [dataclasses.replace(t, label="") for t in sp.stim_traces if t is not None]
    else:
        traces = stims_legend(sp, legend, transition_label)
    return Panel(row, col, title=title, xlabel=sp.xlabel, traces=traces, xlim=sp.xlim,
                 ylim=sp.ylim, vlines=list(sp.vlines), legend=legend is not None, **kwargs)


def legend_panel(entries, row=0, col=0, *, rowspan=1, colspan=1, tag="") -> Panel:
    """A panel without axes that holds only a legend -- MATLAB's legend placed in a box of its
    own beside the axes ('box','off'): one entry per Trace of ``entries``, with its label and
    look (a 'fill' -- a filled box, as MATLAB's legend shows a patch --, a line with its line
    style and colour, a marker), its data moved outside the panel's limits so that only the
    legend shows."""
    traces = []
    for t in entries:
        if t.style == "fill":
            xy = dict(x=np.array([-10.0, -9.0, -9.0, -10.0]),
                      y=np.array([-10.0, -10.0, -9.0, -9.0]))
        else:
            xy = dict(x=np.array([-10.0]), y=np.array([-10.0]))
        traces.append(dataclasses.replace(t, err=None, **xy))
    return Panel(row, col, rowspan=rowspan, colspan=colspan, traces=traces, legend=True,
                 axis_off=True, xlim=(0.0, 1.0), ylim=(0.0, 1.0), tag=tag)


def stims_legend_panel(sp: StimsPlot, legend, row=0, col=0, *, transition_label="Run Transitions",
                       **kwargs) -> Panel:
    """``sp``'s legend (:func:`stims_legend`) in a panel of its own (:func:`legend_panel`):
    plotExperimentalDesign's ``legend(h, legendStrings, 'position', getSubplotPosition(2, cScan,
    [7 1], ...))``, the column right of the axes. Other keyword arguments go to
    :func:`legend_panel` (rowspan, colspan, tag)."""
    return legend_panel(stims_legend(sp, legend, transition_label), row, col, **kwargs)
