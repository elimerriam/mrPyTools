"""The tutorial's cards: its opening, the second part's, its end -- the image area as it is at
that moment, a title and a few lines beside it."""

META = {
    "c00_title": dict(
        kind="card", kicker="mrPyTools · tutorial 8", title="Regions of interest",
        steps=["Part 1 · Drawing them: polygon, freehand, brush, and the polygon on a surface",
               "Part 2 · Where their coordinates live, and how they reach other images",
               "There is no sound: pause where you need to"]),
    "c08_part2": dict(
        kind="card", kicker="PART 2", title="Coordinates",
        steps=["What an ROI stores · every image's own grid · cortical depth · other bases · from an ROI to its data"]),
    "c14_end": dict(
        kind="card", kicker="mrPyTools", title="That is all",
        steps=["The same in writing: docs/tutorials/08_rois.md",
               "The image area is the program's own drawing; the diagrams are made from its numbers. The head "
               "is made up: no subject's data"]),
}


def c00_title(d):
    d.pointer_shown = False
    d.note = ""
    d.wait(8.5)


def c08_part2(d):
    d.pointer_shown = False
    d.note = ""
    d.wait(5.5)


def c14_end(d):
    st = d.st
    st.zoom(None)
    st.base("flat")
    st.alpha(0.72)                              # (the map's own opacity: world.py)
    st.depth(0.5, 0.5)
    st.show_rois("all perimeter")
    d.pointer_shown = False
    d.note = ""
    d.wait(7.5)


SCENES = {name: globals()[name] for name in META}
