"""mrAlign's state: MATLAB's ``global ALIGN`` (mrAlign.m, mrAlignGUI_OpeningFcn) and what the
controls of mrAlignGUI.fig hold.

MATLAB keeps half of mrAlign's state in ``ALIGN`` and half in the figure's uicontrols, which the
callbacks read back (getGuiXform reads the six text fields with str2double, refreshAlignDisplay
reads the alpha slider and the three toggle buttons). :class:`AlignState` holds both, so that the
whole program runs without Qt: the window (gui/alignwindow.py) shows what :class:`AlignGui`
holds and writes the user's edits into it; tests drive the same objects.

Field names: the snake_case of ALIGN's (``volumePath`` -> ``volume_path``, ``guiXform`` ->
``gui_xform``, ...); the comments give MATLAB's name where it differs more. Numbers keep
MATLAB's conventions: ``coords`` and ``slice_orientation`` are 1-based, ``crop`` is
selectCropRegion's 1-based inclusive ``[[y0 x0 z0], [y1 x1 z1]]``, the 4x4 ``xform`` maps
0-based (NIfTI) inplane voxel coordinates to volume voxel coordinates as MATLAB's does (the
shiftOriginXform is applied where MATLAB applies it).

Who changes what (the modules of this package): fileops / manual / talairach (the menus),
compute (an alignment run), display (nothing: it only reads). After a command the state asks for
a redraw through :meth:`AlignState.request_refresh` (MATLAB's ``refreshAlignDisplay(handles)`` at
the end of nearly every callback); the window sets :attr:`AlignState.refresh_hook`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import numpy as np

from .. import mlab

__all__ = ["AlignGui", "AlignState", "new_state", "MENU_TAGS", "MENU_BAR", "PORT_ONLY_TAGS",
           "MRALIGN_VERSION"]

# mrAlign.m: ALIGN.version = mrLoadRetVersion (mrLoadRetVersion.m; core/mrinit.py)
MRALIGN_VERSION = 4.7

# mrAlignGUI.fig's menu items, by Tag, in the menus' order (label, separator above, initially
# enabled). The window builds its menu bar from this table; commands enable / disable items
# through AlignGui.menu_enabled (MATLAB's set(handles.<tag>,'Enable',...)). Not in the .fig:
# the 'Compute Alignment with' submenu (PORT_ONLY_TAGS) -- the alignment computed by an external
# program (align/external.py).
MENU_TAGS = {
    "fileMenu": ("File", [
        ("loadVolMenuItem", "Load Destination (volume)", False, True),
        ("loadInplaneMenuItem", "Load Source (inplane)", False, True),
        ("loadSourceAsDestination", "Reload Source as Destination", False, False),
        ("saveAlignMenuItem", "Save Alignment", True, True),
        ("saveAlignToFileMenuItem", "Save Alignment to File(s)", False, True),
        ("saveAlignedSourceMenuItem", "Save Resampled Source", True, True),
        ("saveResampledDestination", "Save Resampled Destination", False, True),
        ("importMenu", "Import", True, True),           # submenu
        ("exportMenu", "Export", False, True),          # submenu
        ("setBaseCoordinateFrameMenuItem", "Set Base Coordinate Frame", True, False),
        ("writeTifMenuItem", "Write Tif Image", True, True),
        ("quitMenuItem", "Quit", True, True),
    ]),
    "importMenu": ("Import", [
        ("importAlignMenuItem", "Import Alignment", False, True),
        ("composeAlignmentMenuItem", "Import and Compose Alignments", False, True),
        ("importOldAlignMenuItem", "Import from mrAlign-4.2 (or earlier)", False, True),
        ("importAlignFromFlirtMenuItem", "import from FLIRT alignment text file", False, True),
    ]),
    "exportMenu": ("Export", [
        ("exportAlignMenuItem", "Export Alignment", False, True),
        ("exportOldAlignMenuItem", "Export to mrLoadRet-3.1 (or earlier)", False, True),
        ("exportMrLoadRet4", "Export to mrLoadRet-4.5", False, True),
    ]),
    "editMenu": ("Edit", [
        ("prefMenu", "Preferences", False, True),
    ]),
    "manualAlignmentMenu": ("Manual Alignment", [
        ("initializeIdentityMenuItem", "Set Alignment to Identity", False, True),
        ("flipXMenuItem", "Flip X", True, True),
        ("flipYMenuItem", "Flip Y", False, True),
        ("flipZMenuItem", "Flip Z", False, True),
        ("swapXYmenuItem", "Swap XY", True, True),
        ("swapYZmenuItem", "Swap YZ", False, True),
        ("swapXZmenuItem", "Swap XZ", False, True),
        ("setSform", "Set sform", True, True),
        ("setSourceToDestination", "Set src to dest xform", False, True),
    ]),
    "computeAlignmentMenu": ("Compute Alignment", [
        ("initializeFromQformMenuItem", "Initialize Alignment from Header (qform)", False, True),
        ("cropInplanesMenuItem", "Set Crop Region", True, True),
        ("resetCropInplanesMenuItem", "Reset Crop Region", False, True),
        ("coarseAlignmentMenuItem", "Compute Coarse Alignment", True, True),
        ("fineAlignmentMenuItem", "Compute Alignment", False, True),
        ("externalAlignmentMenu", "Compute Alignment with", False, True),   # submenu (the port's)
        ("stopComputingMenuItem", "Stop Computing", True, True),
        ("undoLastAlignmentMenuItem", "Undo Last Alignment", False, True),
        ("advancedAlignmentMenuItem", "Advanced Alignment Menu", True, True),
    ]),
    "externalAlignmentMenu": ("Compute Alignment with", [
        ("antsAlignmentMenuItem", "ANTs", False, True),
        ("afniAlignmentMenuItem", "AFNI", False, True),
        ("flirtAlignmentMenuItem", "FSL FLIRT", False, True),
        ("bbregisterAlignmentMenuItem", "FreeSurfer bbregister (boundary-based)", False, True),
    ]),
    "checkAlignmentMenu": ("Check Alignment", [
        ("showMosaicMenuItem", "Show Mosaic", False, True),
        ("jointHistogramMenuItem", "Joint Histogram", False, True),
    ]),
    "talMenu": ("Talairach", [
        ("setTalXform", "Set Talairach Tranform", False, False),     # (MATLAB's spelling)
        ("exportTal2Session", "Export Talairach to mrLR4.5", False, False),
    ]),
}
# the menu bar's order (mrAlignGUI.fig's children order of the top-level uimenus)
MENU_BAR = ["fileMenu", "editMenu", "manualAlignmentMenu", "computeAlignmentMenu",
            "checkAlignmentMenu", "talMenu"]
#: the menu items mrAlignGUI.fig does not have (the 'Compute Alignment with' submenu and its
#: items, one per external program: align/external.py METHODS)
PORT_ONLY_TAGS = frozenset({"externalAlignmentMenu"}
                           | {tag for tag, *_ in MENU_TAGS["externalAlignmentMenu"][1]})


def _initial_menu_enabled() -> dict:
    """Every menu item's Enable as mrAlignGUI.fig has it, then as mrAlignGUI_OpeningFcn sets it
    (setTalXform and exportTal2Session off)."""
    out = {}
    for _menu, (_label, items) in MENU_TAGS.items():
        for tag, _lab, _sep, enabled in items:
            out[tag] = bool(enabled)
    return out


@dataclass
class AlignGui:
    """What mrAlignGUI's controls hold (the window shows it; commands read and write it).

    ``trans`` / ``rot``: the six text fields' strings, as MATLAB keeps them (setAlignGUI writes
    ``num2str(value)``, getGuiXform and getAlignGUI read ``str2double`` with NaN -> 0), so a
    value set by a command shows -- and is read back -- with num2str's 5 significant digits as
    in MATLAB. ``orientation``: which radio button is on ('sagittal', 'coronal', 'axial').
    ``slice_min`` / ``slice_max`` / ``slice_step``: the slice slider's Min, Max and SliderStep
    (setAlignGUI 'nSlices'); its value is ALIGN.coords(sliceOrientation). ``alpha``: the
    transparency slider (0..1, 1 at start). ``overlay`` / ``transpose`` / ``flip``: the three
    toggle buttons. ``title``: the figure's Name. ``menu_enabled``: Enable of each menu item by
    its Tag (MENU_TAGS)."""

    trans: list = field(default_factory=lambda: ["0", "0", "0"])
    rot: list = field(default_factory=lambda: ["0", "0", "0"])
    orientation: str = "sagittal"
    slice_min: float = 1.0
    slice_max: float = 64.0
    slice_step: tuple = (1 / 63, 10 / 63)
    alpha: float = 1.0
    overlay: bool = True
    transpose: bool = False
    flip: bool = False
    title: str = "mrAlignGUI"
    menu_enabled: dict = field(default_factory=_initial_menu_enabled)

    def set_values(self, which: str, values) -> None:
        """setAlignGUI(handles, 'trans' | 'rot', value): each field gets ``num2str(value(i))``."""
        if which not in ("trans", "rot"):
            raise ValueError(f"Invalid field for setAlignGUI: {which}")
        setattr(self, which, [mlab.num2str(float(np.asarray(v, dtype=float).item()))
                              for v in np.ravel(values)[:3]])

    def get_values(self, which: str) -> np.ndarray:
        """getAlignGUI / getGuiXform's read of three fields: ``str2double`` each (mlab.str2double:
        MATLAB's rules -- '1,000' is 1000, '0x10' 16, '1_0' and '1d3' are NaN), NaN -> 0.

        A field holding a complex number ('1+2i'): MATLAB's trans / rot -- and so ALIGN.guiXform
        -- become complex, and its redraw fails (recorded by mralignfile_check, case
        fieldsComplex: interp3's 'Input coordinates must be real.' in transformInplanes <-
        refreshAlignDisplay), as every later redraw does until the text is changed; here the real
        part is used (a complex value with a NaN part, which MATLAB's isnan sees, is 0)."""
        out = np.zeros(3)
        for i, s in enumerate(getattr(self, which)):
            v = mlab.str2double(str(s))
            if isinstance(v, complex):
                v = float("nan") if (np.isnan(v.real) or np.isnan(v.imag)) else v.real
            out[i] = 0.0 if np.isnan(v) else v
        return out


@dataclass
class AlignState:
    """MATLAB's ``global ALIGN`` (mrAlign.m's fields, mrAlignGUI_OpeningFcn's initial values)
    and :class:`AlignGui`. Make one with :func:`new_state`."""

    version: float = MRALIGN_VERSION

    # destination ("volume")
    volume_path: Optional[str] = None          # volumePath
    volume: Optional[np.ndarray] = None
    volume_hdr: Any = None                     # volumeHdr (MatStruct: io/nifti header)
    vol_size: tuple = (64, 64, 64)             # volSize (OpeningFcn: [64 64 64])
    volume_voxel_size: Optional[np.ndarray] = None
    volume_permutation: np.ndarray = field(default_factory=lambda: np.eye(3))
    volume_clip: Optional[np.ndarray] = None
    vol_base: Any = None                       # volBase (the base struct of the volume's .mat)

    # source ("inplanes")
    inplane_path: Optional[str] = None
    inplanes: Optional[np.ndarray] = None
    inplane_hdr: Any = None
    inplane_size: tuple = (64, 64, 64)         # inplaneSize (OpeningFcn: [64 64 64])
    inplane_voxel_size: Optional[np.ndarray] = None
    inplanes_clip: Optional[np.ndarray] = None
    inplane_base: Any = None

    # the alignment
    crop: Optional[np.ndarray] = None          # 2x3, selectCropRegion's; None = MATLAB's []
    gui_xform: np.ndarray = field(default_factory=lambda: np.eye(4))   # guiXform
    xform: np.ndarray = field(default_factory=lambda: np.eye(4))       # inplane -> volume voxels
    xform_ic_correction: Optional[np.ndarray] = None    # xformICCorrection
    old_xform: Optional[np.ndarray] = None              # oldXform (Undo Last Alignment)
    old_gui_rotation: Optional[np.ndarray] = None       # oldGuiRotation
    old_gui_translation: Optional[np.ndarray] = None    # oldGuiTranslation
    n_iter: int = 200                                   # NIter
    slice_orientation: int = 1                          # 1..3: the volume dimension sliced
    coords: list = field(default_factory=lambda: [1, 1, 1])
    currently_computing_alignment: bool = False
    stop_computing_alignment: bool = False

    # the Advanced Alignment Menu's options
    robust_alignment: bool = True
    rigid_body_alignment: bool = True
    reverse_contrast_alignment: bool = False
    ignore_zero_voxels: bool = True
    display_alignment_steps: bool = True
    min_coarse_voxel_size: float = 3.0
    min_fine_voxel_size: float = 0.5
    min_epi_coarse_voxel_size: float = 2.0
    min_epi_fine_voxel_size: float = 0.5

    # what the last alignment / check left (checkAlignment reuses them)
    corrected_inplanes: Optional[np.ndarray] = None
    corrected_volume: Optional[np.ndarray] = None
    reversed_contrast: int = 0
    xform_is_rigid_body: bool = True

    base_cmap: np.ndarray = field(default_factory=lambda: mlab.gray(256))
    overlay_cmap: np.ndarray = field(default_factory=lambda: mlab.hot(272)[16:])

    gui: AlignGui = field(default_factory=AlignGui)

    # no MATLAB counterpart: refuse every command that writes a file (python -m mrpytools.align
    # --read-only), and the window's redraw hook
    read_only: bool = False
    refresh_hook: Optional[Callable[["AlignState"], None]] = None

    def request_refresh(self) -> None:
        """MATLAB's ``refreshAlignDisplay(handles)`` at the end of a callback: tells the window
        (if any) to redraw; the drawing itself is display.refresh_align_display."""
        if self.refresh_hook is not None:
            self.refresh_hook(self)

    @property
    def composed_xform(self) -> np.ndarray:
        """``ALIGN.guiXform * ALIGN.xform``: the alignment the display and the saves use."""
        return np.asarray(self.gui_xform, dtype=float) @ np.asarray(self.xform, dtype=float)


def new_state(*, read_only: bool = False) -> AlignState:
    """The state mrAlign.m and mrAlignGUI_OpeningFcn leave: identity xforms, volSize and
    inplaneSize [64 64 64], the sagittal button on, the alpha slider at 1, Overlay on, Transpose
    and Flip off, rotation and translation '0', setTalXform and exportTal2Session disabled."""
    s = AlignState(read_only=read_only)
    s.gui.set_values("rot", [0, 0, 0])
    s.gui.set_values("trans", [0, 0, 0])
    return s
