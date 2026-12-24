# Tutorial 3: Align the session to the subject's anatomy

The runs of a session are recorded in the scanner's coordinates, and the subject's head lies
somewhere else in the scanner every time they lie down. To show results on the subject's
high-resolution anatomy, its surfaces and flat maps, and to combine sessions, every session of a
subject is aligned to one *canonical* volume anatomy of that subject. mrAlign finds the alignment,
and **Export to mrLoadRet-4.5** stores it in the session. This tutorial aligns the session from
tutorials [1](01_new_session.md) and [2](02_motion_compensation.md). Allow about twenty minutes,
not counting making the canonical volume.

You will:

1. open mrAlign with the canonical volume and the session's own anatomy,
2. align the session anatomy to the volume and check the result,
3. save that alignment,
4. align the runs to the session anatomy,
5. export the alignment to the session, and
6. open the session again and check the result.

At the end you'll find what to do for a session without its own anatomy, how to compute the
alignment with ANTs, AFNI, FSL FLIRT or FreeSurfer's bbregister, how to script the steps, and what
to do when something goes wrong.

## Before you start

You need three things:

- the session after tutorial 2, with its MotionComp group;
- the anatomy acquired in the same scan session, `Anatomy/anat_t1.nii`, uncompressed, since Save
  Alignment writes into its header (an inplane anatomy works the same way);
- the subject's canonical volume (next section).

You will load one of the runs in step 4, so note its file name first, in the session's mrLoadRet
window (if the window isn't open from tutorial 2, open it with `mrpytools gui` as in step 6).
Select the MotionComp group and its scan 1, choose **Edit > Scan > Info**, and write down its
Filename (something like `tseries-261204-153210.img`). Then close the window with **File > Quit**,
and close the session in MATLAB's mrLoadRet too if it is open there. A window left open during the
export keeps the old alignment, and when it closes it saves its base anatomies, with that old
alignment, back into the session.

> **If you know MATLAB mrTools:** this is mrAlign, with the same window, menus and steps as the
> alignment in mrTools' retinotopy tutorial. `mrpytools align` starts it as a program of its own,
> and can load the two volumes at once.

## Why two steps

Each NIfTI header holds two transforms from voxels to millimetres. The *qform* records where the
scanner placed each voxel. The *sform* is the one mrTools uses for alignment: mrLoadRet places
images by their sforms, and Save Alignment and the export replace the sform.

Export to mrLoadRet-4.5 writes one transform into every run: the transform between the voxels of
the image loaded as source and the canonical volume. That only fits the runs if the source is a
run: in practice the mean image of one. A mean EPI image is a poor image to align to a T1 volume
from another session (low resolution, distortions, different contrast). So mrTools aligns in two
steps:

- First the session anatomy (sharp, with the same T1 contrast as the volume) to the volume.
- Then the mean EPI image to the session anatomy. Both come from the same session, so their
  headers already line them up.

## The canonical volume

The canonical volume is one high-resolution T1 image per subject, used for every session of that
subject. Its header must give it a coordinate frame (an sform with sform_code 1 or 3). The usual
source is FreeSurfer's: `<subject>/surfRelax/<subject>_mprage_pp.img` in the subject's FreeSurfer
folder. The examples use `~/data/freesurfer/s0123/surfRelax/s0123_mprage_pp.img`.

To make it, choose **File > Base anatomy > Import FreeSurfer subject...** in a mrLoadRet window on
any session (MATLAB's `mlrImportFreeSurfer` makes the same files). Proceed as follows:

1. Choose the subject's FreeSurfer folder, the one holding `mri/` and `surf/`.
2. It writes a `surfRelax` folder inside it, with the volume and the surfaces that a later
   tutorial uses. Its extension follows the niftiFileExtension preference (`.img` or `.nii`).
3. It then offers to import a surface: Cancel if you only want the volume for now.

If `surfRelax` exists already, choose **Import existing** when asked. Convert again would replace
the volume that the subject's other sessions are aligned to. The command writes into the subject's
FreeSurfer folder, so if that folder is shared, ask whoever looks after it, or work on a copy.

Without FreeSurfer, use a 1 mm T1 image of the subject straight from dcm2niix (which gives it a
coordinate frame). Keep a copy in a folder of its own for the subject's canonical anatomy, for
example:

```sh
mkdir ~/data/anatomy
mkdir ~/data/anatomy/s0123
cp -n ~/scans/s0123_nifti/t1_mprage_3.nii ~/data/anatomy/s0123/s0123_t1.nii
```

A tip: set the **volumeDirectory** preference (**Edit > Preferences** in the mrLoadRet window) to
the folder that holds your subjects, here `~/data/freesurfer`. mrAlign's **File > Load
Destination (volume)** and mrLoadRet's **File > Base anatomy > Load from volume directory** then
start there. The preference is saved in `~/.mrDefaults.mat`, which MATLAB mrTools shares.

## Step 1: open mrAlign

Start mrAlign from the session folder, with the canonical volume (the *destination*) first and
the session anatomy (the *source*) second:

```sh
cd ~/data/s012320261204
mrpytools align ~/data/freesurfer/s0123/surfRelax/s0123_mprage_pp.img Anatomy/anat_t1.nii
```

(Without the two file names, the window opens empty: load them with **File > Load Destination
(volume)** and **File > Load Source (inplane)**.) Starting in the session folder makes the file
dialogs start there, and lets the export at the end find the session.

The window shows a slice of the destination in grey with the source on top in colour, as the
current alignment places it. Use these controls to inspect it:

- **sagittal / coronal / axial** choose the slice direction, and the **Slice** slider moves
  through the slices.
- **Alpha** sets how opaque the source is.
- **Overlay**, **Transpose** and **Flip** change the display only.
- The **Translation** (in voxels of the destination) and **Rotation** (in degrees) fields move
  the source by hand; their arrows step by 1 (Shift-click: 10, Cmd-click: 0.1).

When the destination loads, a message may say "This destination volume seems to be a canonical
base volume", and suggest **File > Set Base Coordinate Frame**. That is expected the first time a
volume with a coordinate frame (FreeSurfer's, dcm2niix's) is used as a subject's canonical volume,
and nothing needs doing. Set Base Coordinate Frame would store it permanently: it rewrites the
volume's header (its sform set equal to its qform) and writes a `.mat` file next to the volume, so
do it only if that folder is yours.

If the message says instead "(mrAlignGUI) No base coordinate frame (i.e. sform_code = 0) in the
volume header", the volume has no coordinate frame. Set Base Coordinate Frame is then required
before aligning (on a copy of the volume, if its folder is not yours). Until then, Save Alignment
refuses, because the alignment it would save would be wrong.

## Step 2: align the session anatomy to the volume

1. **Compute Alignment > Initialize Alignment from Header (qform)** starts from the scanner
   coordinates in the two headers. This assumes the head was in the same place in both sessions,
   so it is often off by a centimetre or more and several degrees. (With FreeSurfer's and
   dcm2niix's files the display may not change: mrAlign already started from the headers.)
2. **Compute Alignment > Compute Coarse Alignment** aligns the two images reduced to voxels of at
   least 3 mm. It is quick.
3. **Compute Alignment > Compute Alignment** then refines the result at full resolution. It takes
   longer, from seconds to a few minutes.

A progress bar shows each computation, and the display follows its iterations. **Compute
Alignment > Stop Computing** ends a computation early and asks "Do you want to keep the newly
computed xform ?". **Undo Last Alignment** goes back to the alignment before the last
computation.

Now check the result, slowly. Page through the slices in all three directions with Alpha around
the middle, and toggle Overlay on and off: the outline of the brain, the ventricles and the larger
sulci should coincide. **Check Alignment > Show Mosaic** shows a slice of the source, a
checkerboard mixing source and destination (edges should run on across the squares), and the
destination. **Check Alignment > Joint Histogram** shows how the two images' intensities relate:
the sharper it looks, the better the alignment.

If the result is visibly wrong, start closer and compute again:

- Bring the source roughly into place with the Translation and Rotation fields.
- Or draw a box around the brain in the source with **Compute Alignment > Set Crop Region**, so
  that the neck and the background do not pull the estimate.

## Step 3: save the alignment

**File > Save Alignment** writes the alignment into the session anatomy's header,
`Anatomy/anat_t1.nii`, and saves `Anatomy/anat_t1.mat` next to it. These are the copies in the
session folder; nothing else changes.

## Step 4: align the runs to the session anatomy

1. **File > Reload Source as Destination**: the session anatomy, now aligned, becomes the
   destination.
2. **File > Load Source (inplane)** and choose the file of MotionComp scan 1 that you noted, in
   `MotionComp/TSeries`. mrAlign asks "Choose which frame of 4D file. 0 for mean": keep 0, which
   uses the mean of all its frames, and click OK. The run appears far from the anatomy. That is
   expected: loading starts from the two sforms, and the anatomy's is now in the canonical volume's
   frame.
3. **Compute Alignment > Initialize Alignment from Header (qform)** puts the run in place. Don't
   skip this, or the export will write the wrong transform. The runs and the anatomy come from the
   same session, so their headers line them up, unless the head moved between the anatomy and the
   runs. Check as in step 2.

Any MotionComp run would do, since motion compensation resampled every run into the base scan's
position. If the head moved, refine the alignment. Open **Compute Alignment > Advanced Alignment
Menu**, tick **Reverse Contrast (T2\*)**, and click **Compute Fine Alignment** there. EPI images
are dark where T1 images are bright and the other way round (white matter, CSF); Reverse Contrast
lets the two be compared.

Don't use File > Save Alignment in this step. With a run as source, it would write into the run's
files: its `.mat` file holds the run's motion estimates, and mrPyTools refuses to replace it.
The export stores this alignment.

## Step 5: export the alignment to the session

The export changes the sform in the header of every run in the groups you choose (the session's
copies in `Raw/TSeries` and `MotionComp/TSeries`, not your originals), saves `mrSession.mat`, and
takes the base anatomies you choose out of the session's saved view (`mrLastView.mat`). Choose
**File > Export > Export to mrLoadRet-4.5** and answer its questions:

1. **"Save alignment to s012320261204?"**: Yes. (It asks this when mrAlign was started in the
   session folder; otherwise it asks you to choose the session's `mrSession.mat`.)
2. **"Choose groups to export alignment to"**: leave every group ticked and click OK. MotionComp
   is the group you will analyse. Raw's runs get the same alignment, which is only approximately
   right for them: they still contain the head motion between runs.
3. **"Choose bases to remove"** comes up only if you opened the session in mrLoadRet before. It
   lists the base anatomies of the saved view. Select them all (choose All when the list offers
   it, or click the first and Shift-click the last), then OK. Those in the session's own scanner
   coordinates, such as `anat_t1` from tutorial 1, still carry the old alignment; removing a
   canonical-volume base does no harm. Load them again later.

The terminal shows "Nifti hdr for scan 1 in Raw group has been modified" for every run, other
harmless messages, then a line saying that the alignment is saved in the session. Close mrAlign
with **File > Quit**.

The export wrote the same alignment, the one between the loaded run's voxels and the canonical
volume, into the header of every run in the groups you chose, and into `mrSession.mat`. That is
exact for MotionComp's runs, which all share the base scan's position. A Raw run acquired with a
different slice positioning (rare within a session) would get a wrong alignment.

## Step 6: open the session again and check

```sh
mrpytools gui ~/data/s012320261204
```

Load the canonical volume with **File > Base anatomy > Load** and choose
`~/data/freesurfer/s0123/surfRelax/s0123_mprage_pp.img`. From now on, the results of analyses of
the MotionComp group are drawn on it, and on the subject's surfaces and flat maps once they are
imported. The session anatomy, loaded again from `Anatomy/anat_t1.nii`, lines up with it too.

Two quick checks that the export worked:

- **Edit > Scan > Info** on a MotionComp scan shows its sformCode as 1, and its sform now differs
  from its qform.
- mrAlign shows the exported alignment when it is opened on the canonical volume and a MotionComp
  run, because it starts from the alignment stored in the headers. `--read-only` makes sure
  nothing is written:

```sh
mrpytools align --read-only ~/data/freesurfer/s0123/surfRelax/s0123_mprage_pp.img ~/data/s012320261204/Anatomy/anat_t1.nii
```

(That checks the session anatomy. For a run, give the path of a file in `MotionComp/TSeries`
instead of the anatomy, choosing 0 for its mean.)

> **If you know MATLAB mrTools:** these are MATLAB's steps, with the same window, menus,
> questions and files: Export to mrLoadRet-4.5 is `saveSform`, and it writes the same headers and
> `mrSession.mat`. mrTools' retinotopy tutorial loads a Raw run in step 4; here motion
> compensation came first, so a MotionComp run is the right source. Don't keep the session open in
> MATLAB's mrLoadRet meanwhile, since both programs write `mrSession.mat`. docs/differences.md,
> section "mrAlign", lists the differences. The ones you may notice:
>
> - Save Alignment and the export change only the sform of the headers they write, and if a write
>   fails half-way, everything written is put back.
> - Save Alignment refuses to replace a `.mat` file that is not a base file (a run's motion
>   estimates, for example).
> - Save Alignment refuses a destination without a coordinate frame (sform_code 0), whose
>   alignment would be wrong.
> - For a source whose voxels are not cubes (thick slices), Compute Alignment estimates its
>   rigid-body motion in millimetres. MATLAB's estimates it in voxels, which is not a rigid-body
>   motion for such voxels: for such an image the two programs compute different alignments,
>   MATLAB's up to a few millimetres from the rigid-body one. The terminal says when this
>   applies.

## Sessions without an anatomy

Some sessions, often at 7 tesla or with multiband sequences, have no anatomy of their own. Then
align the mean EPI image directly to the canonical volume:

1. Load the canonical volume as destination and the file of MotionComp scan 1 as source (mean, 0).
2. Initialize Alignment from Header gives only a rough start here (the two come from different
   sessions).
3. In **Compute Alignment > Advanced Alignment Menu**, tick **Reverse Contrast (T2\*)**, set a crop
   region around the brain, then click **Compute Coarse Alignment** and **Compute Fine Alignment**.
4. Check carefully. EPI distortions limit how well the whole brain can match, so judge the region
   you care about.
5. Export as in step 5, without Save Alignment (step 4 explains why).

## Other registration programs

mrAlign's own estimation is one of several ways to register two images. If ANTs, AFNI, FSL or
FreeSurfer is installed on your computer, the submenu **Compute Alignment > Compute Alignment
with** runs that program instead, on the two images you loaded. Everything around it stays the
same: where to start, how to check, Save Alignment and the export.

| Menu item | Program | Note |
|---|---|---|
| **ANTs** | `antsRegistration` | mutual information by default |
| **AFNI** | `3dAllineate`, or the script `align_epi_anat.py` | the script also removes the skull |
| **FSL FLIRT** | `flirt` | correlation ratio by default |
| **FreeSurfer bbregister (boundary-based)** | `bbregister` | aligns the source to the subject's white-matter surface, not to the volume's intensities |

Each item opens a dialog with the program's main options: rigid body or more degrees of freedom,
the cost function, how far the program may search, extra command-line options, and whether to keep
the program's files. The defaults follow the Advanced Alignment Menu: with **Reverse Contrast
(T2\*)** ticked, they are the choices for an EPI image against a T1 volume. So tick it there
before you open the AFNI or bbregister dialog for an EPI source, or choose the cost (AFNI) or the
contrast (bbregister) in the dialog: AFNI's `lpc+ZZ`, made for reversed contrast, fails on two
images of the same contrast. Click OK and the program runs:

- It **starts from the alignment mrAlign shows**, so get close first, as in step 2 (Initialize
  Alignment from Header, the Translation and Rotation fields, or a coarse alignment). With the
  default search setting the programs refine and do not look far.
- A progress bar shows the elapsed time. Its Cancel, or **Stop Computing**, ends the program and
  leaves the alignment as it was.
- When the program ends, the display shows the new alignment, and the terminal shows the exact
  command that ran and how far the alignment moved. **Undo Last Alignment** goes back.
- These programs do not use the crop region.

Check the result as in step 2. No program is right every time, and a wrong result looks as
confident as a right one. If a result is close but not quite right, run the program again: it
starts from the new alignment.

**bbregister** is made for the hard case of this tutorial: an EPI image aligned to the anatomy
(step 4, and "Sessions without an anatomy"). It needs the subject's FreeSurfer reconstruction (the
folder that holds `mri` and `surf`), and the destination must be the canonical volume made from
that reconstruction, as in "The canonical volume". The dialog asks for the subject's folder, and
fills it in when the canonical volume lies in its `surfRelax` folder. Start within a few
millimetres: bbregister searches only nearby.

If mrAlign says that a program was not found, tell it where the program is with an environment
variable, set before mrAlign starts: `MRPY_ANTS_BIN` or `MRPY_AFNI_BIN` (the folder that holds the
programs), `MRPY_FSLDIR` or `MRPY_FREESURFER_HOME` (FSL's or FreeSurfer's folder). The programs'
own variables (`ANTSPATH`, `FSLDIR`, `FREESURFER_HOME`) and the `PATH` work too.

In a script, `external.external_alignment(state, "flirt")` (also `"ants"`, `"afni"`,
`"bbregister"`; `from mrpytools.align import external`) takes the place of
`compute.compute_alignment`. A dictionary of the dialog's values is its third argument.

> **If you know MATLAB mrTools:** MATLAB's mrAlign has no such menu. It can only import a matrix
> that FLIRT computed (File > Import), which mrPyTools' mrAlign does too.

## The same from a script

The menu commands are functions too, which work on `state`, the mrAlign window's contents without
the window. A script does the same steps, but it cannot judge the alignment, so it comes in two
parts with a check in between. The first part aligns the session anatomy and saves the alignment
(steps 1-3):

```python
import os

from mrpytools.align import compute, fileops, manual
from mrpytools.align.state import new_state
from mrpytools.core.ui import configure_logging

configure_logging(log_file=None)        # print the messages in the terminal

home = os.path.expanduser("~/data/s012320261204")
volume = os.path.expanduser("~/data/freesurfer/s0123/surfRelax/s0123_mprage_pp.img")


def stop(key, text, choices, default):
    """mrAlign's questions mean trouble (an abnormal jump, too many iterations): stop the script
    there instead of answering, and do this alignment in the window."""
    raise SystemExit("mrAlign asks: " + text)


state = new_state()
fileops.load_vol(state, volume)                                         # Load Destination
fileops.load_inplane(state, os.path.join(home, "Anatomy", "anat_t1.nii"))     # Load Source
manual.initialize_from_qform(state)
compute.compute_alignment(state, "coarse", ask=stop)
compute.compute_alignment(state, "fine", ask=stop)
fileops.save_align(state)
```

Now check the saved alignment, as in step 6:

```sh
mrpytools align --read-only ~/data/freesurfer/s0123/surfRelax/s0123_mprage_pp.img ~/data/s012320261204/Anatomy/anat_t1.nii
```

If it is good, the second part aligns the runs and exports (steps 4-5):

```python
import os

from mrpytools.align import fileops, manual, session_export
from mrpytools.align.state import new_state
from mrpytools.core.mlr import close_session, open_session
from mrpytools.core.ui import configure_logging
from mrpytools.core.view import new_view, view_get

configure_logging(log_file=None)

home = os.path.expanduser("~/data/s012320261204")

# MotionComp scan 1's file, and the session's groups
open_session(home)
v = new_view()
epi = view_get(v, "tseriesPath", 1, view_get(v, "groupNum", "MotionComp"))
groups = list(view_get(v, "groupNames"))
close_session()

state = new_state()
fileops.load_vol(state, os.path.join(home, "Anatomy", "anat_t1.nii"))   # the aligned anatomy
fileops.load_inplane(state, epi)          # a 4-D file: its mean, as 0 in the frame dialog
manual.initialize_from_qform(state)

# every group; the saved view's base anatomies, if any, taken out
last_view = os.path.join(home, "mrLastView.mat")
n = len(session_export.last_view_base_names(last_view)) if os.path.isfile(last_view) else 0
session_export.export_mrloadret4(state, session_dir=home, groups=groups,
                                 remove_bases=list(range(1, n + 1)))
```

Loading the aligned anatomy as destination in the second part is what Reload Source as
Destination does in the window.

## If something goes wrong

**The alignment ends visibly wrong.** Undo Last Alignment, bring the source closer by hand, set a
crop region around the brain, make sure Reverse Contrast is off for two T1 images, and compute
coarse, then fine, again.

**"Continue Iterating?"** with "The estimated displacement seems abnormally large": the estimate
jumped. Answer No, then start closer, or untick Robust Alignment in the Advanced Alignment Menu
(Ignore Zero Voxels, the message's other advice, is already on).

**"Maximum number of iterations … reached"**: Yes iterates further; check the result either way.

**Save Alignment refuses**: either the destination has no coordinate frame (step 1 explains), or
the source is a run (step 4 explains).

**The mean EPI image does not line up after Initialize Alignment from Header**: the head moved
between the anatomy and the runs. Refine with Reverse Contrast (end of step 4).

**mrLoadRet still shows the old alignment**: a window had the session open during the export.
Close it and open the session again.

**A base anatomy is offset after the export**: it was loaded before the alignment, or a window
open during the export saved it back. Remove it (**View > Remove Base Anatomy**) and load it again.

**A group was left out of the export, or the alignment changed**: export again from mrAlign; it
writes the groups you tick and leaves the others as they are.

## What's next

The session is aligned and motion-corrected. [Tutorial 4](04_event_related.md) concatenates the
runs of an event-related experiment and estimates the response to each of its conditions, shown
on the canonical volume.
