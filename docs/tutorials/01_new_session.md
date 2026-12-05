# Tutorial 1: Start a session from your NIfTI files

You have just come back from the scanner with your data converted to NIfTI files: one file per
functional run, perhaps an anatomy, perhaps the stimulus files your experiment program wrote. This
tutorial turns them into an mrTools *session*: a folder that mrPyTools (and MATLAB mrTools) can
open, analyse and display. It takes about ten minutes.

You will:

1. lay out the session folder and copy your files into it,
2. run `mrpytools init`, which asks about the session and its scans and writes `mrSession.mat`
   and `Readme.txt`,
3. check what it wrote, and
4. open the session in the mrLoadRet window and look at an anatomy.

At the end, you'll see how to do the same thing from a Python script, and what to do when
something goes wrong.

The examples use made-up names: the converted files are in `~/scans/s0123_nifti`, and the new
session will be `~/data/s012320261204` (subject s0123, scanned on 4 December 2026). Use your own
names. Any folder name works, but leave out spaces and dots: some mrTools functions misread a dot
anywhere in a path as the start of a file extension.

> **If you know MATLAB mrTools:** this is `mrInit`. Instead of `cd`-ing into the session folder
> and typing `mrInit` at the MATLAB prompt, you type `mrpytools init <session>` in a terminal.
> You get the same two dialogs, and the same `mrSession.mat` and `Readme.txt` are written. The
> session opens in MATLAB's mrLoadRet afterwards too.

## What a session folder looks like

```text
s012320261204/                 the session folder
├── Raw/
│   └── TSeries/               the functional runs, one NIfTI file per run
│       ├── run01.nii
│       ├── run02.nii
│       ├── run03.nii
│       └── run04.nii
├── Anatomy/                   anatomy images (optional), e.g. anat_t1.nii
└── Etc/                       anything else (optional), e.g. mgl stimfiles 261204_stim01.mat
```

After step 2 the folder also holds `mrSession.mat`, which describes the session and its scans, and
`Readme.txt`, a plain-text summary of the same. Each run in `Raw/TSeries` becomes one *scan* of
the session's first *group*, called Raw. Later steps (motion compensation, averaging, analyses) add
more groups and folders next to Raw.

mrPyTools picks up the run files according to a few rules:

- **Only functional runs, one file per run.** Each file holds a whole run as a 4-D image (x, y,
  slice, time). Every 3-D or 4-D image in `Raw/TSeries` becomes a scan, so keep everything else
  out of it: anatomies, localizers, field maps, and the single-band reference images (SBRef) that
  multiband sequences write next to each run. A 3-D image would become a "scan" with one frame.
- **Uncompressed.** Use `.nii` files (or `.hdr`/`.img` pairs). mrTools cannot read the time
  series of compressed `.nii.gz` files, so decompress them first (below). Anatomies may stay
  compressed for viewing, but decompress the one acquired in this session if you will align the
  session to the subject's anatomy ([tutorial 3](03_alignment.md) writes into its header).
- **No dots in the names**, apart from the extension's. A file called `bold_2.5mm.nii` is ignored,
  with a warning that proposes a new name (`bold_2_5mm.nii`).
- **The scans are numbered in the order of the file names**, sorted as text. A run numbered 11
  sorts before a run numbered 5, so give the files names that sort in the order you want, such as
  `run01.nii` … `run12.nii`.
- **The frame period (TR) is read from each file's header**, so check it after step 2. Files
  converted with dcm2niix usually carry the right value.

## Step 1: lay out the session folder

If your data are still DICOM files, convert them with [dcm2niix](https://github.com/rordenlab/dcm2niix)
(on a Mac it can be installed with Homebrew, `brew install dcm2niix`). Convert into a new folder.
The option `-z n` writes uncompressed files and `-f %p_%s` names each file by its protocol name
and series number:

```sh
mkdir ~/scans/s0123_nifti
dcm2niix -z n -f %p_%s -o ~/scans/s0123_nifti ~/scans/s0123_dicom
```

Say that gave four functional runs (series 5, 7, 9 and 11) and a T1 anatomy (series 3):

```text
ep2d_bold_5.nii   ep2d_bold_7.nii   ep2d_bold_9.nii   ep2d_bold_11.nii   t1_mprage_3.nii
```

dcm2niix also writes a `.json` file next to each image. mrPyTools does not need them, but they help
you tell the runs apart: they hold each series' description and its RepetitionTime (the TR). Note
that sorted as text, `ep2d_bold_11.nii` comes before `ep2d_bold_5.nii`, so we rename the runs while
copying them.

If you have no `~/data` folder yet, make it first:

```sh
mkdir ~/data
```

Then make the session folder and its subfolders, one at a time:

```sh
mkdir ~/data/s012320261204
mkdir ~/data/s012320261204/Raw
mkdir ~/data/s012320261204/Raw/TSeries
mkdir ~/data/s012320261204/Anatomy
mkdir ~/data/s012320261204/Etc
```

If the first `mkdir` says the folder exists, stop and choose another session name. The copies below
never overwrite anything, but they would add files to that folder. Now copy (don't move) each run
into `Raw/TSeries` under its new name, and the anatomy into `Anatomy`:

```sh
cp -n ~/scans/s0123_nifti/ep2d_bold_5.nii ~/data/s012320261204/Raw/TSeries/run01.nii
cp -n ~/scans/s0123_nifti/ep2d_bold_7.nii ~/data/s012320261204/Raw/TSeries/run02.nii
cp -n ~/scans/s0123_nifti/ep2d_bold_9.nii ~/data/s012320261204/Raw/TSeries/run03.nii
cp -n ~/scans/s0123_nifti/ep2d_bold_11.nii ~/data/s012320261204/Raw/TSeries/run04.nii
cp -n ~/scans/s0123_nifti/t1_mprage_3.nii ~/data/s012320261204/Anatomy/anat_t1.nii
```

You can also copy in the Finder, but hold down the **Option** key while you drag. A plain drag to a
folder on the same disk *moves* the file instead of copying it. Rename the copies afterwards.

**Compressed files.** If your files end in `.nii.gz`, copy them the same way, keeping the
`.nii.gz` ending:

```sh
cp -n ~/scans/s0123_nifti/ep2d_bold_5.nii.gz ~/data/s012320261204/Raw/TSeries/run01.nii.gz
```

Then decompress the copies. `gunzip` replaces each `.nii.gz` in the session folder with its
`.nii`, and your originals stay untouched:

```sh
gunzip ~/data/s012320261204/Raw/TSeries/run01.nii.gz
```

(one command per file; `gunzip ~/data/s012320261204/Raw/TSeries/*.nii.gz` does them all at once).

**Stimulus files.** If your experiment ran with [mgl](https://github.com/justingardner/mgl), copy
its stimfiles into `Etc`, keeping their names (they look like `yymmdd_stimNN.mat`):

```sh
cp -n ~/stimfiles/261204_stim01.mat ~/data/s012320261204/Etc/261204_stim01.mat
```

mrPyTools then offers to link one stimfile to each scan (step 2). Analyses that need stimulus
timing (event-related analyses, the GLM, pRF) read it from the linked stimfile. Stimulus files from
other programs can be put in `Etc` and linked to scans later (**Edit > Scan > Link Stimfile**).

## Step 2: run `mrpytools init`

With the mrPyTools environment active (see the [tutorials' README](README.md)), type:

```sh
mrpytools init ~/data/s012320261204
```

It first checks the folder. If `Raw/TSeries` is missing, or holds no file it can use, or holds
compressed files, it says what is wrong and what it expects, and stops without creating anything.
Otherwise two dialogs follow, one after the other. Hover over any field for its help text.

### The session dialog: "Initialize session for mrTools"

| field | what to enter |
|---|---|
| description | a few words to remind you what the session was, e.g. `Retinotopy` |
| subject | the subject's ID. Use a code, never a name |
| operator | who ran the scanner |
| magnet | the scanner you used, from a list |
| coil | the head coil, from a list |
| pulseSequence | the pulse sequence, from a list |
| pulseSequenceText | optional text added to the pulse sequence's name, e.g. `2 mm, TR 1.5 s` |

These fields are for your records only: no analysis uses them, and you can change them later in
the mrLoadRet window (**Edit > Edit mrSession**). The magnet, coil and pulseSequence lists come
from your preferences, which mrPyTools shares with MATLAB mrTools (the file `~/.mrDefaults.mat`).
If your scanner is missing, Cancel, set the list once, and run `mrpytools init` again. To set it,
type `python` in the terminal (with the mrPyTools environment active), paste these two lines, and
leave Python with `quit()`. The new list replaces the old one, and its first entry is the one
preselected:

```python
from mrpytools.core.prefs import set_pref

set_pref("magnet", ["Siemens Prisma 3T", "other"], save=True)
```

`coil` and `pulseSequence` work the same way. Do this while MATLAB is not running: a running MATLAB
writes its own preferences back to that file and would undo the change. In MATLAB itself the same
is `mrSetPref('magnet', {'Siemens Prisma 3T', 'other'})`.

### The scan dialog: "Choose group parameters"

This dialog shows **one scan at a time**. The arrows of **scanNum** step through the scans, and
the fields below it show that scan:

| field | meaning |
|---|---|
| scanNum | which scan is shown (use the arrows) |
| name | its file name (read-only) |
| totalFrames | how many frames (volumes) the file holds (read-only) |
| description | a few words about the run, e.g. `wedges CW`. Shown in every list of scans later, so worth filling in |
| nFrames | how many frames the analyses use, after the junk frames |
| junkFrames | how many frames at the start of the run the analyses leave out |
| stimFile | the stimfile linked to this scan (only when `Etc` holds mgl stimfiles) |

**Junk frames** are volumes at the start of a run that you don't want analysed, typically those
acquired before the signal reached a steady state, or before your stimulus started. They stay in
the file; the analyses just skip them. When you change junkFrames, nFrames is set to totalFrames −
junkFrames for you, so set junkFrames first. Change nFrames yourself only if you also want to leave
out frames at the end.

**The stimFile list** pairs the stimfiles with the scans in order, skipping stimfiles with very few
volumes (e.g. from a test run that was stopped). Each entry shows the file name, the number of
volumes the stimulus program counted, and its start and end times, which helps you check the
pairing. Choose **None** for a scan without a stimfile. Only the file name is saved.

**Copy parameters** saves typing. Fill in the description and junkFrames of the scan shown and
click the button. A list of the scans opens: select those that should get the same values (click
one, Shift-click another for a range, Cmd-click to add single scans), then click OK. Each selected
scan gets that description and junkFrames, and its nFrames becomes its own totalFrames −
junkFrames. Stimfiles are not copied.

Click **OK** when every scan has a description and the right junk frames.

### After OK

mrPyTools writes `mrSession.mat` and `Readme.txt` into the session folder and asks **"Do you want
to append any notes?"**. Answer No, or Yes to choose a text file whose contents are added to the
end of `Readme.txt`. The terminal shows what happened. Its last line is either

```text
(mrInit) Saved /Users/you/data/s012320261204/mrSession.mat with 4 scan(s) in group Raw. Open the session with: mrpytools gui /Users/you/data/s012320261204
```

or a line saying that nothing was saved, and why (for example Cancel in a dialog).

Three more questions come up only in special cases:

- **"Abnormal frame periods have been detected"** appears when a file's header gives a frame
  period below 0.01 s or above 100 s, which usually means milliseconds stored as seconds (1500
  instead of 1.5). Answering Yes changes the value by a factor of 1000 and rewrites the header of
  that file in `Raw/TSeries` (your original stays as it was).
- **"mrSession.mat already exists. Overwrite?"** appears if you run `mrpytools init` again on a
  session that has one (see "Making the session again" below).
- **"Readme.txt already exists. Do you want to create a new file called Readme.txt?"** appears
  when the folder has a `Readme.txt` already. Yes replaces it; No keeps it and adds a note that it
  may be out of date.

> **If you know MATLAB mrTools:** the dialogs are MATLAB's: the same fields, the scanNum stepper,
> the junkFrames callback (mrInitJunkFrames) and Copy parameters (mrInitCopyParameters). Copy
> parameters shows a list to select from where MATLAB shows tick boxes. Unlike MATLAB,
> `mrpytools init` checks the folder before the first dialog and refuses compressed files, which
> MATLAB's mrInit accepts but can never read. It also warns about junkFrames and nFrames values
> that do not fit a scan, and about abnormal frame periods kept as they were. The warning about a
> dot in a file name proposes a name with the file's own extension (MATLAB's proposes `.hdr`).
> Its last line says whether anything was saved. docs/differences.md, "mrInit's dialogs and
> `mrpytools init`", lists every difference.

## Step 3: check what was made

Open `Readme.txt` in any text editor. For the example session, made with the script at the end of
this tutorial, it reads as below. If you used the dialogs, Magnet, Coil and Protocol name show
your choices.

```text
Description: Retinotopy
Subject: s0123
Operator: EM
Magnet: Siemens Prisma 3T
Coil: Siemens 64-channel
Protocol name: ep2d_bold: 2 mm, TR 1.5 s

Raw

scan	description	fileName	voxelSize	dataSize	totalFrames	junkFrames	nFrames	framePeriod
1	wedges CW	run01.nii	[2 2 2]	[104 104 72]	168	8	160	1.5
2	wedges CCW	run02.nii	[2 2 2]	[104 104 72]	168	8	160	1.5
3	rings expanding	run03.nii	[2 2 2]	[104 104 72]	168	8	160	1.5
4	rings contracting	run04.nii	[2 2 2]	[104 104 72]	168	8	160	1.5

** Readme created: 04-Dec-2026 15:32:10 **
```

Check the numbers against what you acquired: voxel size in mm, matrix size, frames, junk frames,
and above all **framePeriod**, the TR in seconds, which every analysis uses. A wrong frame period
means a wrong header; see "If something goes wrong".

A shorter summary is printed by:

```sh
mrpytools info ~/data/s012320261204
```

```text
Session: Retinotopy  subject=s0123  mrLoadRetVersion=4.7
  group 'Raw': 4 scan(s)
    1: 'wedges CW' 104x104x72, 160 frames
    2: 'wedges CCW' 104x104x72, 160 frames
    3: 'rings expanding' 104x104x72, 160 frames
    4: 'rings contracting' 104x104x72, 160 frames
```

(the frames shown are nFrames, the frames the analyses use).

## Step 4: open the session

```sh
mrpytools gui ~/data/s012320261204
```

The mrLoadRet window opens on group Raw, scan 1. The scans and the results are drawn on a *base
anatomy*, and a new session has none yet, so the image area starts empty. Load one with
**File > Base anatomy > Load** and choose `Anatomy/anat_t1.nii`. (When a session opens without a
saved view, the window loads the first `.img` anatomy in `Anatomy` by itself, as MATLAB's
mrLoadRet does. It never does this for `.nii` files.) An anatomy acquired in the same scan session
as the runs (with the subject's head still in place) lines up with them automatically: both files'
headers say where each voxel was in the scanner. An anatomy from another day, such as the
subject's FreeSurfer volume, has to be aligned to the runs first with mrAlign (`mrpytools align`),
as [tutorial 3](03_alignment.md) shows.

For a first look without an anatomy, **File > Base anatomy > Use current scan** shows a scan's
own images as the base. It asks for a frame; 0 gives the mean of all frames.

When you close the window, mrPyTools saves what you were looking at (`mrLastView.mat`), so the
session opens the same way next time. You can open the session in MATLAB as well:
`cd ~/data/s012320261204` and `mrLoadRet` at the MATLAB prompt.

## The same from a script

When you have many sessions to set up, a script is quicker than the dialogs. It makes the same
files. First get the parameters with their default values, without any dialog; then change what
you want; then make the session. Save the lines below in a file, say `make_session.py`, and run
`python make_session.py` with the mrPyTools environment active (or paste them into `python`):

```python
import numpy as np

from mrpytools.core.mrinit import mr_init
from mrpytools.core.ui import configure_logging

configure_logging(log_file=None)        # print mrInit's messages in the terminal

home = "~/data/s012320261204"
sp, gp = mr_init(home_dir=home, just_get_params=True, default_params=True)
print(gp["name"])                       # the scans, in the order of their file names
print(gp["totalFrames"])                # the frames in each file, as a 1 x 4 array

sp["description"] = "Retinotopy"
sp["subject"] = "s0123"
sp["operator"] = "EM"
sp["coil"] = "Siemens 64-channel"
sp["pulseSequence"] = "ep2d_bold"
sp["pulseSequenceText"] = "2 mm, TR 1.5 s"

gp["description"] = ["wedges CW", "wedges CCW", "rings expanding", "rings contracting"]
gp["junkFrames"] = [8, 8, 8, 8]
gp["nFrames"] = np.ravel(gp["totalFrames"]) - 8     # no dialog sets nFrames for you here

mr_init(sp, gp, home_dir=home)
```

`sp` holds the session dialog's fields and `gp` the scan dialog's, one entry per scan in each
list. The magnet, coil and pulseSequence start as the first entries of your preference lists. In
a script they can be any text: here the coil and pulse sequence are typed in, and the magnet is
the first entry of the list set above, the Siemens Prisma 3T. Set **nFrames** whenever you
change junkFrames: no dialog does it for you in a script. With mgl stimfiles in `Etc`, `gp` also
holds `stimFile`, the stimfile of each scan as the scan dialog would pair them; change its entries
to pair them differently (each entry is a stimfile's name, anything after a colon is ignored, or
`"None"`).

A script shows none of the dialogs' questions: each is answered as if you had clicked No.
Abnormal frame periods are kept as they are, with a warning, so check framePeriod in
`Readme.txt`. If the session already has an `mrSession.mat`, nothing is saved and a message says
so. Passing `overwrite=True` to the last call replaces it, but use that only on a session you have
just made. Like MATLAB's `mrInit(sp, gp)`, the new `mrSession.mat` holds only the Raw group, so any
group added since (motion compensation, averages, concatenations) is dropped from it. The old file
is kept as `mrSession.old.mat` until the next overwrite. `Readme.txt` is not replaced; rename it
first if you want a new one.

> **If you know MATLAB mrTools:** the MATLAB version of this script is
>
> ```matlab
> cd ~/data/s012320261204
> [sp, gp] = mrInit([], [], 'justGetParams=1', 'defaultParams=1');
> sp.description = 'Retinotopy';
> sp.subject = 's0123';
> sp.operator = 'EM';
> sp.coil = 'Siemens 64-channel';
> sp.pulseSequence = 'ep2d_bold';
> sp.pulseSequenceText = '2 mm, TR 1.5 s';
> gp.description = {'wedges CW', 'wedges CCW', 'rings expanding', 'rings contracting'};
> gp.junkFrames(:) = 8;
> gp.nFrames = gp.totalFrames - 8;
> mrInit(sp, gp);
> ```
>
> In Python the session folder is the argument `home_dir` instead of the current folder, and the
> parameter structs are dictionaries with MATLAB's field names. `overwrite=` has no MATLAB
> equivalent: MATLAB asks at the prompt.

## If something goes wrong

**"Could not find any valid scans in Raw/TSeries"**, or `mrpytools init` says there is no NIfTI
image it can use. Check that the runs are in `<session>/Raw/TSeries` itself (not a subfolder),
end in `.nii` or `.hdr`/`.img`, and have no dots in their names apart from the extension's.

**"Ignoring file … because it has a . in the filename"**. Rename the file as the warning proposes,
keeping its extension.

**`mrpytools init` refuses compressed files.** Decompress them in `Raw/TSeries` with `gunzip` (step 1).

**A file you did not expect appears as a scan**, often an anatomy or an SBRef image with
totalFrames 1. Cancel, move that file out of `Raw/TSeries` (into `Anatomy`, or back to your scans
folder), and run `mrpytools init` again.

**The frame period is wrong.** If you answered No to "Abnormal frame periods have been detected",
make the session again (below) and answer Yes this time. If the value is plausible but wrong (2 s
instead of 1.5 s), the file's header is wrong and converting it again the same way will not help.
Move the wrong copy out of the session, e.g.
`mv -n ~/data/s012320261204/Raw/TSeries/run01.nii ~/scans/s0123_nifti/run01_wrongTR.nii`, copy a
corrected file in under the same name with `cp -n`, and make the session again.

**Making the session again.** Running `mrpytools init` on a folder that already has an
`mrSession.mat` does not look at `Raw/TSeries` again: like MATLAB's mrInit, it offers the scans
listed in the existing `mrSession.mat`, with their descriptions and junk frames, and keeps the
session's other groups. When it saves, it reads each file's header again, so this is the way to
pick up corrected headers. In the session dialog, choose the pulse sequence from the list again
and retype pulseSequenceText: the dialog starts from the old protocol name, and keeping it would
add the text a second time. Answer Yes to "mrSession.mat already exists. Overwrite?": the old file
is kept as `mrSession.old.mat`, replacing an older one of that name. Then answer the Readme
question; Yes replaces `Readme.txt`, so if you wrote notes in it, copy it first, e.g.
`cp -n ~/data/s012320261204/Readme.txt ~/data/s012320261204/Readme_before.txt`.

If you added, removed or renamed files in `Raw/TSeries`, start afresh instead. Rename the old
`mrSession.mat` first, for example to `mrSession_before.mat` (in the Finder, or with
`mv -n ~/data/s012320261204/mrSession.mat ~/data/s012320261204/mrSession_before.mat`), and, if you
had opened the session before, `mrLastView.mat` too (it describes the old scans). Then run
`mrpytools init` again. The old files stay in the folder until you delete them yourself.

**A dialog was cancelled by mistake.** Nothing was saved; run `mrpytools init` again. Note that
pressing Esc while you type in a field cancels the whole dialog.

**Changing descriptions, junk frames or stimfiles later.** You don't need to make the session
again. In the mrLoadRet window, **Edit > Group > Edit Group** changes the scans' descriptions,
junk frames and nFrames, **Edit > Scan > Link Stimfile** links a stimfile in `Etc` to the current
scan, and **Edit > Edit mrSession** changes the session's description, subject and so on.
`Readme.txt` does not follow these changes: **File > Write Readme.txt** writes it again.

**Messages in the terminal.** `mrpytools init` and `mrpytools gui` also write everything they
report, with full error details, to a log file (`~/Library/Logs/mrpytools/mrpytools.log` on a
Mac). Include it when you ask for help.

## What's next

The session is ready for the usual first steps: motion compensation (**Analysis > Motion
Compensation**, [tutorial 2](02_motion_compensation.md)), aligning the runs to the subject's
anatomy (`mrpytools align`, [tutorial 3](03_alignment.md)), and averaging or concatenating runs
before an analysis, which later tutorials will cover.
