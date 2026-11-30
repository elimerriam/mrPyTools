"""The physiology rows of Edit > Scan > Edit Stimfile (plot/editstimfile.py): editStimfile.m's car
file part -- editStimfileLoadFiles reading a RIKEN .car file with its fid directory's procpar
and peak files (io/varian.py), editStimfileUpdateDisp drawing rows 3 to 7: the trigger channel
with every tenth pulse numbered, the acquisition pulses with the volume each starts (from the
procpar: steady-state scans counted negative, reference scans 0), the two button channels,
respiration and the cardiac channel.

The car file's time base is set so that the trigger channel's first pulse is at 0, as the
stimfile's first acquisition pulse is (editStimfile.m's usage note). MATLAB errors for a car file
it cannot use -- one it cannot open, a version-1 file (it has no channels), fewer than 14
channels, a trigger channel without a pulse --: here such a file turns the physiology rows off
(after a message), as MATLAB does for a car file that is missing.
"""

from __future__ import annotations

import datetime as _dt
import os

import numpy as np

from .. import mlab
from ..core.mlr import mlr
from ..core.mlrutil import datestr_now, get_last_dir, setext, stripext
from ..io.matfile import MatStruct
from .figure import BLACK, RED, Panel, Text, Trace

__all__ = ["load_car", "car_panels", "TRIG_CHANNEL", "BUTTON1_CHANNEL", "BUTTON2_CHANNEL",
           "CHANNEL_SAMPLE_PERIOD", "ACQ_SAMPLE_PERIOD"]

#: editStimfileLoadFiles: 'set what channels are what'.
TRIG_CHANNEL, BUTTON1_CHANNEL, BUTTON2_CHANNEL = 14, 4, 5
#: The channels' and the acquisition bits' sample periods (s).
CHANNEL_SAMPLE_PERIOD, ACQ_SAMPLE_PERIOD = 0.01, 0.001


def _off(editor, msg):
    """No physiology rows (MATLAB: gEditStimfile.carFilename = [] for a missing file)."""
    mlr.disp(msg)
    editor.car_filenames = None


def load_car(editor, i):
    """editStimfileLoadFiles' car part for stimfile ``i`` of ``editor``: the car file read, its
    trigger pulses and time base, the acquisition pulses, the procpar's volume names, the peak
    files' heart and respiration rates, and the rows' titles."""
    filename = setext(editor.car_filenames[i], "car")
    if not os.path.isfile(filename):
        _off(editor, "(editStimfile) Could not find carfile: %s" % filename)
        return
    from ..io.varian import readbit, readcar, readprocpar
    car = readcar(filename)
    if car is None or car.get("channels") is None:
        _off(editor, "(editStimfile) Could not read the channels of carfile %s (a version-1 or "
                     "damaged file)" % filename)
        return
    channels = np.asarray(car.channels, dtype=float)
    if channels.shape[0] < max(TRIG_CHANNEL, BUTTON1_CHANNEL, BUTTON2_CHANNEL):
        _off(editor, "(editStimfile) Carfile %s has %i channels: the trigger is channel %i"
             % (filename, channels.shape[0], TRIG_CHANNEL))
        return
    car.trigChannel = float(TRIG_CHANNEL)
    car.button1Channel = float(BUTTON1_CHANNEL)
    car.button2Channel = float(BUTTON2_CHANNEL)
    from .editstimfile import get_edges
    trig = channels[TRIG_CHANNEL - 1]
    lo, hi = float(np.min(trig)), float(np.max(trig))
    triggers = get_edges(trig, lo + (hi - lo) / 2)
    tt = np.setdiff1d(np.concatenate([triggers.rising.ravel(), triggers.falling.ravel()]), [1])
    if tt.size == 0:
        _off(editor, "(editStimfile) No trigger pulse in channel %i of carfile %s"
             % (TRIG_CHANNEL, filename))
        return
    first_trigger = float(np.min(tt))
    p = CHANNEL_SAMPLE_PERIOD
    time = mlab.mcolon(0.0, p, p * (channels.shape[1] - 1)).ravel()
    time = time - first_trigger * p + p
    car.time = time.reshape(1, -1)
    car.triggerTimes = time[tt.astype(int) - 1].reshape(1, -1)
    acq = np.ravel(np.asarray(car.acq, dtype=float))
    a = ACQ_SAMPLE_PERIOD
    acq_time = mlab.mcolon(0.0, a, a * (acq.size - 1)).ravel() - first_trigger * p
    car.acqTime = acq_time.reshape(1, -1)
    acq_triggers = get_edges(acq, 0.5)
    car.acqTriggers = acq_time[acq_triggers.rising.ravel().astype(int) - 1].reshape(1, -1)
    extra = editor.extra[i]
    extra["minTime"] = min(extra["minTime"], float(np.min(time)))
    extra["maxTime"] = max(extra["maxTime"], float(np.max(time)))
    procpar = readprocpar(stripext(os.path.dirname(filename)))
    car.procpar = procpar
    car.acqTriggerType = None
    car.acqTriggersPerVol = None
    car.acqVols = float("nan")
    names = []
    if procpar is not None and all(k in procpar for k in ("pss", "ss", "image", "numshots")):
        ss = int(_num(procpar.ss))
        image = np.ravel(np.asarray(procpar.image, dtype=float))
        types = np.concatenate([-np.ones(ss), image])
        car.acqTriggerType = types.reshape(1, -1)
        per_vol = _num(procpar.numshots) * np.size(procpar.pss)
        car.acqTriggersPerVol = per_vol
        car.acqVols = car.acqTriggers.size / per_vol
        first_image = int(np.flatnonzero(types > 0)[0]) + 1 if np.any(types > 0) else None
        for k, typ in enumerate(types, 1):
            if typ == -1:
                names.append(mlab.sprintf_i(k - ss - 1))
            elif typ == 0:
                names.append("0")
            else:
                names.append(mlab.sprintf_i(k - first_image + 1))
    car.acqTriggerName = names
    car.bit = MatStruct(acq=None, cardio=None, respir=None, heartrate=float("nan"),
                        respirrate=float("nan"))
    bit = readbit(os.path.dirname(filename), 0)
    if bit is not None:
        end = extra["scanEndTime"]
        cardio = bit.get("cardio")
        has_cardio = cardio is not None and np.size(cardio) > 0
        with np.errstate(divide="ignore", invalid="ignore"):
            bit.heartrate = float(60 * np.sum(cardio) / end) if has_cardio else float("nan")
            # (MATLAB tests bit.cardio again before the respiration rate)
            respir = bit.get("respir")
            bit.respirrate = float(60 * np.sum(respir if respir is not None else []) / end) \
                if has_cardio else float("nan")
        car.bit = bit
    mtime = _dt.datetime.fromtimestamp(os.path.getmtime(filename))
    editor.car_trig_dispstr.append("%s nAcq: %i (End: %s) channel: %i" % (
        get_last_dir(car.filename), triggers.rising.size + triggers.falling.size,
        datestr_now(mtime), TRIG_CHANNEL))
    if car.acqTriggerType is None:
        editor.car_acq_dispstr.append("Acq (%i)" % int(acq_triggers.n))
    else:
        image = np.ravel(np.asarray(procpar.image, dtype=float))
        editor.car_acq_dispstr.append(
            "Acq (%i, nVols=%0.1f + ss=%i + nRef=%i, nSlices=%i, nShots=%i)" % (
                int(acq_triggers.n), car.acqVols - _num(procpar.ss) - np.sum(image == 0),
                int(_num(procpar.ss)), int(np.sum(image == 0)), np.size(procpar.pss),
                int(_num(procpar.numshots))))
    editor.car_cardio_dispstr.append("Cardio (heart rate: %s beats/min)"
                                     % _f(car.bit.heartrate, 1))
    rr = car.bit.respirrate
    with np.errstate(divide="ignore", invalid="ignore"):
        per_breath = 60 / rr if rr != 0 else float("inf")
    editor.car_respir_dispstr.append(
        "Respir (respiration rate: %s breaths/min, %s sec/breath)" % (_f(rr, 1),
                                                                       _f(per_breath, 2)))
    editor.car.append(car)
    editor.car_short.append(get_last_dir(editor.car_filenames[i]))


def _num(x) -> float:
    a = np.ravel(np.asarray(x, dtype=float))
    return float(a[0]) if a.size else float("nan")


def _f(x, digits) -> str:
    """MATLAB's sprintf('%0.<digits>f', x): NaN and Inf as MATLAB writes them."""
    x = float(x)
    if np.isnan(x):
        return "NaN"
    if np.isinf(x):
        return "Inf" if x > 0 else "-Inf"
    return "%0.*f" % (digits, x)


def _auto(y, max_intervals=None):
    """MATLAB's automatic y limits of a car row (aLim = axis(a) after plotting), in the
    seven-row figure (editstimfile.AUTO_INTERVALS)."""
    from .editstimfile import AUTO_INTERVALS, auto_limits
    if max_intervals is None:
        max_intervals = AUTO_INTERVALS[7]
    y = np.ravel(np.asarray(y, dtype=float))
    y = y[np.isfinite(y)]
    return auto_limits(float(np.min(y)), float(np.max(y)), max_intervals) if y.size else (0, 1)


def car_panels(editor, xlim) -> list:
    """editStimfileUpdateDisp's rows 3-7 for the shown stimfile's car file."""
    i = editor.index
    car = editor.car[i]
    t = np.ravel(car.time)
    channels = np.asarray(car.channels, dtype=float)
    trig = channels[TRIG_CHANNEL - 1]
    max_trig = float(np.max(trig))
    tt = np.ravel(car.triggerTimes)
    n = tt.size
    vols = sorted(set([1] + list(range(10, n + 1, 10)) + [n]))
    texts = [Text(float(tt[k - 1]), max_trig, mlab.sprintf_i(k), BLACK, halign="center",
                  valign="bottom") for k in vols if 1 <= k <= n]
    ylim = (0.0, max_trig * 2) if max_trig > 0 else _auto(trig)
    # plot(a,car.time,trigChannel) without a colour: the axes' first colour (mlab.COLOR_ORDER)
    p3 = Panel(2, 0, title=editor.car_trig_dispstr[i], ylabel="ADC",
               traces=[Trace(t, trig, "line", mlab.series_color(1))], texts=texts, xlim=xlim,
               ylim=ylim, tag="carTrigger")
    acq_texts = []
    types = None if car.acqTriggerType is None else np.ravel(car.acqTriggerType)
    if types is not None and types.size:
        acq_vols = float(car.acqVols)
        per_vol = float(car.acqTriggersPerVol)
        triggers = np.ravel(car.acqTriggers)
        names = list(car.acqTriggerName)
        cand = list(np.flatnonzero(types <= 0) + 1)
        if np.any(types > 0):
            cand += list(np.ravel(mlab.mcolon(float(np.flatnonzero(types > 0)[0] + 1), 10.0,
                                              acq_vols)))
        cand.append(acq_vols)
        for v in sorted(set(float(c) for c in cand)):
            if v != np.round(v):
                continue
            k = int(v)
            at = int((k - 1) * per_vol + 1)
            if 1 <= k <= len(names) and 1 <= at <= triggers.size:    # (MATLAB errors past them)
                acq_texts.append(Text(float(triggers[at - 1]), 1.5, names[k - 1], BLACK,
                                      halign="center"))
        acq_ylim = (-0.1, 2.0)
    else:
        acq_ylim = (-0.1, 1.1)
    p4 = Panel(3, 0, title=editor.car_acq_dispstr[i], ylabel="Digio",
               traces=[Trace(np.ravel(car.acqTime), np.ravel(car.acq), "line", RED)],
               texts=acq_texts, xlim=xlim, ylim=acq_ylim, tag="carAcq")
    b1, b2 = channels[BUTTON1_CHANNEL - 1], channels[BUTTON2_CHANNEL - 1]
    p5 = Panel(4, 0, title="Button1: %i Button2: %i" % (BUTTON1_CHANNEL, BUTTON2_CHANNEL),
               ylabel="ADC", traces=[Trace(t, b1, "line", RED), Trace(t, b2, "line", BLACK)],
               xlim=xlim, ylim=_auto(np.concatenate([b1, b2])), tag="carButtons")
    resp = np.ravel(car.resp)
    p6 = Panel(5, 0, title=editor.car_respir_dispstr[i], ylabel="ADC",
               traces=[Trace(t, resp, "line", (0.0, 0.0, 1.0))], xlim=xlim, ylim=_auto(resp),
               tag="carRespir")
    cardio = np.ravel(car.cardio)
    p7 = Panel(6, 0, title=editor.car_cardio_dispstr[i], xlabel="Time (sec)", ylabel="ADC",
               traces=[Trace(t, cardio, "line", RED)], xlim=xlim, ylim=_auto(cardio),
               tag="carCardio")
    return [p3, p4, p5, p6, p7]
