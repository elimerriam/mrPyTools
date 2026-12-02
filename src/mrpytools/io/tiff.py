"""A minimal baseline TIFF writer and reader (numpy and the standard library only).

What File > Export > Export Images needs from MATLAB's ``imwrite(img, filename, 'tif')``: an
8-bit RGB (or grayscale) image written as a baseline TIFF that every reader opens -- here
uncompressed (MATLAB's default for non-binary images is PackBits; the pixels are the same) -- and
``im2uint8``, the conversion imwrite applies to a double image. The layout follows libtiff's,
which MATLAB's Tiff class uses: the 8-byte header, the strips (about 8 kB each, libtiff's
default), the image file directory (IFD) at the end with its entries sorted by tag, and the
values that do not fit in an entry after the IFD, in the order libtiff writes them. The tags are
those imwrite writes for an RGB uint8 image (:data:`DEFAULT_TAGS`): ImageWidth, ImageLength,
BitsPerSample, Compression, PhotometricInterpretation, StripOffsets, Orientation (top-left),
SamplesPerPixel, RowsPerStrip, StripByteCounts, XResolution and YResolution (72),
PlanarConfiguration (chunky), ResolutionUnit (inch) -- an uncompressed file is byte for byte
the one MATLAB R2025b's imwrite(img, f, 'tif', 'Compression', 'none') writes.

:func:`read_tiff` reads baseline strip TIFFs (uncompressed or PackBits, 8 bits per sample, either
byte order): the tests read the files back with it, and it reads MATLAB's own TIFFs.
"""

from __future__ import annotations

import os
import struct

import numpy as np

from ..mlab import mround
from .writeguard import check_write

__all__ = ["write_tiff", "read_tiff", "im2uint8", "tiff_tags", "STRIP_SIZE_DEFAULT",
           "TAG_NAMES"]

#: libtiff's STRIP_SIZE_DEFAULT: TIFFDefaultStripSize makes strips of about this many bytes
STRIP_SIZE_DEFAULT = 8192

#: tag number -> name (the tags written or read here)
TAG_NAMES = {254: "NewSubfileType", 256: "ImageWidth", 257: "ImageLength",
             258: "BitsPerSample", 259: "Compression", 262: "PhotometricInterpretation",
             270: "ImageDescription", 273: "StripOffsets", 274: "Orientation",
             277: "SamplesPerPixel", 278: "RowsPerStrip", 279: "StripByteCounts",
             282: "XResolution", 283: "YResolution", 284: "PlanarConfiguration",
             296: "ResolutionUnit", 305: "Software", 306: "DateTime"}

_SHORT, _LONG, _RATIONAL, _ASCII, _BYTE = 3, 4, 5, 2, 1
_TYPE_SIZE = {1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 6: 1, 7: 1, 8: 2, 9: 4, 10: 8, 11: 4, 12: 8}


def im2uint8(img) -> np.ndarray:
    """MATLAB ``im2uint8``, as imwrite applies it to a double or single image: values scaled
    by 255 and rounded (halves up), clipped to [0, 255], NaN -> 0. uint8 data are returned as
    they are; logical data become 0/255."""
    a = np.asarray(img)
    if a.dtype == np.uint8:
        return a
    if a.dtype == np.bool_:
        return np.where(a, 255, 0).astype(np.uint8)
    if a.dtype.kind in "iu":
        raise TypeError(f"im2uint8 of {a.dtype} data is not supported")
    x = np.asarray(a, dtype=np.float64) * 255.0
    x = np.where(np.isnan(x), 0.0, x)
    return np.clip(mround(x), 0, 255).astype(np.uint8)


def _rows_per_strip(width, samples, height) -> int:
    """TIFFDefaultStripSize: rows of about STRIP_SIZE_DEFAULT bytes, at least 1, at most the
    image."""
    scanline = max(1, int(width) * int(samples))
    return int(max(1, min(int(height), STRIP_SIZE_DEFAULT // scanline)))


def write_tiff(path, img, *, resolution=72.0, software=None, description=None,
               rows_per_strip=None) -> str:
    """``imwrite(img, path, 'tif', 'Compression', 'none')`` for an 8-bit image: ``img`` is rows x
    cols x 3 (RGB) or rows x cols (grayscale), uint8 -- a double or single image is converted
    with :func:`im2uint8` first, as imwrite does. ``resolution`` (dots per inch, imwrite's
    'Resolution'), ``software`` and ``description`` (the Software and ImageDescription tags,
    written only when given) and ``rows_per_strip`` (default libtiff's, about 8 kB per strip).
    Returns ``path``. Inside the folder of a session open read-only nothing is written
    (io/writeguard.py)."""
    check_write(path)
    a = im2uint8(img)
    if a.ndim == 3 and a.shape[2] == 1:
        a = a[:, :, 0]
    if a.ndim == 2:
        samples, photometric = 1, 1                  # BlackIsZero
    elif a.ndim == 3 and a.shape[2] == 3:
        samples, photometric = 3, 2                  # RGB
    else:
        raise ValueError(f"write_tiff: expected rows x cols or rows x cols x 3, got {a.shape}")
    height, width = int(a.shape[0]), int(a.shape[1])
    if height < 1 or width < 1:
        raise ValueError("write_tiff: empty image")
    rps = _rows_per_strip(width, samples, height) if rows_per_strip is None \
        else int(max(1, min(height, rows_per_strip)))
    raw = np.ascontiguousarray(a).reshape(height, width * samples)  # chunky: RGBRGB... per row
    strips = [raw[r:r + rps].tobytes() for r in range(0, height, rps)]
    offsets, pos = [], 8
    for s in strips:
        offsets.append(pos)
        pos += len(s)
    diroff = pos + (pos & 1)                        # libtiff: the IFD starts on a word boundary

    def short_long(tag, value):
        return (tag, _SHORT, [value]) if value <= 0xFFFF else (tag, _LONG, [value])

    res = _rational(resolution)
    counts = [len(s) for s in strips]
    # (tag, type, values), in the order libtiff's TIFFWriteDirectorySec writes them: it inserts
    # each entry at its sorted place in the IFD, but writes the values that do not fit in an
    # entry in this order, one after the other, after the IFD. As MATLAB's imwrite (R2025b,
    # checked byte for byte by tests/test_export_reference.py): Orientation (top-left) is
    # written, StripByteCounts is SHORT when every count fits in 16 bits (libtiff's
    # TIFFWriteDirectoryTagShortLong...), StripOffsets is always LONG
    entries = [short_long(256, width), short_long(257, height),
               (282, _RATIONAL, [res]), (283, _RATIONAL, [res]),
               (258, _SHORT, [8] * samples), (259, _SHORT, [1]), (262, _SHORT, [photometric]),
               (274, _SHORT, [1]),
               (277, _SHORT, [samples]), short_long(278, rps), (284, _SHORT, [1]),
               (296, _SHORT, [2]),
               (279, _SHORT if max(counts) <= 0xFFFF else _LONG, counts),
               (273, _LONG, offsets)]
    if description is not None:
        entries.append((270, _ASCII, str(description).encode("latin-1") + b"\x00"))
    if software is not None:
        entries.append((305, _ASCII, str(software).encode("latin-1") + b"\x00"))
    n = len(entries)
    dataoff = diroff + 2 + 12 * n + 4
    extra = bytearray()
    ifd = {}
    for tag, typ, values in entries:
        payload = _pack_values(typ, values)
        count = len(values) if typ != _ASCII else len(payload)
        if len(payload) <= 4:
            field = payload.ljust(4, b"\x00")
        else:
            field = struct.pack("<I", dataoff + len(extra))
            extra += payload
            if len(extra) & 1:                     # libtiff keeps tif_dataoff even
                extra += b"\x00"
        ifd[tag] = struct.pack("<HHI", tag, typ, count) + field
    out = bytearray(b"II" + struct.pack("<HI", 42, diroff))
    for s in strips:
        out += s
    out += b"\x00" * (diroff - len(out))
    out += struct.pack("<H", n)
    for tag in sorted(ifd):
        out += ifd[tag]
    out += struct.pack("<I", 0)
    out += extra
    path = os.fspath(path)
    with open(path, "wb") as f:
        f.write(bytes(out))
    return path


def _rational(x):
    """A resolution as a TIFF RATIONAL (numerator, denominator), as libtiff converts a float."""
    x = float(x)
    if x == int(x) and 0 <= x < 2 ** 32:
        return int(x), 1
    den = 1
    while den < 1_000_000 and abs(x * den - round(x * den)) > 1e-9:
        den *= 10
    return int(round(x * den)), den


def _pack_values(typ, values) -> bytes:
    if typ == _ASCII:
        return bytes(values)
    if typ == _SHORT:
        return struct.pack("<%dH" % len(values), *values)
    if typ == _LONG:
        return struct.pack("<%dI" % len(values), *values)
    if typ == _RATIONAL:
        return b"".join(struct.pack("<II", int(a), int(b)) for a, b in values)
    raise ValueError(f"TIFF type {typ}")


# ----------------------------------------------------------------------------------------------
# reading
# ----------------------------------------------------------------------------------------------
def tiff_tags(data) -> tuple:
    """``(endian, tags)`` of the first IFD of TIFF bytes ``data``: tags maps the tag number to
    its values (a tuple of numbers, a str for ASCII, (num, den) pairs for RATIONAL)."""
    if data[:2] == b"II":
        e = "<"
    elif data[:2] == b"MM":
        e = ">"
    else:
        raise ValueError("not a TIFF file")
    magic, off = struct.unpack(e + "HI", data[2:8])
    if magic != 42:
        raise ValueError("not a classic TIFF file (BigTIFF is not supported)")
    n = struct.unpack(e + "H", data[off:off + 2])[0]
    tags = {}
    for k in range(n):
        p = off + 2 + 12 * k
        tag, typ, count = struct.unpack(e + "HHI", data[p:p + 8])
        size = _TYPE_SIZE.get(typ, 1) * count
        vp = p + 8 if size <= 4 else struct.unpack(e + "I", data[p + 8:p + 12])[0]
        raw = data[vp:vp + size]
        if typ == _ASCII:
            tags[tag] = raw.split(b"\x00", 1)[0].decode("latin-1")
        elif typ == _SHORT:
            tags[tag] = struct.unpack(e + "%dH" % count, raw)
        elif typ == _LONG:
            tags[tag] = struct.unpack(e + "%dI" % count, raw)
        elif typ == _RATIONAL:
            v = struct.unpack(e + "%dI" % (2 * count), raw)
            tags[tag] = tuple(zip(v[0::2], v[1::2]))
        elif typ in (_BYTE, 7):
            tags[tag] = tuple(raw)
        else:
            tags[tag] = raw
    return e, tags


def _unpackbits(buf: bytes, expected: int) -> bytes:
    """PackBits decoding (TIFF compression 32773)."""
    out = bytearray()
    i, n = 0, len(buf)
    while i < n and len(out) < expected:
        c = buf[i]
        i += 1
        if c < 128:
            out += buf[i:i + c + 1]
            i += c + 1
        elif c > 128:
            out += bytes([buf[i]]) * (257 - c)
            i += 1
    return bytes(out)


def read_tiff(path):
    """The first image of a baseline strip TIFF: ``(img, tags)``, ``img`` rows x cols x samples
    (rows x cols for one sample) uint8, ``tags`` as :func:`tiff_tags` gives them. 8 bits per
    sample, chunky, uncompressed or PackBits."""
    with open(os.fspath(path), "rb") as f:
        data = f.read()
    _, tags = tiff_tags(data)
    width, height = int(tags[256][0]), int(tags[257][0])
    samples = int(tags.get(277, (1,))[0])
    if any(int(b) != 8 for b in tags.get(258, (1,))):
        raise ValueError(f"read_tiff: only 8 bits per sample (BitsPerSample {tags.get(258)})")
    if int(tags.get(284, (1,))[0]) != 1:
        raise ValueError("read_tiff: only chunky (PlanarConfiguration 1) images")
    comp = int(tags.get(259, (1,))[0])
    rps = int(tags.get(278, (height,))[0])
    offsets, counts = tags[273], tags[279]
    pixels = bytearray()
    for k, (o, c) in enumerate(zip(offsets, counts)):
        chunk = data[o:o + c]
        rows = min(rps, height - k * rps)
        if comp == 1:
            pixels += chunk
        elif comp == 32773:
            pixels += _unpackbits(chunk, rows * width * samples)
        else:
            raise ValueError(f"read_tiff: compression {comp} is not supported")
    img = np.frombuffer(bytes(pixels[:height * width * samples]), dtype=np.uint8)
    img = img.reshape(height, width, samples)
    return (img[:, :, 0] if samples == 1 else img), tags
