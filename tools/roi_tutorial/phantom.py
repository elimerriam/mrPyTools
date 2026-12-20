"""A schematic head, defined by formulas in the subject's frame (frame A: mm, origin at the
head's centre; x right, y forward, z up): scalp, skull, cerebrospinal fluid, a folded cortical
ribbon around white matter. One patch of that ribbon, on the right hemisphere around the
occipital pole, is the tutorial's "visual cortex": it is flattened into a flat map, meshed into
a surface, and carries a made-up retinotopic map with three visual areas. Nothing is anatomy:
the formulas only give the pictures the structure real data have."""
import numpy as np

A, B, C = 66.0, 84.0, 62.0            # the brain's ellipsoid: half-axes in mm (x, y, z)
PIAL, SULCUS = 0.955, 0.135           # the gyral crowns' radius and the sulci's depth (units of the radius)
THICKNESS = 3.3                       # the cortical ribbon's thickness, mm
SKULL, SCALP = (1.0, 1.075), (1.075, 1.16)   # (in units of the ellipsoid's radius)
RADIUS = (A * B * C) ** (1.0 / 3.0)   # a mean radius, for lengths along the surface

# the patch: azimuth from the posterior pole towards the right, elevation, in degrees
THETA = (5.0, 71.0)
PHI = (-27.0, 35.0)
#: the visual areas along the elevation (fractions of the patch's height, bottom to top), and
#: the polar angle of the made-up map at each border: 90 the upper vertical meridian, 180 the
#: horizontal one, 270 the lower vertical one (the right hemisphere: the left visual field)
AREAS = (("V3v", 0.00, 0.15), ("V2v", 0.15, 0.35), ("V1", 0.35, 0.65), ("V2d", 0.65, 0.85), ("V3d", 0.85, 1.00))
ANGLE_KNOTS = ((0.00, 90.0), (0.15, 180.0), (0.35, 90.0), (0.50, 180.0), (0.65, 270.0), (0.85, 180.0), (1.00, 270.0))

#: the folds: plane waves over the direction from the head's centre (no pole anywhere)
_WAVES = ((np.array([0.62, -0.41, 0.67]), 15.5, 0.3), (np.array([-0.35, 0.86, 0.37]), 17.0, 1.7),
          (np.array([0.71, 0.57, -0.42]), 13.5, 4.1), (np.array([-0.18, -0.52, -0.84]), 19.0, 2.6),
          (np.array([0.93, 0.12, 0.34]), 9.0, 5.2))


def direction(theta, phi):
    """The unit vector (on the ellipsoid's own sphere) at azimuth ``theta`` and elevation ``phi``."""
    theta, phi = np.broadcast_arrays(np.asarray(theta, float), np.asarray(phi, float))
    return np.stack([np.cos(phi) * np.sin(theta), -np.cos(phi) * np.cos(theta), np.sin(phi)], axis=-1)


def ellipsoidal(p):
    """Points ``p`` (..., 3) in mm -> (rho, theta, phi): the radius in units of the brain's
    ellipsoid, the azimuth from the posterior pole (-y) towards +x and the elevation, radians."""
    p = np.asarray(p, float)
    n = p / np.array([A, B, C])
    rho = np.sqrt((n ** 2).sum(-1))
    safe = np.maximum(rho, 1e-12)
    phi = np.arcsin(np.clip(n[..., 2] / safe, -1, 1))
    theta = np.arctan2(n[..., 0], -n[..., 1])
    return rho, theta, phi


def _sulcal(n):
    """How deep in a sulcus the direction ``n`` (..., 3 unit vectors) is: 0 on a gyrus' crown to
    1 at a sulcus' depth."""
    w = sum(np.sin(k * (n @ e) + ph) for e, k, ph in _WAVES[:4]) / 4.0
    w = w + 0.35 * np.sin(_WAVES[4][1] * (n @ _WAVES[4][0]) + _WAVES[4][2])
    s = np.clip(0.5 - 0.95 * w, 0.0, 1.0)
    return s * s * (3.0 - 2.0 * s)


def sulcal(theta, phi):
    return _sulcal(direction(theta, phi))


def _pial(n):
    return PIAL - SULCUS * _sulcal(n)


def pial(theta, phi):
    """The pial surface's radius (units of the ellipsoid's radius) under (theta, phi)."""
    return _pial(direction(theta, phi))


def _ribbon(n):
    """The ribbon's thickness along the radius (units of the radius) in direction ``n``: THICKNESS
    mm across the surface, so more along the radius where the surface is steep."""
    eps = 2e-3
    ref = np.where(np.abs(n[..., 2:3]) < 0.9, np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0]))
    t1 = np.cross(n, ref)
    t1 = t1 / np.linalg.norm(t1, axis=-1, keepdims=True)
    t2 = np.cross(n, t1)
    g = []
    for t in (t1, t2):
        hi = n + eps * t
        lo = n - eps * t
        hi = hi / np.linalg.norm(hi, axis=-1, keepdims=True)
        lo = lo / np.linalg.norm(lo, axis=-1, keepdims=True)
        g.append((_pial(hi) - _pial(lo)) / (2 * eps))
    slope = np.sqrt(g[0] ** 2 + g[1] ** 2) / np.maximum(_pial(n), 0.3)
    return (THICKNESS / RADIUS) * np.sqrt(1.0 + slope ** 2)


def ribbon(theta, phi):
    return _ribbon(direction(theta, phi))


def point(theta, phi, rho):
    """The point at azimuth ``theta``, elevation ``phi`` (radians) and radius ``rho``: (..., 3) mm."""
    theta, phi, rho = np.broadcast_arrays(np.asarray(theta, float), np.asarray(phi, float), np.asarray(rho, float))
    return np.stack([A * rho * np.cos(phi) * np.sin(theta), -B * rho * np.cos(phi) * np.cos(theta),
                     C * rho * np.sin(phi)], axis=-1)


def sheet(theta, phi, depth):
    """The cortical ribbon's point at cortical depth ``depth`` (0: the white-matter boundary,
    1: the pial surface, mrTools' convention) under (theta, phi)."""
    n = direction(theta, phi)
    rho = _pial(n) - _ribbon(n) * (1.0 - np.asarray(depth, float))
    return n * rho[..., None] * np.array([A, B, C])


def tissue(p):
    """What is at the points ``p``: 0 air, 1 scalp, 2 skull, 3 fluid, 4 grey matter, 5 white
    matter (the ventricles and the fissure between the hemispheres are fluid)."""
    p = np.asarray(p, float)
    n = p / np.array([A, B, C])
    rho = np.sqrt((n ** 2).sum(-1))
    n = n / np.maximum(rho, 1e-12)[..., None]
    t = np.zeros(rho.shape, dtype=np.int8)
    t[(rho >= SCALP[0]) & (rho < SCALP[1])] = 1
    t[(rho >= SKULL[0]) & (rho < SKULL[1])] = 2
    inside = rho < SKULL[0]
    t[inside] = 3
    ni = n[inside]
    outer = _pial(ni)
    inner = outer - _ribbon(ni)
    ti = t[inside]
    ri = rho[inside]
    ti[ri < outer] = 4
    ti[ri < inner] = 5
    x, y, z = p[inside][:, 0], p[inside][:, 1], p[inside][:, 2]
    wall = (np.abs(x) < 1.4 + THICKNESS) & (z > -10.0) & (ri < inner)
    ti[wall] = 4
    ti[(np.abs(x) < 1.4) & (z > -14.0)] = 3
    for side in (-1.0, 1.0):                           # the lateral ventricles
        v = ((x - side * 11.0) / 6.5) ** 2 + ((y - 2.0) / 27.0) ** 2 + ((z - 4.0 - 0.011 * (y - 2.0) ** 2) / 6.0) ** 2
        ti[(v < 1.0) & (ri < inner)] = 3
    t[inside] = ti
    return t


#: the brightness of each tissue in a T1-weighted anatomy and in an EPI
T1 = np.array([4.0, 105.0, 22.0, 34.0, 96.0, 150.0])
EPI = np.array([6.0, 30.0, 12.0, 150.0, 118.0, 92.0])


def image(p, contrast=T1):
    p = np.asarray(p, float)
    return np.asarray(contrast, float)[tissue(p.reshape(-1, 3))].reshape(p.shape[:-1])


def patch_fraction(theta, phi):
    """(u, s): the place in the patch, 0-1 across (azimuth) and 0-1 up (elevation); outside the
    patch the values are outside 0-1."""
    u = (np.degrees(theta) - THETA[0]) / (THETA[1] - THETA[0])
    s = (np.degrees(phi) - PHI[0]) / (PHI[1] - PHI[0])
    return u, s


def _fan(u):
    """How far the areas have fanned out at ``u`` across the patch (they meet near the pole)."""
    return 0.56 + 0.50 * np.clip(u, 0, 1) ** 0.8


def _bend(u):
    return 0.04 * np.sin(4.4 * u + 0.6) * (0.4 + np.clip(u, 0, 1))


def warp(u, s):
    """The map's own height ``m`` at the patch's place (u, s): the visual areas (AREAS, ANGLE_KNOTS:
    fractions of m) fan out from the occipital pole and their borders bend a little, as borders do."""
    return 0.5 + (np.asarray(s, float) - 0.5) / _fan(u) + _bend(u)


def unwarp(u, m):
    """The patch's height ``s`` at which the map's height is ``m`` (a border: m of AREAS)."""
    return 0.5 + (np.asarray(m, float) - 0.5 - _bend(u)) * _fan(u)


def polar_angle(m):
    """The made-up map's polar angle (degrees) at the map's height ``m`` (:func:`warp`)."""
    xs, ys = zip(*ANGLE_KNOTS)
    return np.interp(m, xs, ys)


def eccentricity(u):
    """... and its eccentricity (degrees of visual angle), growing away from the pole."""
    return 0.5 + 11.5 * np.clip(u, 0, 1) ** 1.5


def area(s):
    """The visual area at the map's height ``s`` (an index into AREAS; -1 outside the map)."""
    s = np.asarray(s, float)
    out = np.full(s.shape, -1, dtype=int)
    for k, (_, lo, hi) in enumerate(AREAS):
        out[(s >= lo) & (s < hi)] = k
    return out
