"""Record the GLIR commands that reach GL (after vispy's filtering): import after fakegl;
``take()`` returns and clears the log, ``summary(log)`` totals the uploads and programs."""
import numpy as np
from vispy.gloo import glir

LOG = []
_orig = glir.GlirParser.parse


def parse(self, commands):
    for c in commands:
        if c[0] == "DATA":
            data = c[3]
            LOG.append(("DATA", c[1], int(np.asarray(data).nbytes)))
        elif c[0] in ("SHADERS", "CREATE", "DELETE", "SIZE", "DRAW"):
            LOG.append((c[0], c[1], c[2] if c[0] in ("CREATE", "SIZE") else None))
    return _orig(self, commands)


glir.GlirParser.parse = parse


def take():
    out = list(LOG)
    LOG.clear()
    return out


def summary(log):
    data = sum(x[2] for x in log if x[0] == "DATA")
    nd = sum(1 for x in log if x[0] == "DATA")
    sh = sum(1 for x in log if x[0] == "SHADERS")
    cr = [x[2] for x in log if x[0] == "CREATE"]
    return f"DATA {nd} cmds {data/1e6:.3f} MB, SHADERS {sh}, CREATE {cr}"
