"""Conditional probabilities of matching unique modes, in eight independent blocks.

The first call compiles the adjacent Rust file into a per-user cache. Call
prepare() in a parent before spawning workers to avoid redundant compilation.
"""

import ctypes as ct
from functools import lru_cache
import hashlib
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile

import numpy as np


@lru_cache(maxsize=1)
def prepare():
    source = Path(__file__).resolve().with_suffix(".rs")
    key = hashlib.sha256(source.read_bytes()).hexdigest()[:24]
    cache = Path(os.environ.get("LOCALAPPDATA", Path.home() / ".cache")) / "chronorep-events"
    cache.mkdir(exist_ok=True, parents=True)
    suffix = {"darwin": ".dylib", "win32": ".dll"}.get(sys.platform, ".so")
    target = cache / f"events-{platform.machine()}-{key}{suffix}"
    if not target.exists():
        with tempfile.TemporaryDirectory(dir=cache) as tmp:
            dest = Path(tmp) / ("event_kernel" + suffix)
            subprocess.run(
                ["rustc", "--edition=2021", "--crate-type=cdylib", "-O", "-C", "panic=abort",
                 str(source), "-o", str(dest)],
                check=True, cwd=tmp,
            )
            try:
                # Atomic publication. Another worker may have won this race.
                dest.rename(target)
            except OSError:
                if not target.exists():
                    raise
    f = ct.CDLL(str(target)).event_blocks
    vec = np.ctypeslib.ndpointer
    p = vec(np.float64, ndim=2, flags=("C_CONTIGUOUS", "ALIGNED"))
    depth = vec(np.uint32, ndim=1, flags=("C_CONTIGUOUS", "ALIGNED"))
    seed = vec(np.uint64, ndim=1, flags=("C_CONTIGUOUS", "ALIGNED"))
    f.argtypes = [ct.c_size_t, ct.c_size_t, p, ct.c_double, depth, depth,
                  seed, ct.c_size_t, p, p]
    f.restype = None
    return f


def blocks(p, alpha, n1, n2, seeds, draws=8192):
    """Return (independent, shared) conditional J probabilities, each (rows, 8).

    p is a matrix of class probabilities. Alpha is common to all rows in
    this call. n1, n2 and seeds have one integer per row. Use the same seed
    for the same record across methods. Shallow pairs (both depths <=8)
    use an exact calculation, so their eight entries are identical.
    """
    p = np.require(p, dtype=np.float64, requirements=["C", "A"])
    if p.ndim != 2 or not p.shape[1] or np.any(p < 0) or not np.all(
        np.abs(p.sum(axis=1) - 1.) <= 1e-10
    ):
        raise ValueError("p must be a matrix of nonnegative unit-sum rows")
    if np.ndim(alpha) or not 1e-12 <= float(alpha) <= 1e12:
        raise ValueError("alpha must be a scalar in [1e-12, 1e12]")
    if not isinstance(draws, (int, np.integer)) or not 0 < draws < 2**32 or draws % 8:
        raise ValueError("draws must be a positive multiple of eight below 2**32")
    n, k = p.shape

    def depth(x):
        x = np.asarray(x)
        if x.shape != (n,) or x.dtype.kind not in "iu" or np.any(x < 1) or np.any(x > 10**6):
            raise ValueError("depths must be integer vectors in [1, 1000000]")
        return np.require(x, dtype=np.uint32, requirements=["C", "A"])

    n1, n2 = depth(n1), depth(n2)
    seeds = np.require(seeds, dtype=np.uint64, requirements=["C", "A"])
    if seeds.shape != (n,):
        raise ValueError("seeds must have one element per record")
    i = np.empty((n, 8), dtype=np.float64)
    s = np.empty_like(i)
    prepare()(n, k, p, float(alpha), n1, n2, seeds, int(draws), i, s)
    return i, s
