"""Matrix-free Helmholtz operators for convolution quadrature.

The FMM is supplied by the optional fmm2dpy package.  These operators use
the same point-source discretization and scaled normals as helmholtz.py.
"""

import numpy as np
from scipy.sparse.linalg import LinearOperator
from scipy.spatial import cKDTree

import CalderonCalculusMatrices as CCM


def _points(points, name):
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2 or not len(points):
        raise ValueError(f"{name} must be a nonempty array of shape (n, 2)")
    if not np.all(np.isfinite(points)):
        raise ValueError(f"{name} must contain finite coordinates")
    return np.array(points.T, order="F", copy=True)


def _evaluator(sources, targets, eps, normals=None):
    try:
        import fmm2dpy
    except ImportError as exc:
        raise ImportError(
            "The FMM path requires fmm2dpy; see the installation notes in README.md"
        ) from exc

    if not np.isfinite(eps) or not 0 < eps < 1:
        raise ValueError("eps must be finite and between 0 and 1")
    sources = _points(sources, "sources")
    targets = _points(targets, "targets")
    if np.any(cKDTree(sources.T).query(targets.T)[0] == 0):
        # FMM2D omits coincident terms, whereas the deltaBEM kernels are singular.
        raise ValueError("source and target points must not coincide")
    if normals is not None:
        normals = _points(normals, "normals")
        if normals.shape != sources.shape:
            raise ValueError("one normal is required for each source")

    def operator(s):
        if not np.isfinite(s) or np.real(s) <= 0:
            raise ValueError("FMM convolution quadrature requires finite s with Re(s) > 0")

        def matvec(density):
            density = np.asarray(density, dtype=np.complex128).reshape(-1)
            # k = i*s converts the outgoing Helmholtz kernel to the CQ kernel.
            args = dict(eps=eps, zk=1j*s, sources=sources, targets=targets, pgt=1)
            if normals is None:
                args["charges"] = density
            else:
                # FMM2D's dipole convention matches -s/4 H_1(i*s*r) n.r/r.
                args["dipstr"] = density
                args["dipvec"] = normals
            result = fmm2dpy.hfmm2d(**args)
            if result.ier != 0:
                raise RuntimeError(f"FMM2D failed with error code {result.ier}")
            if result.pottarg is None or not np.all(np.isfinite(result.pottarg)):
                raise RuntimeError("FMM2D returned a non-finite or missing potential")
            return result.pottarg

        return LinearOperator(
            (targets.shape[1], sources.shape[1]), matvec=matvec, dtype=np.complex128
        )

    return operator


def HelmholtzPotentialsFMM(g, obs, eps=1e-9):
    """Return matrix-free single- and double-layer potential factories.

    ``eps`` is the requested FMM accuracy, not a bound on the total CQ error.
    Observation points must not coincide with source midpoints.
    """
    return (
        _evaluator(g["midpt"], obs, eps),
        _evaluator(g["midpt"], obs, eps, g["normal"]),
    )


def HelmholtzSingleLayerFMM(g, gp, gm, fork=0, eps=1e-9):
    """Return the matrix-free deltaBEM single-layer boundary operator."""
    plus = _evaluator(g["midpt"], gp["midpt"], eps)
    minus = _evaluator(g["midpt"], gm["midpt"], eps)
    _, _, pp, pm = CCM.CalderonCalculusMatrices(g, fork)
    n = len(g["midpt"])
    if len(gp["midpt"]) != n or len(gm["midpt"]) != n:
        raise ValueError("principal and companion geometries must have equal sizes")

    def operator(s):
        vp, vm = plus(s), minus(s)

        def matvec(density):
            yp, ym = vp @ density, vm @ density
            # The fork mixes companion rows, not source densities.
            if fork:
                return pp.dot(yp) + pm.dot(ym)
            return pp*yp + pm*ym

        return LinearOperator((n, n), matvec=matvec, dtype=np.complex128)

    return operator
