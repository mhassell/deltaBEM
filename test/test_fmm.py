import numpy as np
import pytest
from scipy.sparse.linalg import LinearOperator

import ConvolutionQuadrature as CQ
import geometry
import helmholtz
import helmholtz_fmm


@pytest.fixture
def fmm2dpy():
    return pytest.importorskip("fmm2dpy")


@pytest.fixture
def geometries(fmm2dpy):
    return tuple(geometry.ellipse(128, ep, [1.0, 0.8], [0.0, 0.0])
                 for ep in (0, 1/6, -1/6))


@pytest.mark.parametrize("s", [0.7 + 0j, 1.5 + 2.0j, 5.0 - 4.0j])
def test_potentials_match_dense(geometries, s):
    g, _, _ = geometries
    angles = np.linspace(0, 2*np.pi, 193, endpoint=False)
    obs = np.column_stack((2*np.cos(angles), 1.7*np.sin(angles)))
    rng = np.random.default_rng(42)
    density = rng.normal(size=128) + 1j*rng.normal(size=128)
    dense = helmholtz.HelmholtzPotentials(g, obs)
    fast = helmholtz_fmm.HelmholtzPotentialsFMM(g, obs, eps=1e-10)
    for direct, accelerated in zip(dense, fast):
        np.testing.assert_allclose(accelerated(s) @ density, direct(s) @ density,
                                   rtol=2e-7, atol=1e-10)


@pytest.mark.parametrize("fork", [0, 1])
def test_boundary_single_layer_matches_dense(geometries, fork):
    g, gp, gm = geometries
    s = 2.0 + 1.3j
    density = np.random.default_rng(3).normal(size=128).astype(complex)
    direct = helmholtz.CalderonCalculusHelmholtz(g, gp, gm, fork)[0](s)
    fast = helmholtz_fmm.HelmholtzSingleLayerFMM(g, gp, gm, fork, 1e-10)(s)
    np.testing.assert_allclose(fast @ density, direct @ density,
                               rtol=2e-7, atol=1e-10)


def test_large_boundary_problem_exercises_fmm(fmm2dpy):
    n = 1024
    g, gp, gm = (geometry.ellipse(n, ep, [1.0, 0.8], [0.0, 0.0])
                 for ep in (0, 1/6, -1/6))
    density = np.random.default_rng(42).standard_normal(n)
    s = 20 + 10j
    direct = helmholtz.CalderonCalculusHelmholtz(g, gp, gm)[0](s) @ density
    fast = helmholtz_fmm.HelmholtzSingleLayerFMM(g, gp, gm, eps=1e-10)(s) @ density
    assert np.linalg.norm(fast - direct) / np.linalg.norm(direct) < 1e-7


def test_time_domain_solve_and_evaluation(fmm2dpy):
    g, gp, gm = (geometry.ellipse(48, ep, [1.0, 0.8], [0.0, 0.0])
                 for ep in (0, 1/6, -1/6))
    t = np.linspace(0, 2, 13)
    rhs = np.cos(np.arange(48)[:, None]*2*np.pi/48) * np.sin(t[None, :])**4
    obs = np.array([[2.0, 0.0], [0.0, 1.5], [-2.0, 1.0]])
    dense_v = helmholtz.CalderonCalculusHelmholtz(g, gp, gm)[0]
    fast_v = helmholtz_fmm.HelmholtzSingleLayerFMM(g, gp, gm, eps=1e-11)
    dense_eta = CQ.CQequation(dense_v, rhs, t[1])
    fast_eta = CQ.CQequation(fast_v, rhs, t[1], gmres_rtol=1e-11)
    np.testing.assert_allclose(fast_eta, dense_eta, rtol=2e-5, atol=2e-7)
    for direct, fast in zip(helmholtz.HelmholtzPotentials(g, obs),
                            helmholtz_fmm.HelmholtzPotentialsFMM(g, obs, 1e-11)):
        dense_field = CQ.CQforward(direct, dense_eta, t[1])
        fast_field = CQ.CQforward(fast, fast_eta, t[1])
        np.testing.assert_allclose(fast_field, dense_field, rtol=2e-5, atol=2e-7)


def test_coincident_source_target_rejected(geometries):
    g, _, _ = geometries
    with pytest.raises(ValueError, match="must not coincide"):
        helmholtz_fmm.HelmholtzPotentialsFMM(g, g["midpt"][:1])


def test_fmm_error_reported(geometries, fmm2dpy, monkeypatch):
    g, _, _ = geometries
    monkeypatch.setattr(fmm2dpy, "hfmm2d",
                        lambda **kwargs: type("Result", (), {"ier": 4})())
    op = helmholtz_fmm.HelmholtzPotentialsFMM(g, [[3.0, 0.0]])[0](1)
    with pytest.raises(RuntimeError, match="error code 4"):
        op @ np.ones(128)


def test_non_cq_frequency_rejected(geometries):
    g, _, _ = geometries
    op = helmholtz_fmm.HelmholtzPotentialsFMM(g, [[3.0, 0.0]])[0]
    with pytest.raises(ValueError, match=r"Re\(s\) > 0"):
        op(2j)


def test_gmres_nonconvergence_is_reported():
    matrix = np.diag([1.0, 2.0, 3.0])
    factory = lambda s: LinearOperator(matrix.shape, matvec=lambda x: matrix @ x)
    with pytest.raises(RuntimeError, match="GMRES failed at CQ frequency"):
        CQ.CQequation(factory, np.ones((3, 2)), 1.0, gmres_rtol=1e-14,
                      gmres_restart=1, gmres_maxiter=1)
