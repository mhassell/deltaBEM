deltaBEM in Python

This isn't meant to supercede or in any way replace the original Matlab implementation.  
This is just a learning tool for me that has some pretty cool capabilities.
If you're reading this and would like to use deltaBEM for research, check out the
Matlab implementation at www.math.udel.edu/~fjsayas/deltaBEM.

## Optional FMM acceleration for time-domain waves

The existing dense implementation remains the default. The optional
`fmm2dpy` Helmholtz FMM can accelerate the single-layer boundary operator
and single- and double-layer potential evaluation used with convolution
quadrature. The boundary equation uses matrix-free GMRES. Other Calderon
operators and the Laplace routines still use their dense implementations.

The published `fmm2dpy` 0.0.5 wheels support Python 3.11 and earlier; for
those wheels use NumPy 1.x. A source build or a newer backend may be needed
on other Python versions or platforms. For example, in a Python 3.11
environment install `numpy<2`, `scipy>=1.12`, `fmm2dpy==0.0.5`, and
`matplotlib` for the visualization:

```
python -m pip install "numpy<2" "scipy>=1.12" "fmm2dpy==0.0.5" matplotlib
python simulation_waves.py 128 100 --fmm
```

In code, use `helmholtz_fmm.HelmholtzSingleLayerFMM(g, gp, gm)` in
`CQ.CQequation` and `helmholtz_fmm.HelmholtzPotentialsFMM(g, obs)` in
`CQ.CQforward`. Both accept `eps`, the requested FMM precision. GMRES
tolerances and iteration limits can be set using the `gmres_rtol`,
`gmres_atol`, `gmres_restart`, and `gmres_maxiter` keyword arguments to
`CQequation`; nonconvergence raises an exception. FMM precision and GMRES
residual tolerance do not directly bound the final time-domain error, so
compare with the dense solution and refine them for the problem at hand.
The FMM path requires positive-real-part CQ frequencies and disallows
coincident source/target points, where these point kernels are singular.
It can be slower than dense operations for small problems; FMM2D threading
can be controlled with `OMP_NUM_THREADS`.


TBD:

1. Convergence studies with CQ (SL is done, DL TBD)

2. Plots/movies to learn how to use matplotlib and the like (DONE! Could use some tweaking, but it works!)

3. Need to figure out a replacement for the triangulateGeometry.m method.  I have some notes on this floating around.

4. In CalderonCalculusMatrices.py, laplace.py, and helmholtz.py need to fix using Pp and Pm with np.dot.  This will not work if Pp and Pm are sparse, and is pointless if they are scalar.

5. Need affine translations of geometries (not including inversions)

6. Need to parallelize & symmetrize CQ code

6. Long term goal: need to make np.solve and np.dot compatible with scipy sparse matrices.  
