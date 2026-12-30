"""
Convolution Quadrature routines
Last modified: July 31, 2021
"""

import numpy as np
from scipy.sparse.linalg import LinearOperator, gmres
import sys

def CQforward(F,g,kappa):
    """
    Input:
    F:     lambda of the complex parameter s, (d1 x d2)
    g:     RHS array (d2 x M+1)
    kappa: Time step size
    p:     (optional) lambda representing a time stepper (default is bdf 2)

    Output:
    h:     the convolution F(\partial_kappa)g (d1 x M+1)
    """
    # need to figure out varargin!
    p = lambda z : (1-z) + 0.5*(1-z)**2

    eps = np.finfo(float).eps
    d1 = F(1).shape[0]
    M  = g.shape[1]-1

    omega = np.exp(2*np.pi*1j/(M+1))
    R = eps**(0.5/(M+1))

    # scale
    h = g*(R**(np.arange(0,M+1)))
    h = np.fft.fft(h)
    u = np.zeros((d1,M+1))+1j*np.zeros((d1,M+1))
   
    for l in range(0,M+1):
        MAT = F(p(R*omega**(-l))/kappa)
        if len(MAT.shape)==1:
            MAT = MAT[:,np.newaxis]
            
        u[:,l] = MAT @ h[:,l]
    
    u = np.real(np.fft.ifft(u))
    u = u*(R**(-np.arange(0,M+1)))

    return u

def CQequation(F,g,kappa,*,gmres_rtol=1e-8,gmres_atol=0.0,
               gmres_restart=None,gmres_maxiter=None):
    """
    Input:
    F:     lambda of the complex parameter s, (d x d)
    g:     RHS array (d x M+1)
    kappa: Time step size
    p:     (optional) lambda representing a time stepper (default is bdf 2)
    F may return a scipy LinearOperator instead of a dense matrix. In that
    case GMRES is used with the supplied tolerances and iteration limits.

    Output:
    h:     the convolution F(\partial_kappa)^-1 g (d x M+1)
    """

    p = lambda z : (1-z) + 0.5*(1-z)**2

    eps = np.finfo(float).eps
    d = F(1).shape[0]
    M  = g.shape[1]-1

    omega = np.exp(2*np.pi*1j/(M+1))
    R = eps**(0.5/(M+1))

    # scale
    h = g*(R**(np.arange(0,M+1)))
    h = np.fft.fft(h)
    u = np.zeros((d,M+1))+1j*np.zeros((d,M+1))
    
    for l in range(0,M+1):
        mat = F(p(R*omega**(-l))/kappa)
        if isinstance(mat, LinearOperator):
            u[:,l], info = gmres(mat, h[:,l], rtol=gmres_rtol,
                                  atol=gmres_atol, restart=gmres_restart,
                                  maxiter=gmres_maxiter)
            if info != 0:
                raise RuntimeError(f"GMRES failed at CQ frequency {l}: info={info}")
        else:
            u[:,l] = np.linalg.solve(mat,h[:,l])

    u = np.real(np.fft.ifft(u))
    u = u*(R**(-np.arange(0,M+1)))

    return u
