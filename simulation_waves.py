# make a time domain simulation of a scattering problem
# last modified: December 15, 2017

import numpy as np
import ConvolutionQuadrature as CQ
import geometry
import helmholtz
import waves
import CalderonCalculusTest as CCT
import argparse
import matplotlib.pyplot as plt
from matplotlib import animation

# command line arguments
parser = argparse.ArgumentParser()
parser.add_argument("N", type=int)
parser.add_argument("M", type=int)
parser.add_argument("--fmm", action="store_true", help="use FMM and GMRES")
parser.add_argument("--fmm-eps", type=float, default=1e-9,
                    help="requested FMM precision (default: 1e-9)")
args = parser.parse_args()
N, M = args.N, args.M

# geometry
g = geometry.kite(N,0)
gp = geometry.kite(N,1./6)
gm = geometry.kite(N,-1./6)

# signal
T = 10
kappa = float(T)/M
direction = np.array([1,0])
tlag = 2
signal = lambda t: np.sin(2*t)**9*(t>=0)
signalp = lambda t: 18*np.sin(2*t)**8*np.cos(2*t)*(t>=0)
uincp = waves.planewave(signal,signalp,direction,tlag,gp['midpt'],gp['normal'],T,M,0)
uincm = waves.planewave(signal,signalp,direction,tlag,gm['midpt'],gm['normal'],T,M,0)
beta0 = -(0.5*uincp+0.5*uincm)

if args.fmm:
    import helmholtz_fmm
    V = helmholtz_fmm.HelmholtzSingleLayerFMM(g,gp,gm,eps=args.fmm_eps)
else:
    V = helmholtz.CalderonCalculusHelmholtz(g,gp,gm)[0]

eta = CQ.CQequation(V,beta0,kappa)

# postprocessing
x = np.linspace(-4,4,100)
y = np.linspace(-4,4,100)

X,Y = np.meshgrid(x,y)

obs = np.array([X.flatten(), Y.flatten()]).T

if args.fmm:
    POTS = helmholtz_fmm.HelmholtzPotentialsFMM(g,obs,eps=args.fmm_eps)
else:
    POTS = helmholtz.HelmholtzPotentials(g,obs)

S = POTS[0]

uscat = CQ.CQforward(S,eta,kappa)

uscat = uscat.reshape(100,100,M+1)
uinc = waves.planewave(signal,signalp,direction,tlag,obs,[],T,M,0)
uinc = uinc.reshape(100,100,M+1)

utotal = uinc + uscat

fig = plt.figure()
ax = plt.axes()

def animate(i):
    z = utotal[:,:,i]
    cont = plt.pcolormesh(X,Y,z)
    #cont = plt.contourf(X,Y,z)
    return cont

anim = animation.FuncAnimation(fig,animate,frames=M,repeat=False)
plt.show()
