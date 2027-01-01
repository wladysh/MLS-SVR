"""Rebuild LB2 inputs from two-phase rasters, without fitting on test data."""
from pathlib import Path
import subprocess
import numpy as np
from scipy.io import savemat
from filters import batch
from helpers import orb, log

HERE = Path(__file__).resolve().parent
RUN = HERE.parents[1] / 'runs' / 'laplace_binary'
N = 4900

def features(a):
    high = a.max((1, 2))
    low = a.min((1, 2))
    assert np.all(high > low) and np.all(low > 0)
    mask = a[:, ::-1, :].transpose(0, 2, 1) == high[:, None, None]
    raw = subprocess.check_output([str(RUN / 'topology')], input=mask.tobytes())
    winding = np.fromstring(raw, sep=' ').reshape(len(a), 6)[:, :3]
    m = batch(a, 6)
    c = np.log(high / low)[:, None]
    f = (1 + m[:, 0, :1]) / 2
    g = m[:, 1:] / (4*f*(1-f))[:, :, None]
    g *= np.tanh(c/4)[:, None] ** np.arange(12)[:, None]
    return np.c_[c, f, g.reshape(len(a), 36), winding*c]

if __name__ == '__main__':
    RUN.mkdir(parents=True, exist_ok=True)
    subprocess.run(['g++','-std=c++17','-O3',str(HERE/'topology.cc'),'-o',str(RUN/'topology')],check=True)
    d = np.load(HERE/'layers.npz')
    a = d['a']
    X = features(a)
    aug = orb(X[:N])
    mu = aug.mean(0)
    sd = np.r_[1., .12, np.ones(36), 4., 4., 4.]
    p = .2 / np.sum((aug.std(0)/sd)**2)
    h = 1/(1/a).mean((1,2))[:,None]
    A = a.mean((1,2))[:,None]
    Y = log(d['K'][:N]/h[:N])/np.log(A[:N]/h[:N])
    assert X.shape == (8260,41) and np.isfinite(Y).all()
    np.save(RUN/'features.npy',X)
    savemat(RUN/'training.mat',dict(X=(X[:N]-mu)/sd,Y=Y,p=p,mu=mu,sd=sd,r=1e-6))
    print('Training', X[:N].shape, 'targets', Y.shape, 'p', p)
