"""Reproducible validation grid and fixed-test learning curve."""
import argparse
import csv
from itertools import product

import numpy as np
from scipy.io import savemat
from scipy.linalg import solve
from scipy.spatial.distance import cdist

from features import ROOT, RUN, log, exp, inv, err, orb, sym


def fit_predict(train, test, targets, p, penalty, coupling):
    # Equivalent mean/contrast decomposition to fit_brinkman.m.
    augmented = orb(train)
    mu, sd = augmented.mean(0), augmented.std(0)
    x = (train-mu)/sd
    v = (orb(test)-mu)/sd
    kernel = np.exp(-p*cdist(x, x, 'sqeuclidean'))
    query = np.exp(-p*cdist(v, x, 'sqeuclidean'))
    mean = targets.mean(1, keepdims=True)
    z = np.zeros((len(v), 3))
    for target, ridge in [(mean, penalty/(coupling+1)), (targets-mean, penalty)]:
        rhs = np.column_stack((target, np.ones(len(x))))
        coef = solve(kernel + ridge*np.eye(len(x)), rhs, assume_a='pos')
        bias = coef[:, :-1].sum(0)/coef[:, -1].sum()
        z += query @ (coef[:, :-1]-coef[:, [-1]]*bias) + bias
    return exp(sym(z))


def search(x, y):
    results = []
    grid = [(0.002,1e-7), (0.005,1e-6), (0.01,1e-5), (0.005,1e-5), (0.002,1e-6)]
    for (p, penalty), coupling in product(grid, (0.1, 2.0)):
        pred = fit_predict(x[:2796], x[2796:2896], log(y[:2796]), p, penalty, coupling)
        ref = y[2796:2896]
        k95 = np.percentile(err(pred,ref),95)
        r95 = np.percentile(err(inv(pred),inv(ref)),95)
        results.append([max(k95,r95),p,coupling,coupling/(3*penalty),k95,r95])
    with (RUN/'selection.csv').open('w',newline='') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(['score','p','lambda','gamma','p95_K_pct','p95_R_pct'])
        writer.writerows(sorted(results))
    print('Best validation score and parameters', min(results))


def curve(x,y):
    # Use one deterministic sequence of nested training subsets.
    order = np.random.default_rng(411).permutation(2796)
    test = slice(2896,3076)
    ref = y[test]
    results = []
    for n in (100,300,600,1200,1800,2796):
        idx = order[:n]
        pred = fit_predict(x[idx], x[test], log(y[idx]), .005, 1e-5, 2.)
        e = err(pred,ref)
        results.append([n,*np.sqrt(np.mean((pred-ref)**2,axis=0)),np.median(e),np.mean(e)])
    np.savetxt(RUN/'learning_curve.csv', results, fmt='%.12g', delimiter=',',
               header='grids,rmse_xx,rmse_yy,rmse_xy,median_pct,mean_pct',comments='')
    savemat(RUN/'evaluation.mat',dict(P=pred,Y=ref,curve=np.array(results)))
    print('Final curve row',results[-1])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--search',action='store_true')
    args = parser.parse_args()
    X = np.load(RUN/'features.npy')
    Y = np.load(ROOT/'data/layers.npz')['K']
    if args.search:
        search(X,Y)
    curve(X,Y)
