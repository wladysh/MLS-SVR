"""Refit prefixes of a fixed random permutation, using fixed preprocessing."""
import numpy as np
from scipy.io import loadmat
from scipy.linalg import solve
from scipy.spatial.distance import cdist
from prepare import RUN,HERE
from helpers import orb,sym,err,func,exp
d=loadmat(RUN/'training.mat')
p=d['p'].item()
r=d['r'].item()
data=np.load(HERE/'layers.npz')
test=slice(7350,8050)
a,K=data['a'][test],data['K'][test]
h=1/(1/a).mean((1,2))[:,None]
A=a.mean((1,2))[:,None]
features=np.load(RUN/'features.npy')[test]
Z=(orb(features)-d['mu'])/d['sd']
order=np.random.default_rng(42).permutation(4900)
rows=[]
for n in [350,700,1400,2450,3500,4900]:
    idx=order[:n]
    X,Y=d['X'][idx],d['Y'][idx]
    G=np.exp(-p*cdist(X,X,'sqeuclidean'))
    M=Y.mean(1,keepdims=True)
    W=B=0
    for target,penalty in [(M,r/3),(Y-M,r)]:
        H=G.copy(order='F')
        H.flat[::n+1]+=penalty
        V=solve(H,np.c_[target,np.ones(n)],assume_a='pos',overwrite_a=True)
        b=V[:,:-1].sum(0)/V[:,-1].sum()
        B=B+b
        W=W+V[:,:-1]-V[:,[-1]]*b
    T=sym(np.exp(-p*cdist(Z,X,'sqeuclidean'))@W+B)
    E=err(h*exp(func(T,lambda v:np.clip(v,0,1))*np.log(A/h)),K)
    rows.append([n,np.median(E),E.mean(),np.percentile(E,95)])
    print(rows[-1],flush=True)
np.savetxt(RUN/'curve.csv',rows,delimiter=',',header='n,median,mean,p95',comments='')
