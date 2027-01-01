"""Compare the exported model with Q1 labels and, optionally, another LB2 export."""
import argparse
import numpy as np
from scipy.spatial.distance import cdist
from prepare import N, RUN, HERE
from helpers import orb, sym, exp, func, err, mat

def predict(path, X, a):
    with open(path) as stream:
        tag,n,d,p = stream.readline().split()
        assert (tag,n,d)==('LB2','4900','41') and float(p)>0
        data = np.loadtxt(stream)
    assert len(data)==85+44*N and np.isfinite(data).all()
    mu, sd, bias = data[:41], data[41:82], data[82:85]
    assert (sd>0).all()
    train = data[85:-3*N].reshape(N,41)
    W = data[-3*N:].reshape(N,3)
    def batch(x):
        D = cdist((orb(x)-mu)/sd,train,'sqeuclidean')
        return sym(np.exp(-float(p)*D)@W+bias)
    T = np.vstack([batch(x) for x in np.array_split(X,24)])
    h = 1/(1/a).mean((1,2))[:,None]
    A = a.mean((1,2))[:,None]
    z = h*exp(func(T,lambda v:np.clip(v,0,1))*np.log(A/h))
    assert np.isfinite(z).all() and (np.linalg.eigvalsh(mat(z))>0).all()
    return z

if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--model',default=RUN/'laplace.txt')
    cli.add_argument('--reference')
    args = cli.parse_args()
    data = np.load(HERE/'layers.npz')
    a,K = data['a'][N:],data['K'][N:]
    X = np.load(RUN/'features.npy')[N:]
    z = predict(args.model,X,a)
    if args.reference:
        ref = predict(args.reference,X,a)
        print('max abs difference between exports',abs(z-ref).max())
        np.testing.assert_allclose(z,ref,rtol=1e-6,atol=2e-7)
    e = err(z,K)
    print('group n median mean p95 max count_above_5pct')
    for name,l,r in [('validation',0,700),('test',700,2100),('stress',2100,2450),
                     ('fresh',2450,3150),('fresh_stress',3150,3360)]:
        q=e[l:r]
        print(name,len(q),*np.round([np.median(q),q.mean(),np.percentile(q,95),q.max()],6),sum(q>5))
    assert np.percentile(e[2450:3150],95)<1.3 and e[3150:].mean()<4.2
    np.savetxt(RUN/'metrics.csv',np.c_[data['meta'][N:],K,z,e],delimiter=',',
        header='group,n,angle,shift,A,B,w1,w2,w3,w4,w5,w6,w7,w8,Fxx,Fyy,Fxy,Mxx,Myy,Mxy,error_pct',comments='')
    print('LB2 checks passed')
