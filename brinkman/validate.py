"""Validate the exported weights, then export 24 FEM control cases for Amandus."""
import csv
import numpy as np
from scipy.spatial.distance import cdist
from features import ROOT, RUN, mat, exp, inv, err, orb, sym

GROUPS = [('validation',100), ('test',180), ('FEM',24), ('slope',15),
          ('multi',3), ('crop',7), ('extreme',4), ('sweep',180)]

def validate():
    data = np.load(ROOT / 'data/layers.npz')
    with (RUN / 'brinkman.txt').open() as stream:
        tag, n, d, p = stream.readline().split()
        assert (tag, n, d) == ('BKV3', '2796', '38')
        n,d,p = int(n),int(d),float(p)
        w = np.loadtxt(stream)
    mu, sd, bias = w[:d], w[d:2*d], w[2*d:2*d+3]
    x = w[2*d+3:-3*n].reshape(n,d)
    weights = w[-3*n:].reshape(n,3)
    def predict(z):
        return np.exp(-p * cdist(z,x,'sqeuclidean')) @ weights + bias
    check = np.loadtxt(RUN/'octave_check.csv', delimiter=',')
    np.testing.assert_allclose(predict(x[:10]),check,atol=1e-7,rtol=0)
    X = np.load(RUN/'features.npy')
    np.testing.assert_allclose((X[:n]-mu)/sd,x,atol=1e-10)
    y = exp(sym(predict((orb(X[n:])-mu)/sd)))
    ref = data['K'][n:]
    assert len(y) == sum(count for _,count in GROUPS)
    assert np.isfinite(y).all() and (np.linalg.eigvalsh(mat(y))>0).all()
    rows = []
    start = 0
    for name,count in GROUPS:
        idx = slice(start,start+count)
        e = err(y[idx],ref[idx])
        r = err(inv(y[idx]),inv(ref[idx]))
        rows.append([name,count,*np.percentile(e,[50,95,100]),np.percentile(r,95)])
        print(name, count, np.round(rows[-1][2:],5))
        if name != 'validation':
            assert not np.any((abs(ref[idx,2])>1e-8)&(ref[idx,2]*y[idx,2]<=0))
        if name=='test': assert np.percentile(e,95)<5
        if name=='sweep': assert e.max()<5
        if name=='FEM':
            assert e.max()<2
            fields = np.where(data['fluid'][n+start:n+start+count],0,1000)
            export = np.column_stack((fields.reshape(count,1024),y[idx],ref[idx]))
        start += count
    with (RUN/'metrics.csv').open('w',newline='') as stream:
        writer=csv.writer(stream, lineterminator='\n')
        writer.writerow(['group','count','median_K_pct','p95_K_pct','max_K_pct','p95_R_pct'])
        writer.writerows(rows)
    np.savetxt(RUN/'brinkman_test.csv',export,delimiter=',',fmt='%.17g')
    print('413 checks passed')

if __name__ == '__main__':
    validate()
