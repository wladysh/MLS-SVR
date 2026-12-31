"""Reproduce the 38 geometry features and training-only normalization."""
import numpy as np
from scipy.io import savemat
from features import ROOT, RUN, features, orb, log

def prepare():
    data = np.load(ROOT / 'data/layers.npz')
    fields = np.where(data['fluid'], 0, 1000)
    assert fields.shape == (3309, 32, 32)
    X = np.vstack([features(batch) for batch in np.array_split(fields, 60)])
    train = X[:2796]
    augmented = orb(train)
    mu, sd = augmented.mean(0), augmented.std(0)
    assert np.isfinite(X).all() and (sd > 0).all()
    RUN.mkdir(parents=True, exist_ok=True)
    np.save(RUN / 'features.npy', X)
    params = {'X': (train-mu)/sd, 'Y': log(data['K'][:2796]), 'mu': mu,
              'sd': sd, 'p': .005, 'gamma': 2/(3*1e-5), 'lambda': 2.}
    savemat(RUN / 'training.mat', params)
    print('Training matrix', train.shape)

if __name__ == '__main__':
    prepare()
