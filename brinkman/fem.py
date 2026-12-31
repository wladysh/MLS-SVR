"""Recover 24 oriented controls from nine archived Amandus cell solves."""
from pathlib import Path
import numpy as np


def controls():
    path = Path(__file__).resolve().parent / "data" / "cells.csv"
    fields, tensors = [], []
    for row in np.loadtxt(path, delimiter=","):
        width, tx, ty, xx, yy, xy, yx = row[:7]
        if width not in (10, 14, 18):
            continue
        field = row[7:].reshape(32, 32)
        assert np.isin(field, [0, 1000]).all() and (field == 0).sum() == 32 * width
        assert abs(xy - yx) < 1e-6 * (xx + yy)
        for swap in (False, True):
            if swap and tx == ty:
                continue
            for reflect in (False, True):
                if reflect and ty == 0:
                    continue
                grid = field.T if swap else field
                fields.append(grid[:, ::-1] if reflect else grid)
                diag = [yy, xx] if swap else [xx, yy]
                tensors.append(diag + [(-1 if reflect else 1) * (xy + yx) / 2])
    assert len(fields) == 24
    return np.array(fields), np.array(tensors)
