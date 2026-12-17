"""Pure replay of frozen835 three-KGE feature lineage on arbitrary civil days."""
import numpy as np
from . import queue820 as raw_kernel, queue821 as old_geometry, queue815 as history


def raw(frame, names, axis):
    ready = history.history(frame, list(names), axis)[-1].sum(-1) >= 9
    values, codes = raw_kernel.build(frame, list(names), axis, ready)
    return values, codes, codes[:, :, 30] == 1


def paths(frame, names, axis):
    valid, reason = np.zeros((len(axis), 17), bool), np.ones((len(axis), 17), np.int8)
    for i, name in enumerate(names):
        rows = frame[frame.ticker == name]
        d, q = rows.date.to_numpy('datetime64[D]'), rows.rv.to_numpy(float)
        for t, s in enumerate(axis):
            end = d.searchsorted(s, side='left')
            if end < 22: continue
            days, value = d[end-22:end], q[end-22:end]
            if not (days < s).all(): raise ValueError('841_CURRENT_OR_FUTURE_FEATURE')
            if not np.isfinite(value).all(): reason[t, i] = 2; continue
            if not (value > 0).all(): reason[t, i] = 3; continue
            if name == 'IRAO' and (days == np.datetime64('2015-01-20')).any():
                reason[t, i] = 4; continue
            valid[t, i], reason[t, i] = True, 0
    return valid, reason


def replay(frame, names, train_s, train_i, archive_train_z, axis):
    """Use ALL original mature rows for normalization, not the new paired subset."""
    train_s, axis = np.asarray(train_s), np.asarray(axis)
    if len(train_s):
        unique = np.unique(train_s)
        older, _, ok = raw(frame, names, unique)
        pos = unique.searchsorted(train_s)
        historical = older[pos, train_i]
        if not ok[pos, train_i].all(): raise ValueError('841_ARCHIVE_TRAIN_RAW_UNAVAILABLE')
    else:
        historical = np.empty((0, 25))
    current, codes, ok = raw(frame, names, axis)
    fitted, z = np.zeros((len(train_s), 3)), np.zeros((len(axis), 17, 3))
    for i in range(17):
        at = np.flatnonzero(train_i == i)
        if len(at) < 22: continue
        fitted[at], z[:, i] = old_geometry.design(np.ascontiguousarray(historical[at]), current[:, i])
    fitted, z = fitted.clip(-1, 1), z.clip(-1, 1)
    z[~ok] = 0.
    np.testing.assert_allclose(fitted, archive_train_z, atol=1e-10, rtol=0.)
    path, reason = paths(frame, names, axis)
    return dict(train_z=fitted, query_z=z, raw_ok=ok, pathvalid=path, pathreason=reason, codes=codes)
