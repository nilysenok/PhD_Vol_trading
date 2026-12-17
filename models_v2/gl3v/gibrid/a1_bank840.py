"""Pure immutable issued-feature teacher bank and metadata potential for A1."""
import numpy as np
from . import a1_head840 as head

FIELDS = ('s', 'i', 'v', 'x', 'LJ', 'row', 'key', 'quote_sha')


def append(bank, arrays, mask, targets, key, quote_sha):
    s, lj, x = arrays['s'], arrays['query_LJ'], arrays['query_x']
    d, i = np.where(mask)
    if np.any(~arrays['query_ready'][d, i]) or not np.isfinite(x[d, i]).all():
        raise ValueError('TEACHER_NOT_AS_ISSUED_READY')
    if not ((s[d, None] < targets[d, i]).all() and
            (targets[d, i, 0] < targets[d, i, 1]).all() and
            (targets[d, i, 1] < targets[d, i, 2]).all()):
        raise ValueError('JOINT_TEACHER_CLOCK')
    row = dict(s=s[d].copy(), i=i.copy(), v=targets[d, i].copy(), x=x[d, i].copy(),
               LJ=lj[d, i].copy(), row=d.copy(), key=np.full(len(d), key, dtype='U32'),
               quote_sha=(np.asarray(quote_sha)[d, i].copy() if np.ndim(quote_sha) == 2
                          else np.full(len(d), quote_sha, dtype='U64')))
    for value in row.values():
        value.flags.writeable = False
    bank.append(row)


def gather(bank, cut):
    if bank:
        out = {k: np.concatenate([r[k] for r in bank]) for k in FIELDS}
    else:
        out = dict(s=np.empty(0, dtype='datetime64[D]'), i=np.empty(0, int),
                   v=np.empty((0, 3), dtype='datetime64[D]'), x=np.empty((0, 3)),
                   LJ=np.empty(0), row=np.empty(0, int), key=np.empty(0, dtype='U32'),
                   quote_sha=np.empty(0, dtype='U64'))
    if len(set(zip(out['s'].tolist(), out['i'].tolist()))) != len(out['s']):
        raise ValueError('DUPLICATE_TEACHER')
    if len(out['v']) and not (out['v'][:, 2] < cut).all():
        raise ValueError('IMMATURE_TEACHER_BANK')
    return {'train_'+k: v for k, v in out.items()}


def potential(arrays):
    i, s, x = (arrays['train_'+k] for k in ('i', 's', 'x'))
    count = np.bincount(i, minlength=17)
    active = np.flatnonzero(count >= 22)
    detail = dict(active=active, teacher_counts=count, potential=np.array(False),
                  rank=np.zeros(2, int), tau=np.array(np.nan), reference=np.array(np.nan),
                  query_support=np.zeros((17, 3), int), head_policy=np.array('COLD_LJ'))
    for name in active:
        ready = arrays['query_ready'][:, name]
        q = arrays['query_x'][ready, name]
        detail['query_support'][name] = [len(q), (abs(q[:, 1]) > 1e-12).sum(),
                                         (abs(q[:, 2]) > 1e-12).sum()]
    if len(active) < 9:
        return detail
    specs = [head.design(i, s, x, r) for r in head.RULES]
    rank = head.rank_gate(*specs)
    detail.update(head_policy=np.array(head.policy(len(active), rank['ranks'])), rank=rank['ranks'], tau=np.array(rank['tau']), reference=np.array(rank['reference']),
                  full_spectrum=rank['full_spectrum'], residual_H=rank['residuals'][0],
                  residual_S=rank['residuals'][1], nuisance_C=rank['nuisance'][0],
                  nuisance_H=rank['nuisance'][1], D=np.array(specs[0]['D']))
    support = (detail['query_support'][active] >= 22).all(axis=1).sum() >= 9
    detail['potential'] = np.array(rank['passed'] and support)
    return detail
