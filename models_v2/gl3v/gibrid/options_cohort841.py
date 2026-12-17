"""841 immutable cohort source references and flattened process packets; no Y."""
import numpy as np
from .a1_input840 import ROOT
from .options_lineage841 import opaque
from .options_native841 import H


def references(tag, h, s, index, v, lj, lineage):
    keys, rows = np.empty(len(s), dtype='U32'), np.empty(len(s), int)
    for t, day in enumerate(s):
        year, month = str(day)[:7].split('-')
        keys[t] = f'{tag}_{year}Q{(int(month)-1)//3+1}_{h}'
    for key in np.unique(keys):
        at = np.flatnonzero(keys == key)
        record = lineage['records'][key]['civil_native']
        if opaque(ROOT/record['path']) != record['sha256']:
            raise ValueError('841_TEACHER_SOURCE_CHANGED')
        with np.load(ROOT/record['path'], allow_pickle=False) as data:
            axis = data['s']; r = axis.searchsorted(s[at])
            if (r >= len(axis)).any() or not (axis[r] == s[at]).all() or not (v[at, 2] <= data['end']).all():
                raise ValueError('841_TEACHER_QUARTER_OR_ORIGIN')
            np.testing.assert_array_equal(data['v'][r, index[at]], v[at, H.index(h)])
            np.testing.assert_array_equal(data['L_J'][r, index[at]], lj[at])
            if int(data['h']) != h or str(data['tag']) != tag or str(data['block']) != key.split('_')[1]:
                raise ValueError('841_TEACHER_BRANCH_H')
        rows[at] = r
    return keys, rows


def flatten(spec):
    out = {}
    for name, value in spec.items():
        if name == 'geometry':
            out.update({'geometry_'+k: v for k, v in value.items()})
        else:
            out[name] = value
    return out


def transforms(spec, source):
    from .options_geometry841 import transform
    n = len(source['known'])
    cc, level, u = np.full((n, 4), np.nan), np.full((n, 15), np.nan), np.full(n, np.nan)
    if 'geometry' in spec:
        take = np.flatnonzero(source['known'])
        a, b, d = transform(spec['geometry'], source['coordinates'][take], source['c'][take])
        cc[take], u[take] = a, d
        if b.shape[1] == 15: level[take] = b
    return cc, level, u
