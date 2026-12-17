"""Invented-only841 producer contracts; never opens model/source artifacts."""
from decimal import Decimal
from fractions import Fraction
from types import SimpleNamespace
import argparse
import math
import numpy as np
from models_v2.gl3v.gibrid import options_geometry841 as g, options_problem841 as p
from models_v2.gl3v.gibrid.options_basis841 import basis, roughness
from models_v2.gl3v.gibrid.options_source841 import Cache


def check():
    rng = np.random.default_rng(841)
    x, ratio = g.quote_coordinates(Decimal('17.3'), Decimal('19.1'))
    xx, rr = g.quote_coordinates(Decimal('1730'), Decimal('1910'))
    assert ratio == rr and abs(x[1]-xx[1]) < 1e-14
    np.testing.assert_array_equal(g.exact_left_knots(np.arange(4.), [Fraction(1), Fraction(1), Fraction(1), Fraction(3)]), [0, 1, 3, 3])
    k = np.array([-2., -.5, .3, 2.])
    jb = roughness(k)
    assert np.array_equal(jb, jb.T) and np.linalg.eigvalsh(jb).min() >= -1e-14
    for end in (k[0], k[-1]):
        np.testing.assert_allclose(basis(np.array([end-1e-8]), k, 1), basis(np.array([end+1e-8]), k, 1), atol=1e-7)
    n, m = 100, 9
    days = np.arange(np.datetime64('2015-01-01'), np.datetime64('2015-01-01')+n)
    s = np.repeat(days, m); index = np.tile(np.arange(m), n)
    v = s[:, None]+np.array([1, 5, 22]).astype('timedelta64[D]')
    coordinates = np.repeat(rng.normal(size=(n, 2)), m, axis=0)
    c = np.repeat(rng.normal(size=(n, 4)), m, axis=0)
    z = rng.normal(size=(n*m, 3))
    kwargs = dict(s=s, v=v, index=index, z=z, path=np.ones(n*m, bool), known=np.ones(n*m, bool),
        source_date=s.copy(), exact_ratio=np.repeat(np.arange(n).astype(str), m), coordinates=coordinates,
        calendar=c, cut=np.datetime64('2016-01-01'))
    spec = p.prepare(**kwargs)
    assert str(spec['policy']) == 'FULL' and tuple(spec['rank']) == (15, 1)
    geom = spec['geometry']
    for key in ('G', 'JB', 'M'): assert np.array_equal(geom[key], geom[key].T)
    assert all(Fraction(a, b) == Fraction(100, 1700) for a, b in zip(map(int, geom['weight_num']), map(int, geom['weight_den'])))
    known, path, ready = np.ones(30, bool), np.ones((30, 17), bool), np.ones((30, 17), bool)
    support = p.query_support(spec, np.ones(30), known, path, ready, np.zeros((30, 17, 3)), np.ones((30, 17)))
    assert bool(support['potential'])
    assert not p.query_support(spec, np.zeros(30), known, path, ready, np.zeros((30, 17, 3)), np.ones((30, 17)))['potential']
    collinear = dict(kwargs, coordinates=coordinates.copy())
    collinear['coordinates'][:, 1] = 2*c[:, 0]-1
    assert str(p.prepare(**collinear)['policy']) == 'A_ONLY'
    cold = dict(kwargs, path=index < 8)
    assert str(p.prepare(**cold)['policy']) == 'COLD_LJ'
    tied = dict(kwargs, coordinates=np.column_stack((np.zeros(n*m), coordinates[:, 1])))
    assert str(p.prepare(**tied)['policy']) == 'A_ONLY'
    try:
        p.prepare(**dict(kwargs, cut=np.datetime64('2015-01-15')))
    except ValueError as exc: assert 'MATURITY' in str(exc)
    else: raise AssertionError('immaturity accepted')
    # Provider mock tests cache and as-issued version invariance, no API load.
    class Provider:
        calls = 0
        def pair(self, day):
            self.calls += 1
            row = SimpleNamespace(observation_date=day.replace(day=1), eligibility_reason='OK', raw_close_sha256='0'*64)
            return SimpleNamespace(clock_kind='CANONICAL_DATED_REPLAY_ASSUMPTION', first_print_certified=False,
                status=SimpleNamespace(value='PAIR_SAME_OBSERVATION'), window_coverage='FULL', VIX=row, VIX3M=row,
                values=SimpleNamespace(observation_date=day.replace(day=1), VIX=Decimal('17.3'), VIX3M=Decimal('19.1')),
                snapshot_versions=(('VIX', 'a'), ('VIX3M', 'b')))
    provider = Provider(); cache = Cache(provider)
    values = cache.table(np.array(['2015-01-05', '2015-01-05'], dtype='datetime64[D]'))
    assert provider.calls == 1 and values['known'].all() and len(values['snapshot_versions']) == 2
    print('PASS 841 invented geometry/rational CDF/symmetric original M/ranks/policy/source cache; actual readers 0')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--check', action='store_true', required=True)
    parser.parse_args(); check()
