from y2 import weight,prepare
import numpy as np
from test_s3_126 import tape
from test_stats70 import fixture
from yscore import numerical
from ycheck import quantity,classify


def test_recover():
    g = tape(1404)
    start = 9*144
    g['right'][:start] = False
    g['k'] = g['right'].copy()
    g['month'][start:] = 50
    models,_ = prepare(2,None,g)
    assert set(models)==set('ABCHGJF')|{'K0','K1'}
    g['c'][start+2:start+7,0] = [99,98,97,96,101]
    g['div'][start+4,0] = 4.
    no_credit = dict(g,div=g['div']*0)
    a = weight(2,'A',g,(1,1))[1]
    b = weight(2,'A',no_credit,(1,1))[1]
    np.testing.assert_array_equal(a[:start+5],b[:start+5])
    assert not np.array_equal(a,b)


def test_same_names():
    f,b = fixture()
    b['A'] = b['K1']
    rec = numerical(f,b,'ABC',True)['A']
    assert 'K1_size_h1' in rec['fail']
    c = dict(P=b['A']['main'].P)
    x = quantity(rec,c,c,True)
    rec.update(u6=dict(blocked=[]))
    x['u6'] = rec['u6']
    for h in ('h1','h2'):
        x['fail'].extend([f'entry_{h}',f'exit_{h}'])
        x['insufficient'].append('K1_coverage_'+h)
    params = {k:v if v is not None else -np.inf for k,v in x['bootstrap'].items()}
    assert classify(x,params)=='INSUFFICIENT'
