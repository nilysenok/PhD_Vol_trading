"""Synthetic only. Neither import nor fixture opens project data."""
import math
from decimal import Decimal, localcontext
from fractions import Fraction as Q
from unittest.mock import patch
import pytest
from numeric import I, compare_cost, gain, loss, log_ratio
from model import levels, issue, continuous, choose, validate_fallback, METHODS
from metrics import weights, contrast, score, checks
from status import menu_status, block_status, branch_status
from io16 import issue_inputs, keys
from causality import compare_repeated, physical


def row(ticker='T00', day='2016-01-04', y=3.):
    r = dict(branch='E2016', block='2016', h='22', ticker=ticker, date=day,
             tp='2016-02-04', y=y, status='ok', num='1', den='17', W=1., R=2.)
    r.update({'mu_' + m: (1. if m == 'W' else 2.) for m in METHODS})
    r.update({'active' + m: 1 for m in METHODS})
    return r


def test_exact_interpolation():
    e = (1., 2., 4.)
    m = levels(e)
    assert m['M1'] == (1., 2., 4., 1.75, 2.5, 3.25)
    assert m['M2'][6:] == tuple(float(1 / ((1-Q(j,4))/Q(1)+Q(j,4)/Q(4))) for j in (1,2,3))


def test_all_equal():
    d = issue((2., 2., 2.), dict.fromkeys(METHODS, 5.))
    assert all(f == 2. for c, f in d.values())
    assert d['M2','W'][0] == '5'


def test_two_equal_and_clones():
    e = (1., 1., 4.)
    j, f = choose(1., levels(e)['M2'])
    assert (j, f) == (0, 1.)
    assert choose(2., (1., 2., 4.))[1] == choose(2., (1., 1., 2., 2., 4.))[1]


def test_neighbors():
    a, b = 1., math.nextafter(1., math.inf)
    assert choose(a, (a,b))[1] == a
    assert choose(b, (a,b))[1] == b
    for x in levels((a,a,b))['M2']:
        assert a <= x <= b


def test_exact_half_even():
    a, b = 1., math.nextafter(1., math.inf)
    assert levels((a,a,b))['M1'][4] == 1.
    a, b = b, math.nextafter(b, math.inf)
    assert levels((a,a,b))['M1'][4] == b


def test_zero_mu():
    assert choose(0., (4.,2.,1.)) == (2,1.)
    assert continuous(0., (1.,2.,4.)) == ('LOW',1.)


def test_ci_boundaries():
    assert continuous(1.,(1.,2.,4.)) == ('MID',1.)
    assert continuous(4.,(1.,2.,4.)) == ('MID',4.)
    assert continuous(5.,(1.,2.,4.)) == ('HIGH',4.)
    assert continuous(0.,(1.,2.,4.)) == ('LOW',1.)
    assert max(5.,1.) != continuous(5.,(1.,2.,4.))[1]


def test_global_fallback():
    d = issue((1.,2.,4.), dict.fromkeys(METHODS,2.), False)
    assert all(f == 2. for c,f in d.values())
    assert d['CI','H'][0] == 'RETURN'


def test_partial_fallback():
    mu = dict.fromkeys(METHODS,3.)
    c = dict(active=1, **{'active'+m: int(m not in 'RAH') for m in METHODS})
    assert validate_fallback((1.,2.,4.),mu,c)
    d = issue((1.,2.,4.),mu)
    for menu in ('M0','M1','M2','CI'):
        assert d[menu,'R'] == d[menu,'W']


def test_invalid_inputs_stop():
    for e in ((0.,1.,2.),(float('nan'),1.,2.),(1.,2.,float('inf'))):
        with pytest.raises(ValueError):
            levels(e)
    for m in (-1.,float('nan'),float('inf')):
        with pytest.raises(ValueError):
            choose(m,(1.,2.,3.))


def test_power_two_scale():
    e = (0.25,1.,4.)
    mu = dict(zip(METHODS,(0.,0.4,1.2,3.,8.)))
    base = issue(e,mu)
    for exponent in (-200,-2,3,200):
        fac = 2.**exponent
        scaled = issue(tuple(x*fac for x in e),{k:v*fac for k,v in mu.items()})
        for k,(code,f) in base.items():
            assert scaled[k] == (code,f*fac)
        z = gain(1.7*fac,fac,2.*fac)
        b = gain(1.7,1.,2.)
        assert z.lo <= b.mid() <= z.hi


def test_intervals_reference():
    with localcontext() as c:
        c.prec = 120
        exact = (Decimal(3)/7).ln()
    v = log_ratio(Q(3),Q(7),80)
    assert v.lo < exact < v.hi
    assert compare_cost(2.,1.,2.) > 0
    assert compare_cost(1.,1.,2.) < 0


def test_no_epsilon():
    f = math.nextafter(1.,math.inf)
    assert compare_cost(1.,1.,f) < 0
    assert compare_cost(f,1.,f) > 0
    assert gain(1.,1.,1.).sign() == 0
    with pytest.raises(ArithmeticError):
        I(Decimal('-1e-100'), Decimal('1e-100')).sign()


def test_envelope_and_menu_inclusion():
    for e in ((1e-200,1.,1e200),(1.,2.,3.),(2.,2.,1.)):
        m = levels(e)
        assert all(min(e) <= x <= max(e) for x in m['M2'])
        assert m['M2'][:6] == m['M1'] and m['M1'][:3] == m['M0']


def test_weights_and_missing_name():
    rows = [row('T%02d'%j) for j in range(17)]
    assert len(weights(rows)) == 17
    assert weights(rows[:-1]) is None
    assert weights([dict(r,status='zero') for r in rows]) is None
    rows[0]['den'] = '18'
    with pytest.raises(ValueError):
        weights(rows)


def test_decomposition_and_covariance():
    rows = [row('T%02d'%j,y=1.+j/4) for j in range(17)]
    c,n,d,e,*_ = contrast(rows,'R','W','R')
    assert c['J'].sign() == 0
    assert c['changed_rows'] == 17 and c['eligible_names'] == 17
    assert (c['D']-c['P']).lo <= 0 <= (c['D']-c['P']).hi
    s = score(rows,'R','R')
    v = s['day'] + s['within']
    assert v.lo <= s['qlike'].mid() <= v.hi


def test_eligible_unchanged():
    rows = [dict(row('T%02d'%j),R=1.) for j in range(17)]
    c,*_ = contrast(rows,'R','W','R')
    assert c['eligible_rows'] == 17 and c['changed_rows'] == 0
    assert c['eligible_names'] == 0 and c['eligible_gain'].sign() == 0


def test_status_precedence():
    x=dict(available=True,eligible_rows=1,eligible_names=17,old_positive=True,
           D_positive=True,J_positive=True,eligible_positive=True,
           mse_mu_positive=True,within_positive=True,names_ge9=True)
    assert menu_status(x,True)[0] == 'pass'
    assert menu_status(dict(x,old_positive=False),False) == ('fail','no_old_gain')
    assert menu_status(dict(x,eligible_names=8),True)[0] == 'insufficient_support'
    assert menu_status(dict(x,eligible_rows=0),True)[0] == 'unavailable'
    assert block_status(['pass','fail','pass']) == 'fail'
    assert branch_status('pass',['pass']*2+['fail']*2,3) == 'fail'
    assert branch_status('pass',['pass']*2+['unavailable']*2,3) == 'unavailable'


def fixtures():
    fs,ms,cs=[],[],[]
    for j in range(2):
        r = row(day='2015-01-0'+str(j+5))
        k = {c:r[c] for c in ('branch','block','h','ticker','date')}
        k['block']='2015Q1'
        e=(1.,2.,4.); mu=dict.fromkeys(METHODS,1.)
        dec=issue(e,mu)
        fs.append(dict(k,E5=1.,E22=2.,E63=4.,**{m:dec['M0',m][1] for m in METHODS}))
        ms.append(dict(k,**mu))
        cs.append(dict(k,active='1',reason='ok',g='1',
                       **{'active'+m:'1' for m in METHODS},
                       **{m:dec['M0',m][0] for m in METHODS}))
    return fs,ms,cs


def test_physical_suffix_and_label_absence():
    f,m,c=fixtures()
    with patch('builtins.open',side_effect=AssertionError('no files')):
        out,masks=issue_inputs(f,m,c)
        audit=physical(f,m,c,out)
        assert all(x['exact'] for x in audit)
        # Labels have no parameter or global lookup in the action path.
        labels=[{'y': float('nan')}]
        labels.clear()
        assert issue_inputs(f,m,c)[0] == out


def test_two_branches_and_exact_keys():
    f,m,c=fixtures(); out,mask=issue_inputs(f,m,c)
    f2=[dict(r,branch='E2018') for r in f]
    m2=[dict(r,branch='E2018') for r in m]
    c2=[dict(r,branch='E2018') for r in c]
    out2,mask2=issue_inputs(f2,m2,c2)
    assert compare_repeated(out+out2,mask+mask2) == len(f)
    with pytest.raises(ValueError):
        keys(f+f)
    with pytest.raises(ValueError):
        issue_inputs(f,list(reversed(m)),c)

