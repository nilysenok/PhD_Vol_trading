import numpy as np
from book import Scenario
from series04.test_holds import example
from series07.at_open import mixed
from . import rules347 as fixed
from .verify_fixed import verify347


def packed(p,rules):
    sig={}
    for k,r in rules.items():
        sig[k+'entry']=p.entries[k][p.first:]
        for f in ('reference','scale','shock','signal','accept','weight','anchor','target'):
            sig[k+f]=np.broadcast_to(getattr(r,f),r.signal.shape)[p.first:]
    return sig


def fixed_case():
    p,_=example()
    p.split=10
    for z in [24,45]:
        p.close[:120,:,z]+=np.linspace(-.2,.2,120)[:,None]
        p.close[120:,:,z]=96
        p.open[120:,:,z+1:z+3]=96
    p.close[120:,0,42]=101
    p.close[120:,1,42]=99
    return p


def test_window_release_guard_and_regular_calendar():
    p=fixed_case()
    p.close[120,2,42]=101
    p.present[120,2,41]=False
    p.close[120,2,41]=np.nan
    p.open[120,0,25]=97
    r=fixed.rules(p)
    verify347(p,packed(p,r))
    assert np.flatnonzero(r['A'].signal[:,0]).tolist()==[120,129]
    assert np.flatnonzero(r['X'].signal[:,0]).tolist()==[120,125,130]
    assert np.flatnonzero(r['B'].signal[120]).tolist()==[0]
    assert np.flatnonzero(r['C'].signal[120]).tolist()==[1]
    assert r['W'].signal[120,0] and not r['H'].signal[120,0]
    for delay in (0,1):
        b=mixed(p,r,Scenario(delay=delay),fixed.GROUPS)
        assert b['A'][0]['status']==('guard' if not delay else 'carry')
        assert b['B'][0]['buy']==46+delay and b['C'][0]['release']==8
        assert np.array_equal(b['A']['q'],b['T']['q'])
        assert b['B'][0]['sell']==440 and b['U'][0]['sell']==224
    p.close[120,:,25:]=90
    p.close[121:]=94
    new=fixed.rules(p)
    assert np.array_equal(new['A'].signal[120],r['A'].signal[120])
