"""Only generated campaigns. No input files or trading paths."""
import json
from pathlib import Path
import sys
import pandas as pd
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'docs/plany/diap/krugi'))
from revision_counter_slices import reduce,PAIRS


def panel():
    out = {k:[] for k in 'USVCO'}
    for i in range(12):
        # Best trade remains open. Two losers, only one ever above zero.
        for j,(day,last,best) in enumerate([
            ('2015-03-10',None,None),('2017-01-03',0.,.1),
            ('2019-09-10',-.1,.01),('2020-06-08',-.2,0.)]):
            row = dict(i=i,t='A',entry=day+'T10:00:00')
            out['U'].append(dict(row,rank=j+1,top1=int(not j),top5=int(not j),top10=int(not j)))
            out['O'].append(dict(row,shift=j*.001,n=None if not j else 5,
                                 at=None if not j else day+'T11:00:00',
                                 last=last,best=best,gain=None if not j else best-last))
        for p in (1,5,10):
            out['S'].append(dict(i=i,p=p,n=4,removed=1,open=1,open_removed=1,
                                 top=.4,k=-.3,positive=.4,share=1.))
        for period in ['R']+list(map(str,range(2015,2022))):
            u = {'R':7,'2015':1,'2017':2,'2019':2,'2020':2}.get(period,0)
            net = {'R':.1,'2015':.4,'2019':-.1,'2020':-.2}.get(period,0.)
            out['C'].append(dict(i=i,period=period,net=net,gross=net+.0005*u,
                                 rf=0.,u=u,fee=.0005*u,xs=net,limit=.0005+net/u if u else None))
    for a,b in PAIRS:
        for p in (1,5,10):
            for k in (['same','only_a','only_b','exit']+(
                    ['entry_'+x+'_'+y for x in ('day','night') for y in ('day','night')]
                    if (a,b)==(10,11) else ['entry'])):
                flag = int(k=='same')
                out['V'].append(dict(a=a,b=b,p=p,kind=k,n=4*flag,net_a=.1*flag,net_b=.1*flag,
                                     k_a=-.3*flag,k_b=-.3*flag,out_a=0,out_b=0,both=flag))
    out['W'] = [dict(a=a,b=b,side=s,state=k,n=0,net=0.,k5=0.) for a,b in PAIRS[:2]
                for s in ('a','b') for k in ('blocked','none','other')]
    return {k:pd.DataFrame(v) for k,v in out.items()}


def test_complete():
    report = reduce(panel())
    assert len(report)==12 and json.loads(json.dumps(report,allow_nan=False))==report
    x = report['0']['O']
    assert x['R']['closed']['share']==.5
    assert x['R']['closed']['gain']==pytest.approx(.41)
    assert x['R']['closed']['best_positive_when_negative']==1
    assert x['R1']['closed']['share'] is None
    assert x['R1']['open']==1 and x['R1']['shift_all']['n']==2
    assert x['R2']['signs']['negative']['negative']==2
    assert x['R1']['signs']['zero']['n']==1
    assert x['R2']['signs']['zero']['shift']['mean'] is None
    assert report['10']['V']['11']['groups']['1']['entry_night_day']['n']==0


def test_unavailable():
    t = panel()
    v = t['V']
    t['V'] = v.loc[v.a!=4]
    assert reduce(t)['4']['V']['0']==dict(status='unavailable',groups=None)
    t['V'].attrs['pairs'] = {f'{a}/{b}':'available' for a,b in PAIRS}
    with pytest.raises(ValueError):
        reduce(t)


@pytest.mark.parametrize('k,c,bad',[
    ('S','removed',2),('S','open_removed',0),('S','share',.5),('U','top1',0),
    ('U','rank',2),('U','entry','2015-02-02T10:00:00'),('C','fee',1.),('C','limit',None),
    ('V','net_b',.3),('V','out_a',1),('W','k5',-.1),('O','n',1),('O','shift',float('inf'))])
def test_resealed_change(k,c,bad):
    t = panel()
    t[k].loc[0,c] = bad
    with pytest.raises(ValueError):
        reduce(t)


@pytest.mark.parametrize('key',list('USVWCO'))
def test_missing(key):
    t = panel()
    t[key] = t[key].iloc[1:]
    with pytest.raises(ValueError):
        reduce(t)


def test_wrong_oracle():
    t = panel()
    t['O'].loc[1,'gain'] = .05
    with pytest.raises(ValueError):
        reduce(t)
