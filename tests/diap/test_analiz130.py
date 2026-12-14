"""Only generated, immutable trade examples."""
import sys
from pathlib import Path
import pandas as pd
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'docs/plany/diap/krugi'))
from analiz130_semantics import direct,split,effects,LABELS
from analiz130_author import judge,EXPECTED


KEY = ('X',pd.Timestamp('2016-01-05'))


def one(kind=None):
    records = {KEY:(kind,KEY[1]+pd.Timedelta(hours=13 if kind=='d' else 18),1.,0.,.9,1)} if kind else {}
    sig = {KEY:14} if kind=='d' else {}
    return dict(records=records,signals=sig,purchases=set(sig),sold={},held={'X':set()})


@pytest.mark.parametrize('bad',['held','sold','signal','sold_after'])
def test_blocks(bad):
    a,b = one('d'),one()
    if bad=='held':
        b['held']['X'].add(14)
    if bad=='signal':
        b['signals'][KEY] = 14
    if bad.startswith('sold'):
        b['sold'][KEY] = 15 if bad=='sold_after' else 14
    assert direct(a,b)==({KEY} if bad=='sold_after' else set())


def test_displacement():
    a,b = one('d'),one('e')
    assert direct(a,b)=={KEY} and not direct(b,a)
    assert split(a['records'],b['records'],{KEY})=={'d/e/direct':[1,1.,1.,0.,0.,.9,.9,1,1]}
    assert 'd/e/other' in split(a['records'],b['records'],set())


def test_nested():
    k = 'S6-2'
    data = {n:one() for n in EXPECTED}
    data[k] = data['DISCOUNT-S6'] = one('d')
    data['REF118-S6'] = one('e')
    result = effects(k,data)
    assert set(result['support'])=={'SELF','MAJ-S6/a','MAJ-S6/b','DISCOUNT-S6/b','REF118-S6/a'}
    assert result['support']['REF118-S6/a']==[['X','2016-01-05']]
    assert not result['support']['MAJ-S6/b']


@pytest.mark.parametrize('k',list(LABELS))
def test_directional_coverage(k):
    data = {n:one('d') for n in EXPECTED}
    m = {n:dict(primary_screen={'years':True},prosadka_pct=-1.,dolya_pribylnyh_dnej_pct=55.) for n in data}
    b = {n:dict(X=1.,K=1.,sync_dd=0.,tr=1) for n in data}
    e = dict(support={'a':[[str(i%5),str(pd.Timestamp(year,1,i+1).date())]
                            for year in (2018,2019) for i in range(20)]})
    assert judge(k,b,e,m,data)['status']=='FAIL'
    e['support']['b'] = e['support']['a'][:-1]
    result = judge(k,b,e,m,data)
    assert result['status']=='INCONCLUSIVE' and not result['eligible']
