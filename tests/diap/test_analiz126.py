"""Generated economic vetoes and paired support after publication."""
from pathlib import Path
import sys
import pytest
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'docs/plany/diap/krugi'))
from analiz126_author import judge,labels,effects,run
from analiz126_rights import synchronous
from retro_books import drawdowns


def fixture(k):
    names = [k,*labels(k)]
    b = {n:dict(tr=1,X=2.,K=2.,sync_dd=-.3) for n in names}
    b[k].update(X=3.,K=3.)
    n = [20,5,20,5]
    e = dict(new=[25,1.,.1,.2,.1,.9],n1=n.copy(),n2=n.copy(),n3={j:n.copy() for j in names[3:]})
    return b,e,{k:dict(primary_screen=dict(test=True))}


@pytest.mark.parametrize('k',['S5-1','S6-2','S6-3'])
def test_all_paths_veto(k):
    b,e,m = fixture(k)
    assert judge(k,b,e,m)['eligible']
    for name in labels(k):
        for field in ('X','K'):
            b[name][field] = b[k][field]-1e-12
            assert judge(k,b,e,m)['status']=='FAIL'
            b[name][field] = 2.
    for group in [e['n1'],e['n2'],*e['n3'].values()]:
        for i in range(4):
            group[i] -= 1
            assert judge(k,b,e,m)['status']=='INCONCLUSIVE'
            group[i] += 1
    e['new'][5] = 0.
    assert not judge(k,b,e,m)['eligible']


def test_signed_sync_components():
    frame = pd.DataFrame([[0.,0.,0.,0.],[-1.,0.,0.,0.],[.2,-1.,-1.,-1.],[-1.,0.,0.,0.]],
                         index=pd.date_range('2015-03-10',periods=4,name='den'),columns=list('ABCD'))
    days = frame.rename_axis(columns='ticker').stack().rename('net').reset_index()
    assert synchronous(days,dict(drawdowns=drawdowns(frame)))==pytest.approx([.2,-3.])
    k = 'S6-3'
    b,e,m = fixture(k)
    b[k]['sync_dd'] -= 3e-12
    assert judge(k,b,e,m)['status']=='FAIL'


def test_support_excludes_blocked_signal():
    k = 'S5-1'
    ref,matched,old,price = labels(k)
    from types import SimpleNamespace
    d = pd.Timestamp('2016-01-04')
    a,c = ('A',d),('C',d)
    t = ('extra',d-pd.Timedelta(days=3),())
    signals = {k:{a:t,c:t},matched:{a:t,c:t},ref:{},old:{c:t},price:{a:t}}
    r = SimpleNamespace(net=.1,rest=0.)
    records = {k:{a:r},matched:{c:r},ref:{},old:{c:r},price:{}}
    e = effects(k,{k:[1]},signals,records)
    assert e['n2']==[0]*4
    assert e['n3'][old]==[1,1,0,0]
    assert e['n3'][price]==[0]*4
    assert set(e['split'][matched])=={'a/extra/yes','b/extra/yes'}


def test_failure_journal(tmp_path):
    import json
    root = tmp_path/'saved'
    with pytest.raises(FileNotFoundError):
        run(root,tmp_path/'missing')
    with pytest.raises(FileExistsError):
        run(root,tmp_path/'missing')
    assert [json.loads(x)['status'] for x in (root/'journal.jsonl').read_text().splitlines()]==['START','ERROR']
