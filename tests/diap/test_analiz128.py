"""Only generated C128 direct contrasts. No market imports."""
from collections import defaultdict
from pathlib import Path
import sys
import pytest
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'docs/plany/diap/krugi'))
from analiz128_author import judge,run
from analiz128_semantics import LABELS,direct,daytime,split,effects

D = pd.Timestamp('2016-01-05')
P = 'A',D
TRADE = 'd',D+pd.Timedelta(hours=12),.1,0.,.09,1


def side():
    return dict(records={},free={},warnings={},edges=defaultdict(dict),day={P:(3,False)},held={'A':set()},sold={})


@pytest.mark.parametrize('k',list(LABELS))
def test_veto(k):
    names = [k,*LABELS[k]]
    b = {n:dict(tr=1,X=2.,K=2.,sync_dd=-.3) for n in names}
    b[k].update(X=3.,K=3.)
    m = {n:dict(primary_screen=dict(test=True),prosadka_pct=-2.,dolya_pribylnyh_dnej_pct=58.) for n in names}
    m[k].update(prosadka_pct=-1.,dolya_pribylnyh_dnej_pct=60.)
    group = [[str(i%5),f'{y}-01-{i+1:02d}'] for y in (2016,2020) for i in range(20)]
    e = dict(support={j:group.copy() for j in LABELS[k]})
    data = {k:dict(records={P:('d',D,.1,.1,.1,0)})}
    def result():
        return judge(k,b,e,m,data)
    assert result()['eligible']
    for name in LABELS[k]:
        for field in ('X','K'):
            b[name][field] = b[k][field]-1e-12
            assert result()['status']=='FAIL'
            b[name][field] = 2.
        e['support'][name].pop()
        assert result()['status']=='INCONCLUSIVE'
        e['support'][name].append(group[-1])
    if k=='S6-1':
        data[k]['records'][P] = TRADE
    else:
        m[k]['dolya_pribylnyh_dnej_pct'] = 58.
    assert result()['status']=='FAIL'


def test_common_loss_and_same_opponent():
    a,b = side(),side()
    a['records'][P] = TRADE
    a['free'][P],b['free'][P] = 'selected','loss'
    a['warnings'][P] = D
    assert not direct('S5-1','LOSS-S5',a,b)
    b['warnings'][P] = D
    assert direct('S5-1','LOSS-S5',a,b)=={P}
    b['free'][P] = 'conflict'
    a['edges'][P]['B'] = 'A'
    b['edges'][P]['C'] = 'C'
    assert not direct('S5-2','NEUTRAL-S5',a,b)
    b['edges'][P]['B'] = 'B'
    assert direct('S5-2','NEUTRAL-S5',a,b)=={P}


def test_clock_and_replacement():
    a,b = side(),side()
    a['records'][P] = TRADE
    b['records'][P] = ('e',D+pd.Timedelta(hours=18),.2,.2,.19,0)
    assert daytime(a,b,'BROAD-S6')==({P},set())
    assert split(a['records'],b['records'],{P})['d/e/diff']==[1,.1,.2,0.,.2,.09,.19,1,0]
    b['records'][P] = ('d',D,*TRADE[2:])
    assert daytime(a,b,'BROAD-S6')==({P},{P})
    b['sold'][P] = 3
    assert daytime(a,b,'BROAD-S6')==(set(),set())
    b['sold'][P] = 4
    assert daytime(a,b,'BROAD-S6')==({P},{P})


def test_empty():
    d = {j:side() for j in ['S6-1',*LABELS['S6-1']]}
    assert not any(effects('S6-1',d)['support'].values())


def test_error_and_immutable(tmp_path):
    import json
    root = tmp_path/'saved'
    with pytest.raises(FileNotFoundError):
        run(root,tmp_path/'missing')
    with pytest.raises(FileExistsError):
        run(root,tmp_path/'missing')
    assert [json.loads(x)['status'] for x in (root/'journal.jsonl').read_text().splitlines()]==['START','ERROR']
