"""Synthetic C125 distinct economic opportunities versus occupied controls."""
import sys
from pathlib import Path
import pandas as pd
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'docs/plany/diap/krugi'))
from analiz125_author import effects, judge, run


def test_disjoint_partition():
    def pair(i):
        return ('T',pd.Timestamp('2018-12-29')+pd.Timedelta(days=i))
    def frame(indices):
        return pd.DataFrame({'net':[float(i) for i in indices]},
                            index=pd.MultiIndex.from_tuples([pair(i) for i in indices]))
    a,r,m = 'S5-1','REF118-S5','RECLAIM-S5'
    sets = {a:[1,2],r:[3],m:[1,2,3,4]}
    rows = {k:frame(v) for k,v in sets.items()}
    signals = {k:set(v.index) for k,v in rows.items()}
    signals[r].add(pair(2))
    signals[a].add(pair(4))
    result = effects(a,signals,rows)
    for n,label in enumerate(['raw_new','blocked_ref','direct','indirect'],1):
        assert result[label]==1
        assert result[label+'_net']==n
    assert result['n3']==[2,1,0,0]
    assert result['n4']==[1,1,0,0]
    assert result['n2']==[0,0,2,1]


@pytest.mark.parametrize('which',['n1','n2','n3','n4'])
def test_nonselection_of_raw_only_diagnostic(which):
    book = {'S6-3':dict(tr=101,X=1.,K=.9),'OPENFLOW-S6':dict(tr=150,X=.1,K=.01)}
    e = {'n'+str(i):[20,5,20,5] for i in range(1,5)}
    e[which][2]=19
    metrics = {'S6-3':dict(prosadka_pct=-2.,primary_screen={'test':True}),
               'OPENFLOW-S6':dict(prosadka_pct=-3.)}
    result = judge('S6-3',book,e,metrics)
    assert result['eligible']==(which=='n4')
    metrics['S6-3']['prosadka_pct']=-3.
    assert not judge('S6-3',book,e,metrics)['eligible']


def test_failure_journal(tmp_path):
    import json
    target = tmp_path/'log'
    with pytest.raises(FileNotFoundError):
        run(target,tmp_path/'missing')
    events = (target/'journal.jsonl').read_text()
    assert [json.loads(v)['status'] for v in events.splitlines()]==['START','ERROR']
    with pytest.raises(FileExistsError):
        run(target,tmp_path/'missing')
    assert (target/'journal.jsonl').read_text()==events
