"""Recompute conjunctive decisions and signed contributions from exported rows."""
import sys
import json
from hashlib import sha256
from pathlib import Path
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def audit(wave):
    path=HERE/f'results{wave}'
    receipt=json.loads((path/'RECEIPT.json').read_text())
    for name,digest in receipt['outputs'].items():
        assert sha(path/name)==digest,name
    intent=json.loads((path/'INTENT.json').read_text())
    for name,digest in intent['code'].items():
        assert sha(HERE/name)==digest,name
    old=HERE.parent/'series_844_883/results' if wave==1 else HERE/f'results{wave-1}'
    assert sha(old/'RECEIPT.json')==intent['prior']
    count=json.loads((old/'RECEIPT.json').read_text())['counter_after']
    assert count==receipt['counter_before']==intent['before']
    locks=json.loads((path/'LOCK.json').read_text())
    order=[]
    for line in (path/'EXPOSURE.jsonl').read_text().splitlines():
        r=json.loads(line)
        key=r.pop('key')
        order.append(key)
        count+=50+(32 if wave==1 and 'Q' not in key else 0)
        assert count==r.pop('count') and r==locks[key] and len(r['forecasts'])==50
    assert len(set(order))==len(order)==len(locks)==54
    assert receipt['counter_after']==count
    def read(name):
        return pd.read_csv(path/(name+'.csv'),float_precision='round_trip')
    k=['round','branch','h']
    l,d,t,g=map(read,['ledger','diagnostics','tasks','decision'])
    assert (len(l),len(d),len(t),len(g))==(2700,300,5100,300)
    start=884+50*(wave-1)
    assert set(l['round'])==set(range(start,start+50))
    assert not l.duplicated(k+['block']).any() and not t.duplicated(k+['ticker']).any()
    assert (t.groupby(k).size()==17).all()
    def close(x,y):
        np.testing.assert_allclose(x,y,atol=2e-12,rtol=0)
    outer=~l.block.str.contains('Q')
    base=pd.read_csv(HERE.parent/'deep_842/data_polish2/ledger.csv',float_precision='round_trip')
    joint=['branch','block','h']
    controls=base[base.rule!='B'].groupby(joint).loss.min()
    ref=base[base.rule.isin(['XP','L_J'])].groupby(joint)[['rmse','mae']].min()
    ix=pd.MultiIndex.from_frame(l[joint])
    close(l.loss-controls.reindex(ix).to_numpy(),l.gap)
    for name,col in [('XP','vs_xp'),('L_J','delta')]:
        close(l.loss-base[base.rule==name].set_index(joint).loss.reindex(ix).to_numpy(),l[col])
    win=((l.loss+1e-12<controls.reindex(ix).to_numpy())&(l.active>=9)
         &(l.mae<=ref.mae.reindex(ix).to_numpy())&(l.rmse<=ref.rmse.reindex(ix).to_numpy()))
    close(l.win,win.astype(int))
    z=l[outer].set_index(k).sort_index()
    res=d.set_index(k).sort_index()
    close(z.delta,res.delta)
    close(t.groupby(k).delta.mean(),z.delta)
    close(t.assign(v=t.gap < -1e-12).groupby(k).v.sum(),res.breadth)
    close(res.delta,res.low+res.middle+res['tail'])
    close(res.delta,res.level+res.profile)
    assert (z.false_mass<=z.change_mass+1e-12).all() and (z.false_cost>=0).all()
    wins=l[~outer].groupby(k).win.agg(['sum','size'])
    verdict=g.set_index(k).sort_index()
    close(wins['sum'],verdict.quarters)
    close(wins['size'],verdict.total)
    reconstructed=((wins['sum']>=wins['size']*.75)&(res.breadth>=9)&(z.win==1))
    close(reconstructed.astype(int),verdict.passed)
    assert reconstructed.sum()==receipt['passed']
    assert sorted(reconstructed.groupby(level=0).sum().loc[lambda a:a==6].index)==receipt['eligible']
    assert len({tuple(v['forecasts'][str(i)] for v in locks.values())
                for i in range(start,start+50)})==receipt['distinct54']
    if wave==1:
        u=read('rotations')
        assert len(u)==192 and (u.groupby(['key','parent'])['shift'].nunique()==16).all()
        assert set(u.key)=={q for q in locks if 'Q' not in q}
    assert receipt['completed'] and not receipt['final_admission'] and receipt['panels']==0
    assert receipt['evaluated']==2700 and receipt['diagnostic']==(192 if wave==1 else 0)
    close(z.win,verdict.outer)
    close((t.delta < -1e-12).groupby([t[c] for c in k]).sum(),res.better_lj)
    close(t.groupby(k).delta.apply(lambda vals: np.sort(vals)[3:].sum()/17),res.rest3_names)
    idx=k+['block']
    assert len(l.drop_duplicates(idx))==2700
    assert len(l.groupby('round').size())==50
    for key,entry in locks.items():
        branch,date,h=key.split('_')
        sl=l[(l.branch==branch)&(l.block==date)&(l.h==int(h))]
        assert len(sl)==50 and sl.issued.nunique()==1
        assert set(map(str,sl['round']))==set(entry['forecasts'])
        if wave>=3:
            assert entry['first']==int(h)+1
            assert entry['dates']*17==sl.issued.iloc[0]
            assert 0<entry['arrived']<=min(sl.n.min(),17*(entry['dates']-entry['first']))
            assert max(entry['abs'],entry['rel'])<1e-10
            if wave==4:
                assert 0<entry['triples']<=entry['arrived']
    print('AUDIT PASS',wave,'counter',count,'independent decisions',len(verdict))


if __name__=='__main__':
    audit(int(sys.argv[1]))
