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
    old=HERE.parent/'waves_884/results5' if wave==1 else HERE/f'results{wave-1}'
    assert sha(old/'RECEIPT.json')==intent['prior']
    count=json.loads((old/'RECEIPT.json').read_text())['counter_after']
    assert count==receipt['counter_before']==intent['before']
    locks=json.loads((path/'LOCK.json').read_text())
    order=[]
    for line in (path/'EXPOSURE.jsonl').read_text().splitlines():
        r=json.loads(line)
        key=r.pop('key')
        order.append(key)
        count+=50
        assert count==r.pop('count') and r==locks[key] and len(r['forecasts'])==50
    assert len(set(order))==len(order)==len(locks)==54
    assert receipt['counter_after']==count
    def read(name):
        return pd.read_csv(path/(name+'.csv'),float_precision='round_trip')
    k=['round','branch','h']
    l,d,t,g=map(read,['ledger','diagnostics','tasks','decision'])
    assert (len(l),len(d),len(t),len(g))==(2700,300,5100,300)
    start=1134+50*(wave-1)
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
    assert receipt['completed'] and not receipt['final_admission'] and receipt['panels']==0
    assert receipt['evaluated']==2700 and receipt['diagnostic']==0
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
        assert max(entry['abs'],entry['rel'])<1e-10
        if wave==1:
            assert max(entry['parent'],entry['raw'])<1e-10
    stress=read('stress')
    assert not stress.duplicated(k+['base']).any() and len(stress)==600
    for name,value in [('L_J','delta'),('XP','vs_xp')]:
        u=stress[stress.base==name].set_index(k).sort_index()
        assert z.index.equals(u.index)
        close(u.delta,z[value])
        assert ((u.rest5>=u.delta-1e-10)|(u.days<5)).all()
        if name=='L_J':
            close(u.rest5,res.rest5)
            close(u.rest3_names,res.rest3_names)
        for L in ('5','22','44'):
            assert (u['max100_'+L]+1e-12>=u['point_'+L]).all()
            assert (u['six_'+L]+1e-12>=u['max100_'+L]).all()
    # Independent name totals using 842 B-relative contributions.
    basegroups=pd.read_csv(HERE.parent/'deep_842/data_polish2/groups.csv')
    anchors=basegroups[(basegroups.axis=='ticker')&basegroups.rule.isin(['L_J','XP'])]
    pivot=anchors.pivot(index=['branch','block','h','key'],columns='rule',
                        values='dq').reset_index().rename(columns={'key':'ticker'})
    sel=t.merge(pivot,on=['block','branch','h','ticker'],validate='many_to_one')
    assert len(sel)==5100
    sel['X']=sel.delta+17*(sel.L_J-sel.XP)
    xp=stress[stress.base=='XP'].set_index(k).sort_index()
    close(sel.groupby(k).X.mean(),xp.delta)
    close(sel.groupby(k).X.apply(lambda v:np.sort(v)[3:].sum()/17),xp.rest3_names)
    if wave==1:
        fits=json.loads((path/'TRAIN.json').read_text())['training']
        assert len(fits)==13 and all(max(v['fit_pred'],v['max_fit'])<1e-10 for v in fits.values())
        for v in fits.values():
            assert np.asarray(v['scores']).shape==(11,3) and np.asarray(v['support']).min()>0
            assert np.max(np.linalg.norm(v['coef'],axis=1))<=1+1e-12
    print('AUDIT PASS',wave,'counter',count,'independent decisions',len(verdict))


if __name__=='__main__':
    audit(int(sys.argv[1]))
