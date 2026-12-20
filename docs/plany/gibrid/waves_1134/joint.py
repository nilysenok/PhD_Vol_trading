"""Cross-series checks of published aggregates, including exact feasibility bounds."""
import json
from pathlib import Path
import sys
import pandas as pd
import numpy as np
from .audit import audit

HERE=Path(__file__).resolve().parent
OLD=HERE.parent/'waves_884'
EPS=1e-12


def read(name,prior=False):
    base=OLD if prior else HERE
    return pd.concat([pd.read_csv(base/f'results{w}/{name}.csv',float_precision='round_trip')
                      for w in range(1,6 if prior else 7)],ignore_index=True)


def validate():
    issued=set()
    archived=json.loads((HERE/"results3/LOCK.json").read_text())
    for w in range(1,7):
        audit(w)
        root=HERE/f'results{w}'
        locks=json.loads((root/'LOCK.json').read_text())
        record=json.loads((root/'RECEIPT.json').read_text())
        fits=json.loads((root/'TRAIN.json').read_text())
        assert record['counter_after']==245801+w*2700
        assert record['max_metric']<=1e-11 and record['max_pred']<1e-10
        assert record['distinct54']==50
        for n in range(1084+w*50,1134+w*50):
            issued.add(tuple(locks[k]['forecasts'][str(n)] for k in sorted(locks)))
        if w==1:
            raw=np.stack([r['scores'] for r in fits['training'].values()])
            assert (raw[:,1:8].mean(-1)<raw[:,0,None].mean(-1)).all()
            assert (raw[:,8:].diagonal(axis1=1,axis2=2)<raw[:,0]).all()
        else:
            assert set(fits)==set(locks)
            for k,entry in fits.items():
                branch,period,h=k.split('_')
                quarters=(4 if branch=='full' else 12) if 'Q' not in period else (int(period[:4])-2015)*4+int(period[-1])-1
                assert locks[k]['history']==quarters
                if w!=4:
                    c=np.asarray(entry['coef'])
                    assert c.shape==(50,2) and np.isfinite(c).all() and abs(c).max()<=1
                    assert entry['error']<1e-9 and (quarters or not c.any())
                if w==3:
                    assert abs(entry['common']+entry['resid']-entry['total'])<1e-13
                if w>=4:
                    parents=archived[k]['forecasts']
                    assert entry['parents']==[parents[str(i)] for i in range(1274,1284)]
                    if w==4:
                        assert entry['first']>=int(h)+1 and entry['available']>0
                    else:
                        assert min(entry['eligible'])>0 and max(entry['eligible'])<=entry['cells']
    assert len(issued)==300
    limits=pd.read_csv(HERE/'bounds.csv',float_precision='round_trip')
    assert len(limits)==1620 and limits.error.max()<1e-11
    np.testing.assert_allclose(limits.limit_gap,limits.gap-limits.saving,atol=1e-13)
    assert (limits.possible==(limits.limit_gap< -EPS)).all()
    key=['round','branch','h','block']
    data=read('ledger')
    rows=limits.merge(data[key+['gap']],on=key,validate='many_to_one')
    assert len(rows)==len(limits) and abs(rows.gap_x-rows.gap_y).max()<EPS
    q=limits[limits.block.str.contains('Q')].groupby(['branch','h','round','partition']).possible.sum().unstack()
    assert q.loc[('T2019',5),'block'].max()==8
    print('PASS 300 distinct histories, 16200 new blocks, 1620 loss partitions')


def compare():
    old=pd.read_csv(OLD/'stress.csv',float_precision='round_trip')
    old=old.rename(columns={f'point{k}':f'point_{k}' for k in (5,22,44)})
    cols=['delta','rest5','rest3_names','point_5','point_22','point_44']
    s=pd.concat([old,read('stress')],ignore_index=True)
    assert len(s)==6600
    key=['round','h']
    assert (s.groupby(key).size()==4).all()
    worst=s.groupby(key)[cols].max()
    result=(worst<-EPS).astype(int).rename(columns={'delta':'dual','rest5':'dates','rest3_names':'names'})
    result['stress']=result.dual*result.dates*result.names
    allq=pd.concat([read('decision',True),read('decision')],ignore_index=True)
    assert len(allq)==3300
    allq['coverage']=(allq.breadth>=9).astype(int)
    allq['annual_breadth']=allq.coverage*allq.outer
    allq['quarter_margin']=allq.quarters-3*allq.total//4
    result=result.join(allq.groupby(key)[['outer','coverage','annual_breadth','passed','quarter_margin']].min())
    assert len(result)==1650
    result['stress_and_width']=result.stress*result.annual_breadth
    all_data=pd.concat([read('ledger',True),read('ledger')],ignore_index=True)
    q=all_data[all_data.block.str.contains('Q')].copy()
    assert len(q)==550*48
    summary=q.groupby(['branch','h','block']).agg(q_wins=('q_ok','sum'),wins=('win','sum'),
                                                   least_gap=('gap','min'),distinct=('round','size'))
    assert (summary.distinct==550).all()
    for name,value in [('pairs',result),('quarters',summary)]:
        path=HERE/(name+'.csv')
        if sys.argv[1:]==['--write']:
            with path.open('x') as out:
                out.write(value.to_csv())
        assert path.read_text()==value.to_csv()
    for name,part in [('prior',result.loc[:1133]),('current',result.loc[1134:])]:
        print(name,part.groupby(level=1)[['dual','stress','point_22','annual_breadth','stress_and_width','passed']].sum())
    print('No wins amongst 550:',summary[summary.wins==0].index.tolist())
    keep=result[result.stress_and_width==1].index
    print('Overlap:',keep.tolist())
    assert len(keep)==9 and set(keep.get_level_values('h'))=={22}
    selected=keep.get_level_values('round')
    selected_rows=q[(q.h==22)&q['round'].isin(selected)]
    union=selected_rows.groupby(['branch','block']).win.max().groupby(level=0).sum()
    assert union.to_dict()=={'T2019':4,'full':2}
    tasks=read('tasks')
    breadth=tasks[(tasks.h==22)&tasks['round'].isin(selected)]
    hit=breadth.groupby(['ticker','block']).better.sum().unstack()
    assert len(hit)==17 and set(hit.index[hit.min(axis=1)==9])=={'ALRS','LKOH','MTSS','TATN'}
    challenge=q[(q.block=='2016Q2')&(q.h==5)]
    assert set(challenge.loc[challenge.q_ok==1,'round'])=={1134,1141,1164}
    assert not challenge.loc[challenge.q_ok==1,'mae_ok'].any()
    assert set(q[(q.h==22)&(q.block=='2015Q3')&(q.win==1)]['round'])=={1385}
    assert result.loc[1134:,['point_5','point_22','point_44']].sum().sum()==0
    z=read('ledger')
    annual=z[~z.block.str.contains('Q')]
    losses=annual.pivot(index='round',columns=['block','h'],values='loss')
    assert losses.shape==(300,6)
    for start in range(1384,1434,10):
        change=losses.loc[start:start+9].values-losses.loc[1274:1283].values
        print(start,'improved',int((change<-EPS).sum()),'out of 60')
    print('Oracle choosing a fixed member per quarter',union.to_dict())


if __name__=='__main__':
    if not __debug__ or sys.argv[1:] not in ([],['--write']):
        raise SystemExit('Use --write for first report, no argument to check')
    validate()
    compare()
