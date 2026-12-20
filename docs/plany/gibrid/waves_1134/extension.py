"""Reconcile wave seven with both envelope limits, its parent and all past decisions."""
import json
import sys
from .audit import sha
from pathlib import Path
import numpy as np
import pandas as pd
from .audit import audit
from .joint import HERE,read


def main():
    audit(7)
    def receipts(w,name):
        return json.loads((HERE/f'results{w}/{name}.json').read_text())
    fits=receipts(7,'TRAIN')
    parent=receipts(3,'LOCK')
    assert set(fits)==set(parent)
    issued=[]
    for w in range(1,8):
        seals=receipts(w,'LOCK')
        for n in range(1084+w*50,1134+w*50):
            issued.append(tuple(seals[k]['forecasts'][str(n)] for k in sorted(seals)))
    procedures=next(iter(fits.values()))['controls']
    assert len(set(procedures))==25
    limits=pd.read_csv(HERE/'screen.csv',float_precision='round_trip')
    hull=pd.read_csv(HERE/'hull.csv',float_precision='round_trip')
    assert len(limits)==900 and limits.error.max()<1e-11 and not limits.close.any()
    np.testing.assert_array_equal(limits.possible,(limits.gap < -1e-12).astype(int))
    cap=limits.pivot(index=['branch','block','extra'],columns='kind',values='gap')
    assert (cap.free<=cap.shared+1e-11).all()
    assert hull[hull.block.str.contains('Q')].groupby('branch').possible.sum().to_dict()=={'T2019':7,'full':3}
    q=limits[limits.block.str.contains('Q')&(limits.branch=='T2019')]
    v=q.groupby(['kind','extra']).possible.sum().unstack()
    assert (v.loc['free']>=9).sum()==25 and (v.loc['shared']>=9).sum()==5
    def wave(name):
        return pd.read_csv(HERE/f'results7/{name}.csv',float_precision='round_trip')
    l=wave('ledger')
    a=l[l.h==22].copy()
    a['extra']=[procedures[(n-1434)%25] for n in a['round']]
    a['kind']=np.where(a['round']<1459,'shared','free')
    full=a.merge(limits,on=['branch','block','extra','kind'],validate='one_to_one')
    assert len(full)==900 and (full.gap_x+1e-11>=full.gap_y).all()
    for key,line in fits.items():
        assert line['parent']==parent[key]['forecasts']['1281']
        assert line['controls']==procedures and line['error']<1e-9
        c=np.array(line['coef'])
        assert c.shape==(50,2) and np.all((c>=0)&(c<=1)) and not c[:25,1].any()
        assert len(line['beyond'])==(50 if key.endswith('_22') else 0)
        if '2015Q1' in key:
            assert not c.any()
    s=pd.concat([read('stress'),wave('stress')],ignore_index=True)
    assert len(s)==4200
    worst=s.groupby(['round','h'])[['delta','rest5','rest3_names','point_5','point_22','point_44']].max()
    assert len(worst)==1050
    ok=worst<-1e-12
    ok['stress']=ok.iloc[:,:3].all(axis=1)
    d=pd.concat([read('decision'),wave('decision')],ignore_index=True)
    assert len(d)==2100
    check=d.assign(gate=(d.outer==1)&(d.breadth>=9)).groupby(['round','h'])[['gate','passed']].min()
    ok=ok.join(check)
    ok['stress_width']=ok.stress & ok.gate
    print('All seven waves, distinct',len(set(issued)),'of',len(issued))
    print(ok.groupby(level=1).sum().to_string())
    print('New combined',ok.loc[1434:].loc[lambda t:t.stress_width].index.tolist())
    assert len(set(issued))==350
    assert (ok.groupby(level=1).stress.sum().to_numpy()==[2,10,49]).all()
    combined=pd.concat([read('decision',True),d],ignore_index=True)
    passing=combined[combined.passed==1]
    assert len(combined)==3600 and len(passing)==1
    assert passing.iloc[0][['round','branch','h','quarters','total','breadth']].tolist()==[1445,'full',22,3,4,9]
    assert set(d[d['round']==1445].loc[lambda r:r.h==22].quarters)=={3,5}
    assert d.groupby('round').passed.sum().max()==1
    assert procedures[11]=='V838'
    chosen=limits[(limits.extra=='V838')&(limits.kind=='shared')&(limits.branch=='T2019')]
    assert chosen[chosen.block.str.contains('Q')].possible.sum()==7
    stamp=receipts(7,'LOCK')
    keys=[key for key in stamp if key.endswith('_22')]
    seals={key:dict(prediction=stamp[key]['forecasts']['1445'],
                    labels=stamp[key]['labels'],coefficient=fits[key]['coef'][11][0]) for key in keys}
    assert len(seals)==18
    record=dict(status='RESEARCH_ONLY',accepted=False,procedure=1445,horizon=22,
                anchor=1281,extra='V838',passed_only='DEV2016',blocked='DEV2018 5/12, ceiling 7/12',
                receipt=sha(HERE/'results7/RECEIPT.json'),locks=seals)
    p=HERE/'REFERENCE1445.json'
    if sys.argv[1:]==['--write']:
        with p.open('x') as out:
            out.write(json.dumps(record,sort_keys=True,indent=2)+chr(10))
    assert json.loads(p.read_text())==record
    print('PASS 900 ordered limits and 2100 new decisions. Single DEV pass in 3600: 1445 full_2016_22')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('Run without -O')
    main()
