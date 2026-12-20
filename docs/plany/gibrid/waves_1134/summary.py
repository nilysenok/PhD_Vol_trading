"""Reconcile 750 procedures and calculate paired contribution of intercept restrictions."""
import json
import sys
import pandas as pd
import numpy as np
from .audit import audit,HERE
from .switch import frontier,unbounded_choices
from .joint import read
from .report import data


def write(name,t):
    path=HERE/name
    text=t.to_csv(index=False)
    if sys.argv[1:]==['--write']:
        with path.open('x') as out:
            out.write(text)
    assert path.read_text()==text


def main():
    audit(10)
    def get(w,name):
        return json.loads((HERE/f'results{w}/{name}.json').read_text())
    issued=[]
    for w in range(1,11):
        locks=get(w,'LOCK')
        rc=get(w,'RECEIPT')
        assert rc['counter_after']==245801+2700*w
        assert rc['max_pred']<1e-10 and rc['max_metric']<1e-11
        for n in range(1084+w*50,1134+w*50):
            issued.append(tuple(locks[k]['forecasts'][str(n)] for k in sorted(locks)))
    assert len(issued)==500
    print('Distinct chains',len(set(issued)))
    parent=get(3,'LOCK')
    fixed=get(7,'TRAIN')
    fields=[]
    for key,line in get(10,'TRAIN').items():
        branch,block,h=key.split('_')
        assert line['parent']==parent[key]['forecasts']['1281']
        assert line['controls']==fixed[key]['controls']
        assert line['error']<1e-9 and locks[key]['history']==parent[key]['history']
        c=np.array(line['coef'])
        assert c.shape==(50,18) and (abs(c[:,0])<=1).all() and (c[:,0]>=0).all()
        assert (c[[13,14,38,39],0]==1).all()
        assert abs(c[25:,1:].sum(axis=1)).max()<1e-10
        assert '2015Q1' not in key or (not c[:,1:].any() and c[:,0].sum()==4)
        for j,row in enumerate(c):
            d=row[1:]
            i=j%25
            fields.append(dict(branch=branch,block=block,h=int(h),round=1584+j,control=line['controls'][i],
                         constrained=int(j>=25),fixed=int(i in (13,14)),j=i,weight=row[0],
                         mean=d.mean(),std=d.std(),min=d.min(),max=d.max(),shift=line['shift'][j]))
    def all_rows(name):
        return pd.concat([read(name,True),read(name)]+[
            pd.read_csv(HERE/f'results{w}/{name}.csv',float_precision='round_trip') for w in (7,8,9,10)],ignore_index=True)
    l=all_rows('ledger')
    keys=['branch','block','h']
    assert len(l)==40500 and (l.groupby(keys)['round'].nunique()==750).all()
    assert ((l.loss-l.gap).groupby([l[c] for c in keys]).std()<1e-12).all()
    m=pd.DataFrame(fields).merge(l[keys+['round','loss','gap','win']],on=keys+['round'],validate='one_to_one')
    grid=l.set_index(keys+['round']).loss
    for col,offset in [('nested',1434),('change',1534),('news',1559),('free',1584)]:
        other=m[keys].assign(round=offset+m.j).set_index(keys+['round'])
        m['vs_'+col]=m.loss-grid.reindex(other.index).to_numpy()
    base=pd.read_csv(HERE.parent/'deep_842/data_polish2/ledger.csv',float_precision='round_trip')
    ref=base.rename(columns={'rule':'control'}).set_index(keys+['control']).loss
    m['vs_control']=m.loss-ref.reindex(m.set_index(keys+['control']).index).to_numpy()
    assert len(m)==2700 and not m.isna().any().any()
    assert (m[m.constrained==0].vs_free==0.).all()
    write('intercepts.csv',m)
    d=all_rows('decision')
    assert len(d)==4500
    q=l[l.block.str.contains('Q')]
    a=d.assign(flag=(d.outer==1)&(d.breadth>=9)).groupby(['round','h']).flag.min().unstack()
    print('Passes in 4500',d[d.passed==1].to_string(index=False))
    rows=[]
    for (branch,h),part in q.groupby(['branch','h']):
        x=part.pivot(index='round',columns='block',values='win')
        assert len(x)==750 and not x.isna().any().any()
        for group,v in [('all',x),('annual',x.loc[a.index[a[h]]]),('tenth',x.loc[1584:])]:
            if v.empty:
                continue
            z=v.to_numpy(int)
            f=frontier(z)
            budget=unbounded_choices(z)
            for k,val in enumerate(f):
                rows.append(dict(h=h,branch=branch,group=group,n=len(v),switches=k,quarter_max=val,
                                 pool=k+1,pool_max=budget[min(k,len(budget)-1)]))
            print(branch,h,group,len(v),f.tolist(),budget)
    write('switches750.csv',pd.DataFrame(rows))
    dev,wide,ref=data(range(1,11))
    v=dev.assign(gate=(dev.outer==1)&(dev.breadth>=9)).groupby(['round','h'])
    result=v[['delta','vs_xp','rest5','rest3_names','rest5_xp','rest3_names_xp']].max()<-1e-12
    both=result.iloc[:,:2].all(axis=1)
    stress=result.all(axis=1)
    gate=v.gate.min()
    print(pd.DataFrame(dict(both=both,stress=stress,gate=gate,joint=stress&gate,both_pass=v.passed.min())).groupby(level=1).sum())
    assert len(dev)==3000
    print('PASS 500 new rules. 40500 DEV comparisons from 750 rules')


if __name__=='__main__':
    if not __debug__ or sys.argv[1:] not in ([],['--write']):
        raise SystemExit('Specify --write once or no arguments to replay')
    main()
