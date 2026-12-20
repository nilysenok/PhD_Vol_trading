"""Concordance and coverage of the historical 700 rules, including the 17 new terms."""
import json
import sys
import pandas as pd
import numpy as np
from .audit import audit,HERE
from .switch import frontier,unbounded_choices
from .joint import read
from .report import data


def main():
    audit(9)
    def get(w,name):
        return json.loads((HERE/f'results{w}/{name}.json').read_text())
    issued=[]
    for w in range(1,10):
        stamps=get(w,'LOCK')
        rc=get(w,'RECEIPT')
        assert rc['counter_after']==245801+2700*w
        assert rc['max_pred']<1e-10 and rc['max_metric']<1e-11
        for n in range(1084+w*50,1134+w*50):
            issued.append(tuple(stamps[k]['forecasts'][str(n)] for k in sorted(stamps)))
    assert len(set(issued))==450
    parent=get(3,'LOCK')
    fixed=get(7,'TRAIN')
    fields=[]
    for key,line in get(9,'TRAIN').items():
        branch,block,h=key.split('_')
        assert line['parent']==parent[key]['forecasts']['1281']
        assert line['controls']==fixed[key]['controls']
        assert line['error']<1e-9 and stamps[key]['history']==parent[key]['history']
        c=np.array(line['coef'])
        assert c.shape==(50,19) and (abs(c[:,:2])<=1).all() and (c[:,0]>=0).all()
        assert '2015Q1' not in key or not c.any()
        for j,row in enumerate(c):
            a,b=row[:2]
            d=row[2:]
            fields.append(dict(branch=branch,block=block,h=int(h),round=1534+j,control=line['controls'][j%25],
                         kind='change' if j<25 else 'news',nested=1434+j%25,static=1484+j,weight=a,coef=b,
                         mean=d.mean(),std=d.std(),min=d.min(),max=d.max(),shift=line['shift'][j]))
    def all_rows(name):
        return pd.concat([read(name,True),read(name)]+[
            pd.read_csv(HERE/f'results{w}/{name}.csv',float_precision='round_trip') for w in (7,8,9)],ignore_index=True)
    l=all_rows('ledger')
    keys=['branch','block','h']
    assert len(l)==37800 and (l.groupby(keys)['round'].nunique()==700).all()
    assert ((l.loss-l.gap).groupby([l[c] for c in keys]).std()<1e-12).all()
    def save(name,t):
        path=HERE/name
        text=t.to_csv(index=False)
        if sys.argv[1:]==['--write']:
            with path.open('x') as out:
                out.write(text)
        assert path.read_text()==text
    m=pd.DataFrame(fields).merge(l[keys+['round','loss','gap','win']],on=keys+['round'],validate='one_to_one')
    for col in ['nested','static']:
        other=l[keys+['round','loss']].rename(columns={'round':col,'loss':'base'})
        m=m.merge(other,on=keys+[col],validate='many_to_one')
        m['vs_'+col]=m.loss-m.base
        m=m.drop(columns='base')
    base=l[l['round']==1281].set_index(keys).loss
    m['vs_1281']=m.loss-m.set_index(keys).index.map(base).to_numpy()
    assert len(m)==2700 and np.isfinite(m.vs_1281).all()
    save('levels.csv',m)
    d=all_rows('decision')
    assert len(d)==4200
    q=l[l.block.str.contains('Q')]
    a=d.assign(flag=(d.outer==1)&(d.breadth>=9)).groupby(['round','h']).flag.min().unstack()
    print('Passes in 4200',d[d.passed==1].to_string(index=False))
    rows=[]
    for (branch,h),part in q.groupby(['branch','h']):
        x=part.pivot(index='round',columns='block',values='win')
        assert len(x)==700 and not x.isna().any().any()
        for group,v in [('all',x),('annual',x.loc[a.index[a[h]]]),('ninth',x.loc[1534:])]:
            if v.empty:
                continue
            z=v.to_numpy(int)
            f=frontier(z)
            budget=unbounded_choices(z)
            for k,val in enumerate(f):
                rows.append(dict(h=h,branch=branch,group=group,n=len(v),switches=k,quarter_max=val,
                                 pool=k+1,pool_max=budget[min(k,len(budget)-1)]))
            print(branch,h,group,len(v),f.tolist(),budget)
    save('switches700.csv',pd.DataFrame(rows))
    dev,wide,ref=data(range(1,10))
    v=dev.assign(gate=(dev.outer==1)&(dev.breadth>=9)).groupby(['round','h'])
    result=v[['delta','vs_xp','rest5','rest3_names','rest5_xp','rest3_names_xp']].max()<-1e-12
    both=result.iloc[:,:2].all(axis=1)
    stress=result.all(axis=1)
    gate=v.gate.min()
    print(pd.DataFrame(dict(both=both,stress=stress,gate=gate,joint=stress&gate,both_pass=v.passed.min())).groupby(level=1).sum())
    print('PASS 450 distinct among new rules. 37800 DEV comparisons from 700 rules')


if __name__=='__main__':
    if not __debug__ or sys.argv[1:] not in ([],['--write']):
        raise SystemExit('Specify --write once or no arguments to replay')
    main()
