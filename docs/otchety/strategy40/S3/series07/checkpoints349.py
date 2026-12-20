"""Verify included scientific IDs, historical outputs and review counts, without reading the market."""
import csv
import hashlib
import json
from pathlib import Path
import pandas as pd
import numpy as np


def science():
    folder=Path(__file__).resolve().parents[2]/'science'
    records=[r for r in csv.DictReader((folder/'next_registry.csv').open())
             if r['id'].startswith('S3-') and r['status']=='included' and r['file'].startswith('S3/08/')]
    assert len(records)==len({r['id'] for r in records})==len({r['source'] for r in records})==40
    assert {r['id'] for r in records}=={f'S3-08-{i:02}' for i in range(1,41)}
    for r in records:
        raw=(folder/r['file']).read_bytes().splitlines()[int(r['line'])-1]
        entry=json.loads(raw)
        assert all(entry[k] for k in ('title','authors','year','url','evidence','locator','market',
                'period','mechanism','formula','features','entry','exit','risk','result','limits',
                'moex','hypothesis','novelty'))
        canonical=json.dumps(entry,sort_keys=True,ensure_ascii=False).encode()
        assert hashlib.sha256(canonical).hexdigest()==r['sha256']
    print('papers',len(records),sorted(r['id'] for r in records if r['scope']=='abstract'))


def tables():
    files=json.loads(Path('logHISTORY349.jsonl').read_text().splitlines()[-1])['outputs']
    def read(name):
        name+=('.csv' if name=='CANDIDATES' else '349.csv')
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==files[name]
        return pd.read_csv(name,index_col=1 if name=='PAIRS349.csv' else 0)
    a,f,c,p,s,o,e=map(read,['CANDIDATES','FRONT','CLUSTERS','PAIRS','SPANS','OVERLAP','EPISODES'])
    d=f[f.series==7]
    h=p[p.role=='H']
    v=s[s.index.str[-1]==s.ref]
    def mask(f):
     return f.targets&(f[['early','late','k1_early','k1_late','stress0','stress1','weak','omit_year','omit_stock']]>0).all(axis=1)&(f.near==0)
    u=f[mask(f)]
    w=d[mask(d)]
    cp=c.loc[f.index]
    cl=cp.groupby(level=0).agg({"bound_ok":"min","fixed_blocked":"max","random_blocked":"max","start3":"min","start_limit":"min","without_month":"min","without_two":"min","positive":"min"})
    assert (len(a),len(f),len(d),len(u),len(w))==(860,840,120,69,9)
    assert a.fail.str.contains('K0_bootstrap').all()
    print('historical corrections',a[~a.index.str.startswith(('X','Y'))].groupby('series').targets.sum().tolist())
    print('targets',f.targets.sum(),f.sufficient.sum(),f.passes_four.sum(),
          (f.sharpe>=.62).sum(),(f.ret>=16.4).sum(),(f.dd>=-34.9).sum(),(f.wr>=51.6).sum())
    for book in [a,f,f[f.targets],u,d,w]:
        b=c.loc[book.index]
        g=b.groupby(level=0).agg({'bound_ok':'min','fixed_blocked':'max','random_blocked':'max',
                                  'without_month':'min','without_two':'min'})
        print('concentration',len(book),g.bound_ok.sum(),*b.groupby('half').fixed_blocked.sum().values,
              g.fixed_blocked.sum(),g.random_blocked.sum(),(g.without_month>0).sum(),(g.without_two>0).sum())
        print('different projections, near, bootstrap only, best',book.projection.nunique(),(book.near>0).sum(),
              (book.fail=='K0_bootstrap').sum(),book.negative.idxmin(),book.negative.min())
    print('fixed bound remaining',u[~cl.loc[u.index].fixed_blocked].index.tolist())
    print('prior projections',sum(d.projection.isin(f[f.series<7].projection)))
    print('positive second',sum(d.late>0),sum((d.late>0)&(c[c.half=='h2'].loc[d.index].without_month>0).values))
    print('no prior near and both omissions',p[(p.role=='K0')&p.index.isin(w.index)&(p.without1>0)&(p.without2>0)].index.tolist())
    print('H overlap',o.loc[d.index].median(numeric_only=True).to_dict())
    print('first and repeat',e[['npre','nnew','nomit','npost','matched','rep','same','total']].describe().round(3))
    for role,g in p.groupby('role'):
        print(role,g.win.sum(),g.ok.sum(),(g.win&g.ok).sum(),((g.net1>0)&(g.net2>0)).sum(),
              ((g.eq1>0)&(g.eq2>0)).sum(),((g.main_fills==0)&(g.rights>0)).sum(),(g.main_fills==0).sum())
    assert (h.common+h.removed==312).all() and (h.added==0).all()
    print('exceed H',[(k,int((d[k]>f.loc['148C',k]+1e-8).sum())) for k in ['ret','dd','wr','sharpe']])
    for field in ('short_pp','middle_pp','long_pp','tickets','episodes','paid_hours','trade_hours'):
        x=v[field]-s[s.ref=='H'][field]
        print(field,(x<-.00001).sum(),(x.abs()<=.00001).sum(),(x>.00001).sum(),np.round([x.min(),x.median(),x.max()],4))
    check(d,h,v,p,s,e,c,w,read)
    print('best weak and T3',f.weak.idxmax(),cl.start3.idxmax(),cl.start_limit.idxmax())
    print('T3 and removing month give different answers',cl[(cl.without_month>0)!=~cl.fixed_blocked].index.tolist())


def check(d,h,v,p,s,e,c,w,read):
    pay=read('PAYMENTS')
    for ch in [1,2]:
        changes=pay[(pay.month<588)==(ch==1)].groupby('name').delta.sum()
        np.testing.assert_allclose(v['payout'+str(ch)],changes.reindex(v.index,fill_value=0.),atol=1.e-9)
    print('marginal',d.front_four.sum(),d.front_six.sum(),list(d[d.front_four].index),
          d[d.front_six].index.tolist())
    print('confirmed H vs partial',p.groupby(level=0).ok.all().sum(),p.groupby(level=0).win.all().sum())
    enough=p.groupby(level=0).ok.all()
    print('all, both to H, none partial',h[h.win].index.tolist(),
          h[h.win&enough].index.tolist(),h[h.win&~enough].index.tolist())
    print('duration and overlap',s[s.ref=='H'].iloc[0].to_dict(),h.held_overlap.describe().round(4).to_dict())
    print('7 min',w.negative.to_dict())
    print('7 near',h.loc[w.index,['net1','net2','eq1','eq2','mc1','mc2','ok','common','same_buy']].round(3))
    print('7 hard',w[w.fail=='K0_bootstrap'].index.tolist())
    print('7 payments',len(pay),pay.names.value_counts().to_dict(),pay.name.nunique())
    print('7 top shifts',pay.groupby(['month','session','support']).delta.count().sort_values().tail(5))
    print('7 clean positive then lost',v[(v.clean2>1.e-9)&(v.total2< -1.e-9)].index.tolist())
    print('net median to H, expenses, repeat')
    print(v[['clean1','clean2','total1','total2','payout1','payout2','fee1','fee2']].median())
    print('new',e[['npre','nnew','nsame','npost','nomit','nrep']].sum())
    print('7 fixed allowed',d.index.difference(c[c.fixed_blocked].index).tolist())
    print('7 minus, joint loss',sum(d.trimmed<0),sum(d.joint<564))
    print('unchanged cash, differing right',h[(h.main_fills==0)&(h.rights>0)].index.tolist())
    print('all direct and equal',p.groupby(level=0).win.all().loc[lambda b:b].index.tolist())
    print('h2 omitting best',c[c.half=='h2'].loc[d.index].without_month.nlargest(2))
    print('coverage of controls, revised per attempt')
    for num in range(310,350):
        path=Path(f'out{num}.json')
        row=json.loads(Path(f'log{num}.jsonl').read_text().splitlines()[-1])
        assert hashlib.sha256(path.read_bytes()).hexdigest()==row['result']
        for k,r in json.loads(path.read_text())['candidates'].items():
            if k not in 'ABC':
                continue
            label=str(num)+k
            assert np.isclose(d.at[label,'dsr'],r['dsr']['dsr'])
            if label in ('314C','346C','349C'):
                print(label,*[(r[x]['N'],round(r[x]['dsr'],6)) for x in ('dsr','repeated_dsr','extended_dsr')])
    for name in ('334A','335C','349B'):
        print(name,pay[pay.name==name][['session','support','delta']].round(5).values.tolist())
    for k in ('sharpe','ret','dd','wr','weak','detection'):
        print(k,d[k].idxmax(),d[k].max())


if __name__=='__main__':
    science()
    tables()
