"""Registered K593 DEEP/JOINT/DELTA and D partition; independent v3 reader."""
import numpy as np,pandas as pd
import full590 as f
import deep_round_audit,delta_groups562
if __name__=='__main__':
 assert (f.ROOT/'proverka/VERDIKT_EARLY_590.md').exists()
 f.install(f.s.clock.old.load('krug507'))
 deep_round_audit.audit(590);delta_groups562.audit(590,'H589_P22')
 actual=pd.read_csv(f.ROOT/'deep_590/DIVIDEND.csv').set_index(['period','h','rule','positive']).sort_index();rows=[]
 for period in ('full','T2019','extended'):
  for h in f.H:
   for k in f.K:
    rule=f'H590_P{k}';p=f.s.storage.read_registered(f.DATA/f'krug_590/{rule}_{period}_h{h}.parquet');z=p.rv.to_numpy()/p[rule].to_numpy();b=p.rv.to_numpy()/p.H152_P22.to_numpy();w=1/(17*p.groupby('ticker').ticker.transform('size').to_numpy());dq=w*((z-np.log(z)-1)-(b-np.log(b)-1));positive=p.D.gt(0).to_numpy()
    for flag in (0,1):
     take=positive==bool(flag);rows.append(dict(period=period,h=h,rule=rule,positive=flag,n=int(take.sum()),dq=float(dq[take].sum())))
 own=pd.DataFrame(rows).set_index(actual.index.names).sort_index();pd.testing.assert_index_equal(own.index,actual.index);np.testing.assert_array_equal(own.n,actual.n);np.testing.assert_allclose(own.dq,actual.dq,rtol=1e-12,atol=1e-14);own.to_csv(f.ROOT/'proverka/DIVIDEND_590.csv');print('PASS54 D-partition, fixed full period weights')
