"""Registered K591 DEEP and matched DELTA_GROUPS, independent v3 reader."""
import krug588 as m
import deep_round_audit,delta_groups562
if __name__=='__main__':
 assert (m.ROOT/'proverka/VERDIKT_EARLY_588.md').exists()
 m.install_reader(m.clock.old.load('krug507'))
 deep_round_audit.audit(588)
 delta_groups562.audit(588,'H587_P22')
 import numpy as np,pandas as pd
 table=pd.read_csv(m.ROOT/'deep_588/DIVIDEND.csv').set_index(['period','h','rule','positive']).sort_index();own=[]
 for period in ('full','T2019','extended'):
  for h in m.H:
   for k in m.K:
    name=f'H588_P{k}';p=m.storage.read_registered(m.DATA/f'krug_588/{name}_{period}_h{h}.parquet')
    z=p.rv.to_numpy()/p[name].to_numpy();b=p.rv.to_numpy()/p.H152_P22.to_numpy();w=1/(17*p.groupby('ticker').ticker.transform('size').to_numpy())
    dq=w*((z-np.log(z)-1)-(b-np.log(b)-1));positive=p.D.gt(0).to_numpy()
    for flag in (0,1):
     mask=positive==bool(flag);own.append(dict(period=period,h=h,rule=name,positive=flag,n=int(mask.sum()),dq=float(dq[mask].sum())))
 out=pd.DataFrame(own).set_index(table.index.names).sort_index();pd.testing.assert_index_equal(out.index,table.index);np.testing.assert_array_equal(out.n,table.n);np.testing.assert_allclose(out.dq,table.dq,rtol=1e-12,atol=1e-14)
 out.to_csv(m.ROOT/'proverka/DIVIDEND_588.csv');print('PASS54 dividendpartition rows and sums, fixed original weights; no new forecast',flush=True)
