"""Independent descriptive critique of verified390: target-jump loss contributions."""
from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
s=importlib.util.spec_from_file_location('checked390',Path(__file__).with_name('krugi390_392.py'));a=importlib.util.module_from_spec(s);s.loader.exec_module(a)

def audit():
 rows=[];summary=[];backgrounds=0
 for period in ('full','T2019'):
  for h in (1,5,22):
   reference=None
   for n in (390,391,392):
    p=pd.read_parquet(a.DATA/f'krug_{n}/H{n}_P22_{period}_h{h}.parquet')
    current=p[['normal0','prob0','sizeJ0']].to_numpy()
    if reference is None:reference=current
    else:np.testing.assert_array_equal(reference,current);backgrounds+=current.size
   for rule in a.RULES[390]:
    name=f'H390_{rule}';p=pd.read_parquet(a.DATA/f'krug_390/{name}_{period}_h{h}.parquet');np.testing.assert_array_equal(reference,p[['normal0','prob0','sizeJ0']].to_numpy())
    end=max(p.date.max(),p.tp.max());assert end<=pd.Timestamp('2026-02-03');raw=a.old.label_source(end)
    joined=p[['ticker','tp','rv']].merge(raw.rename(columns={'date':'tp','rv':'raw_rv'}),on=['ticker','tp'],how='left',validate='one_to_one');np.testing.assert_allclose(joined.rv,joined.raw_rv,rtol=1e-12,atol=1e-14)
    J=joined.jump.to_numpy();rv=p.rv.to_numpy();assert np.isfinite(J).all() and (J>=0).all() and (J<=rv).all()
    w=1/(17*p.groupby('ticker').ticker.transform('size').to_numpy());z0=rv/p[a.BASE].to_numpy();z=rv/p[name].to_numpy();l0=w*(z0-np.log(z0)-1);loss=w*(z-np.log(z)-1)
    masks={'zero':J==0,'small':(J>0)&(J<rv/2),'large':J>=rv/2}
    assert np.array(list(masks.values())).sum(axis=0).min()==1 and np.array(list(masks.values())).sum(axis=0).max()==1
    for category,mask in masks.items():rows.append(dict(period=period,h=h,rule=rule,category=category,n=int(mask.sum()),fraction=float(mask.mean()),base_contribution=float(l0[mask].sum()),new_contribution=float(loss[mask].sum()),gain=float((l0[mask]-loss[mask]).sum())))
    np.testing.assert_allclose(sum(r['new_contribution'] for r in rows[-3:]),loss.sum(),rtol=1e-12,atol=1e-14)
    summary.append(dict(period=period,h=h,rule=rule,qlike=float(loss.sum()),base=float(l0.sum()),gain=float((l0-loss).sum()),positive_jump_fraction=float((J>0).mean()),large_jump_fraction=float((J>=rv/2).mean()),mean_p0=float(np.dot(w,p.prob0)),mean_p=float(np.dot(w,p.prob))))
 root=a.ROOT/'proverka';pd.DataFrame(rows).to_csv(root/'REVIZIYA390_JUMP_GROUPS.csv',index=False);pd.DataFrame(summary).to_csv(root/'REVIZIYA390_SUMMARY.csv',index=False)
 print('PASS54 contribution rows,18 summaries;',backgrounds,'background comparisons across390-392;all rules exact')
 print(pd.DataFrame(summary).to_string(index=False))

if __name__=='__main__':audit()
