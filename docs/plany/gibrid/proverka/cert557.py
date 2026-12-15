"""Independent KKT certificate on all EARLY design matrices, no final access."""
from pathlib import Path
import krug557 as m
from krug557 import pd,np
KEY=['cut','h','ticker','model']
ours=pd.read_csv(m.OUT/'coef.csv',float_precision='round_trip').drop_duplicates().set_index(KEY,verify_integrity=True).sort_index()
primary=pd.read_csv(m.ROOT/'early_557/COEF.csv',float_precision='round_trip').set_index(KEY,verify_integrity=True).sort_index()
records=[];seen=set();m.EARLY_APPROVED=True
for end in ('2016-12-31','2018-12-31'):
 raw=m.read_raw(end);p=m.pairs(raw)
 for cut in ours.index.get_level_values('cut').unique():
  if pd.Timestamp(cut)>pd.Timestamp(end):continue
  eligible=p.tp.lt(cut)&p.B.gt(0)&p.rv.ge(0)&np.isfinite(p.rv)&p.h.gt(0)&~(p.ticker.eq('IRAO')&p.tp.eq(m.BAD))
  z=p[eligible&np.isfinite(p[m.FEATURES]).all(axis=1)]
  for (h,name),ids in z.groupby(['h','ticker']).indices.items():
   q=z.iloc[ids]
   if len(q)<22:continue
   for model in m.PLANS:
    key=cut,h,name,model
    if key in seen:continue
    seen.add(key);values=q[m.model_columns(model)].to_numpy();par,center,duplicate,X=m.normalize(values);y=q.rv.to_numpy()/q.B.to_numpy()
    a=ours.loc[key];b=primary.loc[key];assert a.n==b.n==len(q)
    columns=[f'b{j}' for j in range(X.shape[1])];own=a[columns].to_numpy(float);author=b[columns].to_numpy(float)
    pg_own=m.projected(X,y,np.ones(len(y)),own);pg_author=m.projected(X,y,np.ones(len(y)),author)
    zero=np.flatnonzero(duplicate)+1;assert not own[zero].any() and not author[zero].any()
    rec=dict(cut=cut,h=h,ticker=name,model=model,n=len(q),pg_own=pg_own,pg_author=pg_author,reported=b.pg,max_beta=float(abs(own-author).max()),structural_zeros=int(duplicate.sum()));records.append(rec)
    if max(pg_own,pg_author,b.pg)>1e-9:
     pd.DataFrame(records).to_csv(m.ROOT/'proverka/CERT_557.csv',index=False);raise AssertionError(rec)
  print('CERT',end,cut,len(records),flush=True)
pd.DataFrame(records).to_csv(m.ROOT/'proverka/CERT_557.csv',index=False)
assert len(records)==int(ours.n.ge(22).sum())
print('PASS independent all EARLY KKT certificates',len(records),'max pg',pd.DataFrame(records)[['pg_own','pg_author']].max().to_dict())
