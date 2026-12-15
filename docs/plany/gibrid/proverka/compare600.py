"""Independent K603 frozen vector/table checks, after own completed run."""
from pathlib import Path
import hashlib
import numpy as np,pandas as pd
R=Path(__file__).resolve().parents[1];P=R/'proverka';K=['branch','block','signal']
def read(path):return pd.read_csv(path,float_precision='round_trip')
def compare(name,keys):
 a=read(P/f'{name}600.csv').set_index(keys).sort_index();b=read(R/f'early_600/{name}.csv').set_index(keys).sort_index();assert a.index.is_unique and b.index.is_unique;pd.testing.assert_index_equal(a.index,b.index);fail=[];maximum=0.
 for col in b:
  if col=='sha256':continue
  x,y=a[col],b[col]
  if pd.api.types.is_numeric_dtype(y):
   if col in ['union','common','excluded','n','count','bad','rep','shift'] or pd.api.types.is_integer_dtype(y) or pd.api.types.is_bool_dtype(y):np.testing.assert_array_equal(x,y,err_msg=name+':'+col)
   else:
    np.testing.assert_array_equal(x.isna(),y.isna());xx=x.to_numpy(float);yy=y.to_numpy(float);bad=abs(xx-yy)>1e-11+1e-10*abs(yy)
    for i in np.flatnonzero(bad):fail.append(dict(key=str(a.index[i]),column=col,own=xx[i],reported=yy[i],delta=abs(xx[i]-yy[i]),limit=1e-11+1e-10*abs(yy[i])))
    if np.isfinite(xx).any():maximum=max(maximum,float(np.nanmax(abs(xx-yy))))
  else:np.testing.assert_array_equal(x.fillna('').astype(str),y.fillna('').astype(str),err_msg=col)
 print(name,len(a),'max',maximum,'strict exceedances',len(fail),flush=True)
 if fail:pd.DataFrame(fail).to_csv(P/f'EXCEED600_{name}.csv',index=False,mode='x');raise AssertionError(name)
 return len(a)
def run():
 for name,keys in [('support',K+['side']),('names',K+['ticker']),('ledger',K+['shift']),('blocks',K),('drop',K+['side','day']),('boot',K+['rep'])]:compare(name,keys)
 own=read(P/'frozen600.csv').set_index(K+['shift']).sort_index();primary=read(R/'early_600/frozen.csv').set_index(K+['shift']).sort_index();names=read(P/'names600.csv').set_index(K+['ticker']).sort_index();pd.testing.assert_index_equal(own.index,primary.index)
 maximum=0.
 for key,row in primary.iterrows():
  d=names.loc[key[:3]].d.to_numpy(float);shift=key[3];expected=np.zeros(17) if shift==-1 else d[(np.arange(17)+shift)%17];assert hashlib.sha256(np.asarray(expected,dtype='<f8').tobytes()).hexdigest()==own.loc[key,'sha256']
  vector=row[list(names.loc[key[:3]].index)].to_numpy(float);assert hashlib.sha256(np.asarray(vector,dtype='<f8').tobytes()).hexdigest()==row.sha256;np.testing.assert_allclose(expected,vector,rtol=1e-10,atol=1e-11);maximum=max(maximum,float(abs(expected-vector).max()))
 print('PASS972 own and primary frozen vectors/hashes, exact17name order, max',maximum,flush=True)
if __name__=='__main__':run()
