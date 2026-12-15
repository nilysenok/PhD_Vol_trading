"""K593 early comparisons of independently frozen data, no evaluation outcomes."""
from pathlib import Path
import numpy as np,pandas as pd
R=Path(__file__).resolve().parents[1];P=R/'proverka';OUT=P/'early_590'
KEY=['branch','block','h','k'];PROJKEY=['cut','h','k','ticker']
def read(path):return pd.read_csv(path,float_precision='round_trip')
def compare(name,keys,reported=None):
 a=read(OUT/(name+'.csv'));b=read(R/'early_590'/((reported or name)+'.csv'))
 if 'anchor' in a:a['anchor']=a.anchor.astype(str).str.replace('A','',regex=False).astype(int)
 a=a.set_index(keys).sort_index();b=b.set_index(keys).sort_index()
 assert a.index.is_unique and b.index.is_unique,(name,len(a),len(b));pd.testing.assert_index_equal(a.index,b.index)
 assert not set(b)-set(a),(name,set(b)-set(a));maximum=0.;failed=[]
 for col in b:
  x,y=a[col],b[col]
  if pd.api.types.is_numeric_dtype(y):
   if col in ['mask','ready','nx','n','dates','active','flips','clips','distinct','changed_r','eligible','available','sign','outer_p','outer_v','outer_t'] or pd.api.types.is_integer_dtype(y):np.testing.assert_array_equal(x,y,err_msg=name+':'+col)
   else:
    np.testing.assert_array_equal(x.isna(),y.isna())
    xx,yy=x.to_numpy(float),y.to_numpy(float);bad=abs(xx-yy)>1e-14+1e-12*abs(yy)
    for i in np.flatnonzero(bad):failed.append(dict(key=str(a.index[i]),column=col,own=xx[i],reported=yy[i],delta=abs(xx[i]-yy[i]),limit=1e-14+1e-12*abs(yy[i])))
    if np.isfinite(xx).any():maximum=max(maximum,float(np.nanmax(abs(xx-yy))))
  else:np.testing.assert_array_equal(x.fillna('').astype(str),y.fillna('').astype(str),err_msg=col)
 print(name,len(a),'max',maximum,'strict exceedances',len(failed),flush=True)
 if failed:pd.DataFrame(failed).to_csv(P/f'EXCEED_EARLY_590_{name}.csv',index=False,mode='x');raise AssertionError(name)
 return len(a)
if __name__=='__main__':
 for name,key,report in [('proj',PROJKEY,'PROJ'),('validation',KEY,None),('unbounded',KEY,None),('transfer',KEY,None),('controls',KEY+['method','anchor'],'CONTROLS'),('support',['branch','h','k','ticker'],None),('diagnostics',['branch','h','k','ticker'],None),('decomposition',['branch','h','rule'],None),('bits',['end','ticker'],'BITS')]:compare(name,key,report)
 print('PASS all early K593 published tables')
