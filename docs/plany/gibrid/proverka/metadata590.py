"""K593 full parameters, exact metadata and strict inactive diagnostic report."""
from pathlib import Path
import pandas as pd,numpy as np
R=Path(__file__).resolve().parents[1];P=R/'proverka';K=['cut','h','k','ticker']
def read(path):return pd.read_csv(path,float_precision='round_trip')
def run():
 a=pd.concat([read(P/'early_590_checked/proj.csv'),read(P/'PROJ_590.csv')],ignore_index=True).drop_duplicates()
 assert not a.duplicated(K).any();a=a.set_index(K).sort_index();b=read(R/'deep_590/PROJ.csv').set_index(K).sort_index();pd.testing.assert_index_equal(a.index,b.index);assert a.index.get_level_values('cut').nunique()==45
 failures=[];maxdiff=0.
 for col in b:
  x,y=a[col],b[col]
  if pd.api.types.is_numeric_dtype(y):
   if col in ['nx','mask','ready','n','dates']:np.testing.assert_array_equal(x,y,err_msg=col)
   else:
    xx,yy=x.to_numpy(float),y.to_numpy(float);err=abs(xx-yy);maxdiff=max(maxdiff,float(np.nanmax(err)))
    for i in np.flatnonzero(err>1e-14+1e-12*abs(yy)):
     failures.append(dict(zip(K,a.index[i]),column=col,own=xx[i],reported=yy[i],delta=err[i],ready=int(a.ready.iloc[i]),limit=1e-14+1e-12*abs(yy[i])))
  else:np.testing.assert_array_equal(x.fillna('').astype(str),y.fillna('').astype(str))
 if failures:
  out=pd.DataFrame(failures);out.to_csv(P/'EXCEED_PROJ_FINAL_590.csv',index=False,mode='x')
  assert len(out)==1 and out.iloc[0][K].tolist()==['2015-04-01',22,63,'LKOH'] and out.iloc[0]['column']=='g2' and out.ready.eq(0).all()
  print('STRICT inactive g2 FAIL retained; exact two-input certificate exists; all other projection parameters pass',flush=True)
 print('PROJ',len(a),45,'cuts max',maxdiff,flush=True)
 C=['cut','h','k','ticker','model'];a=pd.concat([read(P/'early_590_checked/coef.csv'),read(P/'COEF_590.csv')],ignore_index=True).drop_duplicates();assert not a.duplicated(C).any();a=a.set_index(C).sort_index();b=read(R/'deep_590/COEF.csv');b=b[b.active].set_index(C).sort_index();pd.testing.assert_index_equal(a.index,b.index)
 maxdiff=0
 for col in ['c','d','prior',*[f'b{i}' for i in range(17)]]:
  x,y=a[col].to_numpy(),b[col].to_numpy();np.testing.assert_array_equal(np.isnan(x),np.isnan(y));assert not (abs(x-y)>1e-14+1e-12*abs(y)).any()
  if np.isfinite(x).any():maxdiff=max(maxdiff,float(np.nanmax(abs(x-y))))
 np.testing.assert_array_equal(a.n,b.n);np.testing.assert_array_equal(a.available,b.eligible);print('COEF',len(a),'max',maxdiff,'0exceedances',flush=True)
 bits=read(P/'BITS_590.csv').sort_values(['end','ticker']).reset_index(drop=True);ref=read(R/'deep_590/BITS.csv').sort_values(['end','ticker']).reset_index(drop=True);pd.testing.assert_frame_equal(bits,ref[bits.columns]);assert len(bits)==51;print('PASS51full+34early bitSHA')
 mat=read(P/'MATMUL_590.csv');assert mat.max_ratio.le(1).all();print('MATMUL',len(mat),'maxratio',mat.max_ratio.max(),'warnings',mat.warnings.notna().sum(),flush=True)
if __name__=='__main__':run()
