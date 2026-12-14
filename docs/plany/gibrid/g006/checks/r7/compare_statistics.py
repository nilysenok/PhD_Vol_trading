"""Independent comparison of every registered R7 aggregate and strict criterion."""
from pathlib import Path
from decimal import Decimal,localcontext
import pandas as pd
from independent import PREC
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[5];OUT=ROOT/'docs/plany/gibrid/g006/reserve/r7/out';ZERO=Decimal('1e-55')
def sg(x):return 0 if abs(x)<=ZERO else int(x>0)-int(x<0)
def main():
 count=0;maximum=Decimal(0)
 with localcontext() as ctx:
  ctx.prec=PREC
  for ownfile,otherfile,keys,numeric,flags in [
   ('SCORES.csv','scores.csv',['anchor','scale','quarter','rule'],['total','day','within'],[]),
   ('CONTRASTS.csv','contrasts.csv',['anchor','scale','quarter','contrast','part','ticker'],['gain'],[]),
   ('PROJECTION.csv','projection.csv',['anchor','quarter','contrast','part','ticker'],['delta'],[]),
   ('CONCENTRATION.csv','concentration.csv',['anchor','scale','quarter','contrast','part'],['top_share','sum_abs'],[]),
   ('TESTS.csv','tests.csv',['anchor','scale','contrast','part'],['gain','quarters','names'],['passed']),
   ('HYPOTHESES.csv','hypotheses.csv',['hypothesis','anchor'],[],['supported','passed'])]:
   own=pd.read_csv(HERE/ownfile,dtype=str,keep_default_na=False).set_index(keys);other=pd.read_csv(OUT/otherfile,dtype=str,keep_default_na=False).set_index(keys)
   if ownfile=='SCORES.csv':
    extra=set(own.index)-set(other.index);assert len(extra)==16 and all(key[3]=='Xmean' for key in extra)
    for key in extra:
     for part in ['total','day','within']:assert abs(Decimal(own.loc[key,part])-sum((Decimal(own.loc[key[:3]+(f'X{k:02}',),part]) for k in range(1,17)),Decimal(0))/16)<=ZERO
    own=own.loc[other.index]
   assert not own.index.duplicated().any() and not other.index.duplicated().any();assert set(own.index)==set(other.index),(ownfile,len(own),len(other));other=other.loc[own.index]
   for field in numeric:
    for x,y in zip(own[field],other[field]):
     x,y=Decimal(x),Decimal(y);error=abs(x-y);assert error<=Decimal('1e-10')*max(1,abs(x),abs(y)),(ownfile,field,x,y);maximum=max(maximum,error);count+=1
     if field in ['quarters','names']:assert x==y
     if ownfile in ['CONTRASTS.csv','PROJECTION.csv','TESTS.csv']:assert sg(x)==sg(y),(ownfile,field,x,y)
   for field in flags:assert own[field].to_list()==other[field].to_list();count+=len(own)
   print('PASS',ownfile,'rows',len(own),flush=True)
  s=pd.read_csv(HERE/'SCORES.csv',dtype=str).set_index(['anchor','scale','quarter','rule']);registry=pd.read_csv(OUT/'registry.csv',dtype=str);assert len(registry)==88
  for row in registry.itertuples():
   x=Decimal(s.loc[(row.anchor,row.scale,'0',row.rule),'total']);y=Decimal(row.total);error=abs(x-y);assert error<=Decimal('1e-10')*max(1,abs(x),abs(y));maximum=max(maximum,error);assert (row.repeat=='True')==(row.anchor=='K14' and row.rule in ['V','I']);count+=2
  print('REGISTRY PASS88, numeric_and_flag_cells',count,'max_absolute',maximum,flush=True)
  t=pd.read_csv(HERE/'TESTS.csv',dtype=str);focus=t.loc[t.scale.eq('clip')&t.contrast.eq('V_A')&t.part.isin(['total','within'])];print('CLIP V_A',focus.to_string(index=False),flush=True);print(pd.read_csv(HERE/'HYPOTHESES.csv').to_string(index=False),flush=True)
if __name__=='__main__':main()
