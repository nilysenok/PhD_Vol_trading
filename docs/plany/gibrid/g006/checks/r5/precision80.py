"""Independent §22 sign resolution on the frozen R5 binary64 forecasts."""
from pathlib import Path
from decimal import Decimal,localcontext
import hashlib,sys
import pandas as pd
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[5];R=ROOT/'docs/plany/gibrid/g006/reserve/r5'
def loss(y,f):
 r=Decimal.from_float(float(y))/Decimal.from_float(float(f));return r-1-r.ln()
def main():
 own_input='--own' in sys.argv;p=pd.read_parquet(HERE/'INDEPENDENT.parquet' if own_input else ROOT/'data/regen/gl3v_gibrid/g006/r5/h22.parquet');rows=[]
 with localcontext() as ctx:
  ctx.prec=80
  for l in ['M','C']:
   if l=='C':
    for k in range(1,17):assert p[f'X{k}_C'].eq(p.T_C).all()
    print('C all16 foreign forecasts equal T_C exactly')
   delta=[]
   for _,r in p.iterrows():
    T=float(r[f'T_{l}']);base=loss(r.rv,T);values=[Decimal(0) if r[f'X{k}_{l}']==T else loss(r.rv,r[f'X{k}_{l}'])-base for k in range(1,17)];delta.append(sum(values,Decimal(0))/16)
   for period in ['all',2,3,4]:
    part=p if period=='all' else p.loc[p.quarter.eq(period)];means=[]
    for ticker,g in part.groupby('ticker'):
     d=sum((delta[i] for i in g.index),Decimal(0))/len(g);means.append(d);rows.append(dict(pair=f'Xmean_T_{l}',period=str(period),ticker=ticker,delta=str(d)))
    rows.append(dict(pair=f'Xmean_T_{l}',period=str(period),ticker='M17',delta=str(sum(means,Decimal(0))/17)))
 own=pd.DataFrame(rows);own.to_csv(HERE/('DECIMAL80_OWN.csv' if own_input else 'DECIMAL80.csv'),index=False);other=pd.read_csv(R/'precision/delta80.csv',dtype=str);key=['pair','period','ticker'];other=other.set_index(key).loc[pd.MultiIndex.from_frame(own[key])].reset_index();maximum=Decimal(0)
 for x,y in zip(own.delta,other.delta):
  x,y=Decimal(x),Decimal(y);assert (x>0)-(x<0)==(y>0)-(y<0);maximum=max(maximum,abs(x-y));assert abs(x-y)<Decimal('1e-10')
 for l in ['M','C']:
  t=own.loc[own.pair.eq(f'Xmean_T_{l}')&own.period.eq('all')];positive=sum(Decimal(x)>0 for x in t.loc[t.ticker.ne('M17'),'delta']);print(l,'positive_names',positive,'SBER',t.loc[t.ticker.eq('SBER'),'delta'].iloc[0],'M17',t.loc[t.ticker.eq('M17'),'delta'].iloc[0])
 print('PASS 144 high-precision signs; max absolute',maximum)
 manifest=pd.read_csv(R/'precision/manifest.csv')
 for row in manifest.itertuples():assert hashlib.sha256((ROOT/row.file).read_bytes()).hexdigest()==row.sha256
 print('PASS precision manifest',len(manifest))
if __name__=='__main__':main()
