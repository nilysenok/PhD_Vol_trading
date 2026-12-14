"""Independent R5 replay; Decimal70 losses and registered 17-name controls."""
from pathlib import Path
from decimal import Decimal,localcontext
import sys,json,hashlib
import numpy as np
import pandas as pd
from independent import predict,r3,r4,NAMES,RULES,frac,exactsum,clipped
from admission import inputs
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[5];DOC=ROOT/'docs/plany/gibrid';PRIMARY=['T_D','B_D','B_ZG','T_ZG','A_T','Xmean_T'];SECONDARY=['B_T','A_D','D_ZG'];CONTRAST={f'{a}_{b}_{l}':(f'{a}_{l}',f'{b}_{l}') for l in ['M','C'] for a,b in (x.split('_') for x in PRIMARY+SECONDARY)};CONTRAST.update({f'{v}_C_{v}_M':(f'{v}_C',f'{v}_M') for v in ['B','T','D']});PRIMARYCOL=[f'{p}_{l}' for l in ['M','C'] for p in PRIMARY]
def loss(y,p):
 r=Decimal.from_float(float(y))/Decimal.from_float(float(p));return r-1-r.ln()

def aggregate(p):
 summary=[];names=[];ident=Decimal(0)
 with localcontext() as ctx:
  ctx.prec=70;score={rule:[loss(y,v) for y,v in zip(p.rv,p[rule])] for rule in RULES}
  for l in ['M','C']:score[f'Xmean_{l}']=[sum((score[f'X{k}_{l}'][i] for k in range(1,17)),Decimal(0))/16 for i in range(len(p))]
  delta={pair:[a-b for a,b in zip(score[left],score[right])] for pair,(left,right) in CONTRAST.items()}
  for l in ['M','C']:delta[f'Xmean_T_{l}']=[sum((score[f'X{k}_{l}'][i]-score[f'T_{l}'][i] for k in range(1,17)),Decimal(0))/16 for i in range(len(p))]
  for l in ['M','C']:
   for i,z in enumerate(p.Z):
    bt=score[f'B_{l}'][i]-score[f'T_{l}'][i];ident=max(ident,abs(delta[f'B_ZG_{l}'][i]-int(z)*bt),abs(delta[f'T_ZG_{l}'][i]+int(not z)*bt))
  assert ident<Decimal('1e-10');print('POSTROW IDENTITIES PASS max',ident,flush=True)
  for period in ['all',2,3,4]:
   ix=p.index if period=='all' else p.index[p.quarter.eq(period)];block=p.loc[ix];count=block.groupby('ticker').size().to_dict();weights=[Decimal(1)/(17*count[t]) for t in block.ticker]
   def avg(values):return sum((w*values[i] for w,i in zip(weights,ix)),Decimal(0))
   row=dict(period=str(period),n=len(ix),Z=float(sum((w*int(z) for w,z in zip(weights,block.Z)),Decimal(0))))
   for l in ['M','C']:
    changed=block[f'T_{l}'].ne(block[f'B_{l}']);row[f'changed_in_{l}']=float(sum((w*int(c and z) for w,c,z in zip(weights,changed,block.Z)),Decimal(0)));row[f'changed_out_{l}']=float(sum((w*int(c and not z) for w,c,z in zip(weights,changed,block.Z)),Decimal(0)))
   row.update({name:float(avg(values)) for name,values in score.items()});row.update({name:float(avg(values)) for name,values in delta.items()})
   for l in ['M','C']:
    bt=delta[f'B_T_{l}'];assert abs(avg(delta[f'B_ZG_{l}'])-avg([int(z)*v for z,v in zip(p.Z,bt)]))<Decimal('1e-10');assert abs(avg(delta[f'T_ZG_{l}'])+avg([int(not z)*v for z,v in zip(p.Z,bt)]))<Decimal('1e-10')
   summary.append(row)
   for ticker,g in block.groupby('ticker'):
    r=dict(period=str(period),ticker=ticker,n=len(g));r.update({name:float(sum((delta[name][i] for i in g.index),Decimal(0))/len(g)) for name in PRIMARYCOL});names.append(r)
 return pd.DataFrame(summary),pd.DataFrame(names),score

def criteria(s,names):
 rows=[]
 for group,pairs in {'A':['T_D','B_D'],'B':['B_ZG','T_ZG'],'C':['A_T','Xmean_T']}.items():
  group_rows=[]
  for l in ['M','C']:
   for pair in pairs:
    col=f'{pair}_{l}';gain=float(s.loc[s.period.eq('all'),col].iloc[0]);nq=int(s.loc[~s.period.eq('all'),col].gt(0).sum());positive_names=int(names.loc[names.period.eq('all'),col].gt(0).sum());passed=gain>0 and nq>=2 and (positive_names>=9 if pair=='Xmean_T' else True);group_rows.append(dict(group=group,level=l,pair=pair,gain=gain,positive_quarters=nq,positive_names=positive_names,passed_component=passed))
  passed=all(row['passed_component'] for row in group_rows)
  for row in group_rows:row['passed']=passed;rows.append(row)
 return pd.DataFrame(rows)

def direct_foreign(p,history,names,score):
 maximum=Decimal(0)
 with localcontext() as ctx:
  ctx.prec=70
  for quarter,block in p.groupby('quarter'):
   tau=pd.Timestamp(2018,3*quarter-2,1);h=history.loc[history.date.lt(tau)&history.tp.lt(tau)];widths={name:[] for name in names};groups={};own={};zs=[]
   for _,r in h.iterrows():
    z=frac(r.rv)/frac(r.F);s=int(r.F>r.G)-int(r.F<r.G);zs.append(z);groups.setdefault(s,[]).append(z);own.setdefault((s,r.ticker),[]).append(z);widths[r.ticker].append(r4.geometry(r)[4])
   alld=[d for values in widths.values() for d in values];a=sum(alld,Decimal(0))/len(alld) if alld else Decimal(0);amp={j:(sum(v,Decimal(0))+17*a)/(len(v)+17) for j,v in widths.items()};c=(exactsum(zs)+17)/(len(zs)+17);cache={}
   for i,row in block.iterrows():
    key=(row.ticker,row.s)
    if key not in cache:
     v=groups.get(row.s,[]);o=own.get((row.s,row.ticker),[]);cache[key]=(exactsum(o)+17*(exactsum(v)+17)/(len(v)+17))/(len(o)+17)
    for l,scale in [('M',cache[key]),('C',c)]:
     mean=r4.dec(frac(row.F)*scale);lo=r4.dec(frac(row.L0));hi=r4.dec(frac(row.U0));values=[loss(row.rv,float(max(lo*(-amp[j]).exp(),min(hi,mean)))) for j in names if j!=row.ticker];direct=sum(values,Decimal(0))/16;error=abs(direct-score[f'Xmean_{l}'][i]);maximum=max(maximum,error);assert error<Decimal('1e-10')
 print('DIRECT FOREIGN NAMES LOSS AVERAGE PASS max',maximum,flush=True)

def independent():
 permit=json.loads((HERE/'ADMISSION.json').read_text());assert permit['status']=='PASS_VAL2018_OFFLINE';names=permit['tickers'];raw,cal,manifest=inputs();query,facts=r3.join_quotes(raw);history=query.merge(facts[['ticker','date','tp','rv']],on=['ticker','date'],validate='one_to_one');query=query.loc[query.date.dt.quarter.ge(2)].reset_index(drop=True);p=predict(query,history,names);print('PREDICTIONS BUILT',len(p),flush=True)
 for quarter,tau in [(2,'2018-04-01'),(3,'2018-07-01'),(4,'2018-10-01')]:
  q=query.loc[query.date.dt.quarter.eq(quarter)].reset_index(drop=True);baseline=p.loc[p.quarter.eq(quarter)].reset_index(drop=True);cut=history.loc[history.date.lt(tau)&history.tp.lt(tau)].reset_index(drop=True);pd.testing.assert_frame_equal(baseline,predict(q,cut,names),check_exact=True);changed=history.copy();changed.loc[~(changed.date.lt(tau)&changed.tp.lt(tau)),'rv']=99999.;pd.testing.assert_frame_equal(baseline,predict(q,changed,names),check_exact=True);first=q.date.eq(q.date.min());pd.testing.assert_frame_equal(baseline.loc[first].reset_index(drop=True),predict(q.loc[first].reset_index(drop=True),cut,names),check_exact=True);print('PREFIX PASS',quarter,len(cut),len(q),flush=True)
 p=p.merge(facts,on=['ticker','date'],validate='one_to_one');p['weight']=1/(17*p.groupby('ticker').ticker.transform('size'));p['quarter_weight']=1/(17*p.groupby(['quarter','ticker']).ticker.transform('size'));old=pd.read_parquet(HERE.parent/'r4/INDEPENDENT.parquet',columns=['ticker','date','M0','B','D','dbar']);m=p.merge(old,on=['ticker','date'],validate='one_to_one')
 for x,y in [('M','M0'),('B_M','B'),('D_M','D'),('t','dbar')]:np.testing.assert_array_equal(m[x],m[y])
 print('R4 EXACT REPEATS PASS M/B_M/D_M/t',flush=True);p.to_parquet(HERE/'INDEPENDENT.parquet',index=False);s,n,score=aggregate(p);direct_foreign(p,history,names,score);s.to_csv(HERE/'SUMMARY.csv',index=False);n.to_csv(HERE/'BY_NAME.csv',index=False);criteria(s,n).to_csv(HERE/'CRITERIA.csv',index=False);return p,s,n

def compare(p,s,n):
 path=ROOT/'data/regen/gl3v_gibrid/g006/r5/h22.parquet';a=pd.read_parquet(path);keys=['ticker','date'];a=a.sort_values(keys).reset_index(drop=True);p=p.sort_values(keys).reset_index(drop=True);pd.testing.assert_frame_equal(a[keys+['tp','rv']],p[keys+['tp','rv']],check_exact=True);exact=['quarter','s','N','n','Ni','Nall','Z']+NAMES+['L0','U0','L1'];relative=RULES+['M','C'];absolute=['d','a','t','weight','quarter_weight'];maxrel=maxabs=0.
 for col in exact:np.testing.assert_array_equal(a[col],p[col],err_msg=col)
 for col in relative:np.testing.assert_allclose(a[col],p[col],rtol=1e-12,atol=0,err_msg=col);maxrel=max(maxrel,float(np.max(np.abs((a[col]-p[col])/p[col]))))
 for col in absolute:np.testing.assert_allclose(a[col],p[col],rtol=0,atol=1e-10,err_msg=col);maxabs=max(maxabs,float(np.max(np.abs(a[col]-p[col]))))
 target=DOC/'g006/reserve/r5';b=pd.read_csv(target/'summary.csv',dtype={'period':str},float_precision='round_trip').set_index('period').loc[s.period].reset_index();aggmax=0.
 for col in s.columns:
  if col=='period':continue
  np.testing.assert_allclose(b[col],s[col],rtol=0,atol=1e-10,err_msg=col);aggmax=max(aggmax,float(np.max(np.abs(b[col]-s[col]))))
 sign_source=target/'precision' if '--precision-signs' in sys.argv else target
 keys=['period','ticker'];b=pd.read_csv(sign_source/'names.csv',dtype={'period':str},float_precision='round_trip').set_index(keys).loc[pd.MultiIndex.from_frame(n[keys])].reset_index();namemax=0.
 for col in ['n']+PRIMARYCOL:np.testing.assert_allclose(b[col],n[col],rtol=0,atol=1e-10,err_msg=col);namemax=max(namemax,float(np.max(np.abs(b[col]-n[col]))));np.testing.assert_array_equal(b[col].gt(0),n[col].gt(0),err_msg=col+' sign')
 tests=pd.read_csv(sign_source/'tests.csv');assert len(tests)==12
 check=criteria(s,n)
 for row in check.itertuples():
  actual=tests.loc[tests.pair.eq(row.pair+'_'+row.level)].iloc[0];assert abs(actual.gain-row.gain)<1e-10 and actual.positive_quarters==row.positive_quarters and bool(actual.passed)==row.passed_component
  if row.pair=='Xmean_T':assert actual.positive_names==row.positive_names
 registry=pd.read_csv(target/'registry.csv');assert len(registry)==44
 for row in registry.itertuples():assert abs(row.score-float(s.loc[s.period.eq('all'),row.rule].iloc[0]))<1e-10
 if '--precision-signs' in sys.argv:
  ps=pd.read_csv(sign_source/'summary.csv',dtype={'period':str},float_precision='round_trip').set_index('period').loc[s.period].reset_index()
  for col in PRIMARYCOL:np.testing.assert_array_equal(ps[col].gt(0),s[col].gt(0),err_msg=col+' quarter sign')
 print('TESTS PASS 12 primary contrasts; REGISTRY PASS 44 scores; sign_source',sign_source,flush=True)
 print('AUTHOR PASS exact columns',len(exact),'relative columns',len(relative),'absolute columns',len(absolute),'max_relative',maxrel,'max_absolute_fields',maxabs,'aggregate_cells',4*(len(s.columns)-1),'aggregate_max',aggmax,'name_cells',68*(len(PRIMARYCOL)+1),'name_max',namemax,flush=True);print(criteria(s,n).to_string(index=False),flush=True);print('OUTPUT SHA256',hashlib.sha256(path.read_bytes()).hexdigest(),flush=True)
if __name__=='__main__':
 if '--compare-only' in sys.argv:p=pd.read_parquet(HERE/'INDEPENDENT.parquet');s=pd.read_csv(HERE/'SUMMARY.csv',dtype={'period':str},float_precision='round_trip');n=pd.read_csv(HERE/'BY_NAME.csv',dtype={'period':str},float_precision='round_trip')
 elif '--aggregate-only' in sys.argv:
  p=pd.read_parquet(HERE/'INDEPENDENT.parquet');s,n,score=aggregate(p);s.to_csv(HERE/'SUMMARY.csv',index=False);n.to_csv(HERE/'BY_NAME.csv',index=False);criteria(s,n).to_csv(HERE/'CRITERIA.csv',index=False)
 else:p,s,n=independent()
 if '--independent-only' not in sys.argv:compare(p,s,n)
