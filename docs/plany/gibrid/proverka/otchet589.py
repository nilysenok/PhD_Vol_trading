"""Independent K592 numerical prose and registered diagnostic checks."""
from pathlib import Path
import ast
import numpy as np,pandas as pd
import krug589 as m
R=m.ROOT;P=R/'proverka'
read=lambda p,key:pd.read_csv(p,float_precision='round_trip').set_index(key).sort_index()
def main():
 text=(R/'deep_589/ANALIZ.md').read_text();errors=[]
 def token(value,st):
  if st.replace('.',',').replace('-','−') not in text:errors.append((st,'absent'))
  if f'{value:.{len(st.split(".")[1])}f}'!=st:errors.append((value,st,'rounding'))
 import decision589
 v=read(P/'early_589/validation.csv',['branch','block','h','k']);tr=read(P/'early_589/transfer.csv',['branch','block','h','k']);s=pd.read_csv(P/'early_589/support.csv')
 for branch,year,vals,counts in [('full','2016',[(5,.000744,.002138,.000603,.000390),(22,.000078,.001471,-.000042,.000006),(63,0.,.000103,0.,0.)],[545,103,0]),('T2019','2018',[(5,-.000064,-.000347,-.001453,-.000929),(22,0.,-.000283,0.,0.),(63,0.,-.000644,0.,0.)],[284,0,0])]:
  for (k,dt,dv,da,db),count in zip(vals,counts):
   z=v.loc[(branch,year,22,k)];t=tr.loc[(branch,year,22,k)];assert round(z.model-z.diagonal,6)==dt and round(z.model-z.unbounded,6)==dv and round(t.new5-t.a5,6)==da and round(t.new22-t.a22,6)==db
   assert s[s.branch.eq(branch)&s.h.eq(22)&s.k.eq(k)].changed_r.sum()==count
 scores={n:read(R/f'krug_{n}/REZ.csv',['period','h','pravilo']).m17 for n in (152,588,589)}
 constants=ast.parse((R.parents[2]/'models_v2/gl3v/gibrid/planki_g004.py').read_text());best=next(ast.literal_eval(z.value) for z in constants.body if isinstance(z,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='BEST' for t in z.targets))
 keys=[(period,h) for period in ('full','T2019') for h in m.H];goals=[.292,.469,.678,.207,.293,.310]
 for k in m.K:
  values=[scores[589][period,h,f'H589_P{k}'] for period,h in keys]
  assert all(x<y for x,y in zip(values,best)) and all(x<=y for x,y in zip(values[:3],goals[:3])) and all(x>y for x,y in zip(values[3:],goals[3:]))
 token(scores[589]['T2019',22,'H589_P5'],'0.390265')
 dg=pd.read_csv(R/'deep_589/DELTA_GROUPS.csv',dtype={'key':str},float_precision='round_trip');groups=pd.read_csv(R/'deep_589/GROUPS.csv',dtype={'key':str},float_precision='round_trip')
 for table,rule,counts in [(groups,'H589_P5',[('T2019','ticker',5),('T2019','month',5)]),(dg,'H589_P22',[('full','year',7),('full','ticker',15),('T2019','ticker',11),('T2019','month',7)]),(groups,'H589_P22',[('full','year',4),('full','month',33),('full','ticker',9),('T2019','ticker',4),('T2019','month',4)])]:
  z=table[table.rule.eq(rule)&table.h.eq(22)]
  for period,axis,n in counts:assert z[z.period.eq(period)&z.axis.eq(axis)].dq.lt(0).sum()==n,(rule,period,axis)
 def claim(table,period,axis,key,st):
  z=table[table.rule.eq('H589_P22')&table.h.eq(22)&table.period.eq(period)&table.axis.eq(axis)&table.key.eq(key)];assert len(z)==1;token(z.dq.item(),st)
 for period,st in [('full','0.006977'),('full_bez2022','0.002519'),('T2019','0.007557')]:token(scores[588][period,22,'H588_P22']-scores[589][period,22,'H589_P22'],st)
 claim(dg,'T2019','month','2019-12','-0.007799');claim(dg,'T2019','month','2019-05','0.001311')
 for period,axis,key,st in [('full','shock','many','-0.005937'),('full','shock','rest','0.008265'),('full','year','2022','-0.003613'),('full','year','2023','0.002546'),('T2019','month','2019-12','-0.002032'),('T2019','ticker','MTLR','-0.001437'),('T2019','ticker','SBER','0.000309')]:claim(groups,period,axis,key,st)
 token(scores[152]['full',22,'H152_P22']-scores[589]['full',22,'H589_P22'],'0.000887');token(scores[152]['T2019',22,'H152_P22']-scores[589]['T2019',22,'H589_P22'],'0.001165')
 token(scores[152]['full_bez2022',22,'H152_P22'],'0.501325');token(scores[589]['full_bez2022',22,'H589_P22'],'0.504356')
 summary={n:read(R/f'deep_{n}/SUMMARY.csv',['rule','period','h']) for n in (588,589)};z=summary[589].loc[('H589_P22','full',22)];old=summary[588].loc[('H588_P22','full',22)]
 token((old.rmse-z.rmse)*10000,'0.01363');token((z.mae-old.mae)*10000,'0.06405');token((z.rmse-z.rmse0)*10000,'-0.00326');token((z.mae-z.mae0)*10000,'0.09906');token((z['mean']/z.mean0-1)*100,'0.30');token((z.lrv/z.lrv0-1)*100,'2.26')
 dm=read(P/'SUMMARY_589.csv',['rule','period','h']).loc[('H589_P22','full',22)];token(dm.p2,'0.200670');token(dm.p2_hln,'0.204993');token(dm.p_boot,'0.0885')
 for period,expected,total in [('full',14367,39488),('T2019',777,4284)]:
  p=m.storage.read_registered(m.DATA/f'krug_589/H589_P22_{period}_h22.parquet');diff=p.H589_P22.to_numpy()-p.H152_P22.to_numpy();assert len(p)==total and (diff!=0).sum()==expected and (diff>=0).all()
 p=m.storage.read_registered(m.DATA/'krug_589/H589_P63_T2019_h22.parquet');np.testing.assert_array_equal(p.H589_P63,p.H152_P22)
 div=pd.read_csv(P/'DIVIDEND_589.csv').set_index(['period','h','rule','positive']);token(div.loc[('full',22,'H589_P22',1),'dq'],'0.000008');token(div.loc[('T2019',22,'H589_P22',1),'dq'],'0.000001')
 assert not errors,errors
 print('PASS all numerical589 ANALIZ claims, initial/max distinction, exact positive counts, gates and source-invariant transfer limitations',flush=True)
if __name__=='__main__':main()
