"""Audit only registered numerical claims in the published 574 analysis."""
from pathlib import Path
import pandas as pd
r=Path(__file__).resolve().parents[1];p=r/'proverka'
text=(r/'deep_574/ANALIZ.md').read_text().replace('−','-')
def check(value,s):
 assert s.replace('.',',') in text,(s,'claim absent')
 assert f'{value:.{len(s.split(".")[1])}f}'==s,(value,s)
def read(file,key):return pd.read_csv(file).set_index(key).sort_index()
v=read(p/'early_574/validation.csv',['branch','block','h','k'])
c=read(p/'early_574/calibration.csv',['branch','block','h','k'])
for branch,year,n,high,prob,brier,qbrier,dT,dF in [('full','2016',3910,82,'0.099425','0.027562','0.026677','-0.001199','0.006240'),('T2019','2018',3944,172,'0.100027','0.045151','0.044806','-0.001763','0.002348')]:
 z=c.loc[(branch,year,22,5)];assert z.n==n and z.high==high
 check(z.p,prob);check(z.brier,brier);check(z.brier_t,qbrier)
 a=v.loc[(branch,year,22,22)];check(a.model-a.diagonal,dT);check(a.model-a.v0,dF)
for branch,year,value,sgn in [('full','2016','0.008103',1),('T2019','2018','0.000783',-1)]:
 a=v.loc[(branch,year,22,63)];check(sgn*(a.model-a.v0),value)
assert not pd.read_csv(p/'ADMISSION_574.csv').passed.any()
print('PASS early text and Brier',flush=True)
rez=lambda n:read(r/f'krug_{n}/REZ.csv',['period','h','pravilo']).m17
s=rez(574);old=rez(573)
for h,target,sign in [(1,'0.019710',-1),(5,'0.008303',1),(22,'0.027207',1)]:check(sign*(s['T2019',h,'H574_P22']-old['T2019',h,'H573_P22']),target)
for k in (5,22,63):
 assert s['full',5,f'H574_P{k}']<=.469 and s['full',22,f'H574_P{k}']<=.678
 d=read(r/'deep_574/SUMMARY.csv',['rule','period','h']);assert d.loc[(f'H574_P{k}','T2019',22),'dq']>0
z=pd.read_csv(r/'deep_574/DELTA_GROUPS.csv',dtype={'key':str});d=z[(z.rule=='H574_P22')&(z.period=='T2019')&(z.h==22)]
for axis,n in [('month',7),('ticker',8)]:assert d[d.axis==axis].dq.lt(0).sum()==n
for key,value in [('2019-12','0.029950'),('MTLR','0.015150'),('SBER','-0.002478')]:check(d.loc[d.key==key,'dq'].item(),value)
check(-d.loc[d.key=='rest','dq'].item(),'0.017544')
for key in ('single','few','many'):assert d.loc[d.key==key,'dq'].item()>0
full=z[(z.rule=='H574_P22')&(z.period=='full')&(z.h==22)&(z.axis=='shock')];assert list(full.loc[full.dq<0,'key'])==['many']
g=read(r/'deep_574/GROUPS.csv',['rule','period','h','key'])
for key in ('single','few','many','rest'):assert g.loc[('H574_P22','T2019',22,key),'dq']>0
full=g.loc[('H574_P22','full',22)]
for axis,n in [('year',6),('month',54),('ticker',10)]:
 table=pd.read_csv(r/'deep_574/GROUPS.csv',dtype={'key':str})
 table=table[(table.rule=='H574_P22')&(table.period=='full')&(table.h==22)&(table.axis==axis)]
 assert table.dq.lt(0).sum()==n
 if axis=='year':assert table.loc[table.dq.idxmin(),'key']=='2022' and table.loc[table.dq.idxmax(),'key']=='2020'
test=pd.read_csv(r/'deep_574/GROUPS.csv',dtype={'key':str});test=test[(test.rule=='H574_P22')&(test.period=='T2019')&(test.h==22)]
assert test[test.axis=='ticker'].dq.lt(0).sum()==5 and test[test.axis=='month'].dq.lt(0).sum()==3
summary=read(r/'deep_574/SUMMARY.csv',['rule','period','h'])
for period,rmse,mae in [('T2019','0.02628','0.04019'),('full','3.09798','1.46162')]:
 a=summary.loc[('H574_P22',period,22)];check((a.rmse-a.rmse0)*10000,rmse);check((a.mae-a.mae0)*10000,mae)
a=summary.loc[('H574_P22','full',22)]
check(s['full_bez2022',22,'H574_P22'],'0.503331')
import numpy as np
import krug574 as model
base=pd.read_parquet(model.DATA/'krug_574/H574_P22_full_h22.parquet',columns=['ticker','date','rv','H152_P22'])
no2022=base[base.date.dt.year!=2022]
ratio=no2022.rv/no2022.H152_P22
base_loss=(ratio-np.log(ratio)-1).groupby(no2022.ticker).mean().mean()
check(base_loss,'0.501325')
check(-a.dq,'0.00928')
# Base no-2022 loss equals model minus retained-baseline advantage.
without=summary.loc[('H574_P22','full_bez2022',22)] if ('H574_P22','full_bez2022',22) in summary.index else None
check(a['mean']/a.mean0,'1.03124');check(a.lrv/a.lrv0,'1.19600')
dm=read(p/'SUMMARY_574.csv',['rule','period','h']).loc[('H574_P22','full',22)]
check(dm.p2,'0.223769');check(dm.p2_hln,'0.228203');check(dm.p_boot,'0.1056')
print('PASS evaluation text, signs, groups and rounding',flush=True)
