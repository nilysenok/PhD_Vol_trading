"""Verify already published K574 claims; no new model evaluations."""
from pathlib import Path
import pandas as pd
r=Path(__file__).resolve().parents[1];p=r/'proverka'
text=(r/'deep_571/ANALIZ.md').read_text().replace('−','-')
def check(value,s):
 assert s.replace('.',',') in text,(s,'claim absent')
 digits=len(s.split('.')[1]);assert f'{value:.{digits}f}'==s,(value,s)
def read(file,keys):return pd.read_csv(file).set_index(keys)
v=read(p/'early_571/validation.csv',['branch','block','h','k'])
gate=read(p/'ADMISSION_571.csv',['h','k']);assert not gate.passed.any()
for branch,year,vals,ctrl in [('full','2016',['0.002383','0.006032','0.002502'],'0.002584'),('T2019','2018',['0.002898','0.005348','0.004090'],'0.004506')]:
 for k,s in zip((5,22,63),vals):
  a=v.loc[(branch,year,22,k)];check(a.model-a.v0,s)
  if k==5:check(a.diagonal-a.model,ctrl)
assert v.xs(('full','2016'),level=['branch','block']).model.gt(v.xs(('full','2016'),level=['branch','block']).v0).all()
a=v.loc[('T2019','2018',5,63)];check(a.v0-a.model,'0.001096');check(a.model-a.diagonal,'0.000388')
d=read(p/'early_571/diagnostics.csv',['branch','h','k','ticker'])
for branch,expected in [('full',3664),('T2019',3807)]:
 for k in (5,63):assert d.xs((branch,22,k)).available.sum()==expected
assert d.xs(('full',22,22)).available.sum()==3175
assert d.xs(('T2019',22,22)).available.sum()==3423
assert gate.loc[(22,63),'full_positive']==10 and gate.loc[(22,63),'T2019_positive']==11
print('PASS published early claims',flush=True)
rez=lambda n:read(r/f'krug_{n}/REZ.csv',['period','h','pravilo']).m17
scores,old=rez(571),rez(570)
for period,s in [('full','0.000569'),('T2019','-0.001542'),('full_bez2022','0.000357')]:check(scores[period,22,'H571_P22']-old[period,22,'H570_P22'],s)
assert (scores['full',22,'H571_P5']-old['full',22,'H570_P22'])*(scores['full_bez2022',22,'H571_P5']-old['full_bez2022',22,'H570_P22'])<0
z=pd.read_csv(r/'deep_571/DELTA_GROUPS.csv',dtype={'key':str})
for period,counts,claims in [('T2019',dict(ticker=14,month=11,state=5),{'2019-03':'-0.000448','HYDR':'-0.000595','single':'-0.000796'}),('full',dict(ticker=2,year=4,month=49),{'2020-02':'0.000208'})]:
 d=z[(z.period==period)&(z.rule=='H571_P22')&(z.h==22)]
 for axis,n in counts.items():assert int(d.loc[d.axis==axis,'dq'].lt(0).sum())==n
 for key,s in claims.items():check(d.loc[d.key==key,'dq'].item(),s)
summary=read(r/'deep_571/SUMMARY.csv',['rule','period','h']);d=summary.loc[('H571_P22','full',22)]
check(summary.loc[('H571_P22','T2019',22),'dq'],'0.01328')
check((d.rmse-d.rmse0)*10000,'2.858');check((d.mae-d.mae0)*10000,'1.455')
check(d['mean']/d.mean0,'1.02859');check(d.lrv/d.lrv0,'1.19219')
g=read(r/'deep_571/GROUPS.csv',['rule','period','h','key'])
for key,s in [('many','-0.026138'),('rest','0.027554'),('up','-0.007411')]:check(g.loc[('H571_P22','full',22,key),'dq'],s)
check(g.loc[('H571_P22','full',22,'up'),'dmse'],'0.000003371')
dm=read(p/'SUMMARY_571.csv',['rule','period','h']).loc[('H571_P22','full',22)]
check(dm.p2,'0.224221');check(dm.p2_hln,'0.228658');check(dm.p_boot,'0.1066')
print('PASS published evaluation claims and rounding',flush=True)
