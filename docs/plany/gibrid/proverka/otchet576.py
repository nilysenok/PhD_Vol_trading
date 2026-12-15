"""Verify only claims registered and published in K579 ANALIZ."""
from pathlib import Path
import pandas as pd
import numpy as np
R=Path(__file__).resolve().parents[1];P=R/'proverka'
text=(R/'deep_576/ANALIZ.md').read_text().replace('−','-')
def token(v,s):
 assert s.replace('.',',') in text,(s,'claim absent')
 assert f'{v:.{len(s.split(".")[1])}f}'==s,(v,s)
def read(file,keys):return pd.read_csv(file,float_precision='round_trip').set_index(keys).sort_index()
v=read(P/'early_576/validation.csv',['branch','block','h','k'])
co=pd.read_csv(P/'early_576/coef.csv',float_precision='round_trip')
for cut,targets in [('2016-01-01',['-0.356914','0.019676','-0.082555']),('2018-01-01',['-0.206495','0.006040','0.032330'])]:
 z=co[(co.cut==cut)&(co.h==22)&(co.k==5)&(co.model=='P')]
 assert len(z)==17 and z.b5.lt(0).all()
 for col,s in zip(('b5','b6','b7'),targets):token(z[col].mean(),s)
caps=pd.read_csv(P/'CAPS_EARLY_576.csv')
assert caps.n.sum()==102 and caps.limited.sum()==0 and caps.max_change.eq(0).all()
for branch,year,values in [('full','2016',['0.000690','0.000337','-0.000300']),('T2019','2018',['0.001915','0.003042','0.004282'])]:
 for k,s in zip((5,22,63),values):
  a=v.loc[(branch,year,22,k)];value=a.model-a.diagonal
  # Gains in prose have an unsigned magnitude.
  token(-value if s.startswith('-') else value,s.lstrip('-'))
 assert v.loc[(branch,year,22,5),'model']>v.loc[(branch,year,22,5),'v0'] if branch=='full' else True
for k in (5,22,63):
 a=v.loc[('full','2016',22,k)];assert a.model>a.v0
q=v.loc[('T2019','2018',22,5)];token(q.v0-q.model,'0.000988')
parts=read(P/'early_576/decomposition.csv',['branch','h','rule']);assert parts.loc[('T2019',22,'P5'),'personal']>parts.loc[('T2019',22,'I'),'personal']
assert not pd.read_csv(P/'ADMISSION_576.csv').passed.any()
old=read(P/'early_575/validation.csv',['branch','block','h','k']).xs(5,level='k').model
for k in (5,22,63):np.testing.assert_allclose(v.xs(k,level='k').diagonal.reindex(old.index),old,rtol=0,atol=1e-12)
print('PASS early numerical claims, algebra limits and T identity',flush=True)
scores={n:read(R/f'krug_{n}/REZ.csv',['period','h','pravilo']).m17 for n in (152,575,576)}
for period,values in [('full',['0.299832','0.456996','0.596780']),('T2019',['0.231964','0.336858','0.406200'])]:
 for h,s in zip((1,5,22),values):token(scores[576][period,h,'H576_P5'],s)
assert all(scores[576]['full',h,'H576_P5']<=g for h,g in zip((1,5,22),(.300,.600,.700)))
goals={('full',1):.292,('full',5):.469,('full',22):.678,('T2019',1):.207,('T2019',5):.293,('T2019',22):.310}
assert sum(scores[576][period,h,'H576_P5']<=g for (period,h),g in goals.items())==2
for period,s,sgn in [('T2019','0.000740',1),('full','0.000398',-1)]:token(sgn*(scores[576][period,22,'H576_P22']-scores[575][period,22,'H575_P22']),s)
d=pd.read_csv(R/'deep_576/DELTA_GROUPS.csv',dtype={'key':str});d=d[(d.rule=='H576_P22')&(d.h==22)]
for period,axis,count in [('T2019','ticker',4),('T2019','month',3),('full','ticker',12),('full','year',5)]:assert d[(d.period==period)&(d.axis==axis)].dq.lt(0).sum()==count
for key,s in [('2019-11','0.000264'),('HYDR','0.000133')]:token(d[(d.period=='T2019')&(d.key==key)].dq.item(),s)
for key in ('single','few','many','rest'):assert d[(d.period=='T2019')&(d.key==key)].dq.item()>0
summary=read(R/'deep_576/SUMMARY.csv',['rule','period','h']);a=summary.loc[('H576_P22','full',22)]
token(-a.dq,'0.00856')
g=pd.read_csv(R/'deep_576/GROUPS.csv',dtype={'key':str});g=g[(g.rule=='H576_P22')&(g.period=='full')&(g.h==22)]
for axis,count in [('month',52),('year',6),('ticker',10)]:assert g[g.axis==axis].dq.lt(0).sum()==count
z=g[g.axis=='year'];assert z.loc[z.dq.idxmin(),'key']=='2022' and z.loc[z.dq.idxmax(),'key']=='2020'
token(scores[576]['full_bez2022',22,'H576_P22'],'0.503182');token(scores[152]['full_bez2022',22,'H152_P22'],'0.501325')
token((a.rmse-a.rmse0)*10000,'2.68200');token((a.mae-a.mae0)*10000,'1.45156')
token(a['mean']/a.mean0,'1.02881');token(a.lrv/a.lrv0,'1.19192')
dm=read(P/'SUMMARY_576.csv',['rule','period','h']).loc[('H576_P22','full',22)]
token(dm.p2,'0.224069');token(dm.p2_hln,'0.228505');token(dm.p_boot,'0.1066')
print('PASS evaluation numerical claims, groups, DM and rounding',flush=True)
