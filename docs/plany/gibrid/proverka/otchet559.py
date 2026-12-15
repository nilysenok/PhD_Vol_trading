"""Audit only registered K562 analysis claims."""
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[4]/'docs/plany/gibrid'
text=(ROOT/'deep_559/ANALIZ.md').read_text()
s=pd.read_csv(ROOT/'deep_559/SUMMARY.csv').set_index(['rule','period','h'])
g=pd.read_csv(ROOT/'deep_559/GROUPS.csv',dtype={'key':str})
score=pd.read_csv(ROOT/'krug_559/REZ.csv').set_index(['period','h','pravilo'])
old=pd.read_csv(ROOT/'krug_558/REZ.csv').set_index(['period','h','pravilo'])


def token(value,precision):
    assert f'{value:.{precision}f}'.replace('.',',') in text,(value,precision)


e=ROOT/'proverka/early_559'
key=['branch','block','h','k']
v=pd.read_csv(e/'validation.csv',float_precision='round_trip').set_index(key)
a=pd.read_csv(e/'run.csv',float_precision='round_trip').set_index(key)
for branch,block,sign in [('full','2016',1),('T2019','2018',-1)]:
    ix=(branch,block,22,22)
    token(sign*(v.loc[ix,'model']-a.loc[ix,'loss']),6)
prob=pd.read_csv(e/'probability.csv')
vv=prob.groupby(['branch','h','k'])[['brier_q','brier_p','brier_v']].mean()
assert (vv.brier_p<vv.brier_q).sum()==0 and (vv.brier_p<vv.brier_v).sum()==5
d=pd.read_csv(ROOT/'deep_559/DELTA_GROUPS.csv',dtype={'key':str}).query('h==22 and rule=="H559_P22"')
for period,w in [('full',dict(ticker=6,month=49,year=3)),('T2019',dict(ticker=3,month=1,shock=0))]:
    a=d[d.period==period]
    for axis,n in w.items():assert (a.loc[a.axis==axis,'dq']<0).sum()==n,(axis,n)
    if period=='T2019':
        for axis,hi in [('ticker','MTLR'),('month','2019-12')]:
            t=a[a.axis==axis].set_index('key')
            assert t.dq.idxmax()==hi
    else:token(a.set_index('key').at['many','dq'],6)
r='H559_P22'
for t in ('full','T2019'):
    for h in (1,5,22):token(score.loc[(t,h,r),'m17'],6)
for t,h in [('T2019',22),('full',1),('full_bez2022',1)]:
    token(abs(score.loc[(t,h,r),'m17']-old.loc[(t,h,'H558_P22'),'m17']),6)
y=s.loc[r,'full',22]
z=s.loc[r,'T2019',22]
token(-y.dq,6);token(z.dq,5)
token(1e4*(y.rmse-y.rmse0),3);token(1e4*(y.mae-y.mae0),3)
for x in [y.gain,y.harm]:token(x,6)
for x in [y.dm,y.dm0]:token(x,3)
for x in [y['mean']/y.mean0,y.lrv/y.lrv0]:token(100*(x-1),0)
p=pd.read_csv(ROOT/'g006/checks/d0/SUMMARY_559.csv').query('h==22 and rule==@r').set_index('period')
for x in [p.at['full','p2'],p.at['full','p2_hln']]:token(x,6)
token(p.at['full','p_boot'],4)
print('Analysis PASS')
