"""Audit only registered K558 analysis claims."""
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[4]/'docs/plany/gibrid'
text=(ROOT/'deep_555/ANALIZ.md').read_text()
s=pd.read_csv(ROOT/'deep_555/SUMMARY.csv').set_index(['rule','period','h'])
g=pd.read_csv(ROOT/'deep_555/GROUPS.csv',dtype={'key':str})
score=pd.read_csv(ROOT/'krug_555/REZ.csv').set_index(['period','h','pravilo'])
old=pd.read_csv(ROOT/'krug_554/REZ.csv').set_index(['period','h','pravilo'])


def token(value,precision):
    assert f'{value:.{precision}f}'.replace('.',',') in text,(value,precision)


e=ROOT/'proverka/early_555'
v=pd.read_csv(e/'validation.csv')
v['win']=v.model<v[['control','v0','diagonal','unbounded']].min(axis=1)
assert v.query('h==1 and k==5 and block.str.contains("Q")',engine='python').groupby('branch').win.sum().to_dict()=={'full':0,'T2019':2}
annual=v[~v.block.str.contains('Q')]
assert (annual.query('h==1').eval('model<diagonal')).all()
assert annual.query('h==5 and branch=="full"').win.all()
assert annual.query('h==5 and branch=="T2019"').eval('model>diagonal').all()
dec=pd.read_csv(e/'decomposition.csv').set_index(['branch','h','rule'])
for branch in ['full','T2019']:
    for rule in ['P5','P22','P63']:
        diff=dec.loc[branch,22,rule]-dec.loc[branch,22,'I']
        assert diff.personal>0
        if rule=='P22':
            if branch=='full':token(-diff.market,6);token(diff.personal,6)
            else:assert diff.market>0
    assert dec.loc[branch,1,'P5'].personal<dec.loc[branch,1,'I'].personal
print('Early PASS')
d=pd.read_csv(ROOT/'deep_555/DELTA_GROUPS.csv',dtype={'key':str}).query('h==22 and rule=="H555_P22"')
for period,w in [('full',dict(ticker=15,month=67,year=6,state=5,shock=4)),('T2019',dict(ticker=8,month=4,state=5))]:
    a=d[d.period==period]
    for axis,n in w.items():assert (a.loc[a.axis==axis,'dq']<0).sum()==n
    assert a.axis.eq('state').sum()==(7 if period=='full' else 6)
    b=a.set_index('key')
    for key in (['2020'] if period=='full' else ['2019-12','2019-11','single','rest','IRAO','LSRG']):token(abs(b.at[key,'dq']),6)
    if period=='T2019':token(a.query('axis=="month" and key!="2019-12"').dq.sum(),6)
r='H555_P22'
for t,h in [('T2019',1),('T2019',5),('T2019',22),('full',22),('full_bez2022',22)]:
    token(abs(score.loc[(t,h,r),'m17']-old.loc[(t,h,'H554_P63'),'m17']),6)
    if t!='T2019':token(score.loc[(t,h,r),'m17'],6)
y=s.loc[r,'full',22]
z=s.loc[r,'T2019',22]
for x in [abs(y.dq),z.dq,y.gain,y.harm,y.rmse0,y.rmse,y.mae0,y.mae]:token(x,6)
assert y.fixed==170 and y.new==67
a=g.query('rule==@r and period=="T2019" and h==22')
for axis,n in [('month',2),('ticker',4)]:assert (a.loc[a.axis==axis,'dq']<0).sum()==n
for x in [y.dm,y.dm0]:token(x,3)
for x in [y['mean']/y.mean0,y.lrv/y.lrv0]:token(100*(x-1),2)
p=pd.read_csv(ROOT/'g006/checks/d0/SUMMARY_555.csv').query('period=="full" and rule==@r').set_index('h')
for x in [p.at[22,'p2'],p.at[22,'p2_hln'],p.at[1,'p2']]:token(x,6)
token(p.at[22,'p_boot'],4)
print('Analysis PASS')
