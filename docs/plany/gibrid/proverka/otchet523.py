"""K526 registered analytical claims only."""
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
text=(ROOT/'deep_523/ANALIZ.md').read_text()
s=pd.read_csv(ROOT/'deep_523/SUMMARY.csv').set_index(['rule','period','h'])
g=pd.read_csv(ROOT/'deep_523/GROUPS.csv',dtype={'key':str})
score=pd.read_csv(ROOT/'krug_523/REZ.csv').set_index(['period','h','pravilo'])
old=pd.read_csv(ROOT/'krug_522/REZ.csv').set_index(['period','h','pravilo'])


def token(value,precision):
    assert f'{abs(value):.{precision}f}'.replace('.',',') in text,(value,precision)


diag=pd.read_csv(ROOT/'proverka/early_523/diagnostics.csv')
q=diag.query('branch=="T2019" and k==5')
assert q.down.sum()==9637 and q.n.sum()==12478
for k,h,period,sign in [(5,22,'full',1),(5,22,'T2019',1),(22,22,'full',1),(22,22,'T2019',-1),
                        (63,22,'full',1),(63,22,'full_bez2022',1),(5,5,'full',-1),(5,5,'T2019',-1)]:
    change=score.loc[(period,h,f'H523_P{k}'),'m17']-old.loc[(period,h,'H522_P5'),'m17']
    assert sign*change>0
    token(change,6)
f=s.loc[('H523_P5','full',22)]
t=s.loc[('H523_P5','T2019',22)]
assert f.dq<0 and f.rmse>f.rmse0 and f.mae>f.mae0
token(f.dq,5)
for value in [(f.rmse-f.rmse0)*10000,(f.mae-f.mae0)*10000,f['mean']/f.mean0,f.lrv/f.lrv0]:
    token(value,3)
assert f.fixed==224 and f.new==63 and t.fixed==9 and t.new==12
q=g.loc[g.rule.eq('H523_P5')&g.h.eq(22)]
for period,axis,wins,n in [('full','year',6,9),('full','month',58,108),('full','ticker',16,17),
                           ('T2019','ticker',4,17),('T2019','month',2,12),('T2019','state',1,6)]:
    x=q.loc[q.period.eq(period)&q.axis.eq(axis)].set_index('key').dq
    assert len(x)==n and x.lt(0).sum()==wins,(period,axis,x)
    if period=='full' and axis=='month':
        assert x.idxmin()=='2022-01' and x.idxmax()=='2022-04'
    if period=='full' and axis=='ticker':
        assert x.idxmax()=='MTLR'
d=pd.read_csv(ROOT/'g006/checks/d0/SUMMARY_523.csv').set_index(['rule','period','h']).loc[('H523_P5','full',22)]
token(d.p2,4)
print('PASS K526 diagnostics, comparisons with H522_P5, DEEP, D0 and DM arithmetic')
