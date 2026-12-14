"""K532 claims using published aggregates and previous verifications."""
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
text=(ROOT/'deep_529/ANALIZ.md').read_text()
s=pd.read_csv(ROOT/'deep_529/SUMMARY.csv').set_index(['rule','period','h'])
g=pd.read_csv(ROOT/'deep_529/GROUPS.csv',dtype={'key':str})
score=pd.read_csv(ROOT/'krug_529/REZ.csv').set_index(['period','h','pravilo'])
old=pd.read_csv(ROOT/'krug_528/REZ.csv').set_index(['period','h','pravilo'])
diag=pd.read_csv(ROOT/'proverka/early_529/diagnostics.csv')
val=pd.read_csv(ROOT/'proverka/early_529/validation.csv')
dec=pd.read_csv(ROOT/'proverka/early_529/decomposition.csv')
unbounded=pd.read_csv(ROOT/'proverka/early_529/unbounded.csv')
errors=[]


def token(value,precision=6):
    t=f'{abs(value):.{precision}f}'.replace('.',',')
    if t not in text:errors.append((value,t))


a=diag.query('branch=="T2019" and h==22 and k==22')
assert a.clipped.sum()==3125 and a.floor.sum()==1130
token(diag.query('branch=="full" and h==1 and k==63').b63.mean(),3)
i=val.query('block=="2018" and h==22').set_index('k')
assert i.loc[22,'n']==3944
token(i.loc[5,'model']-i.loc[22,'model'])
token(i.loc[22,'control']-i.loc[22,'model'])
token(i.loc[22,'model']-unbounded.query('block=="2018" and h==22 and k==22').loss.item())
x=dec.query('branch=="T2019" and h==22').set_index('rule')
token(x.loc['C','market']-x.loc['P22','market'])
for period in ('full','T2019','full_bez2022'):
    dq=score.loc[(period,22,'H529_P22'),'m17']-old.loc[(period,22,'H528_P22'),'m17']
    assert (dq>0)==(period=='full_bez2022')
    token(dq,5)
f=s.loc[('H529_P22','full',22)]
t=s.loc[('H529_P22','T2019',22)]
assert f.dq<0 and t.dq>0 and f.rmse>f.rmse0 and f.mae>f.mae0
token(f.dq,5)
token(t.dq,5)
for value in [(f.rmse-f.rmse0)*10000,(f.mae-f.mae0)*10000]:
    token(value,3)
for value in [100*(f['mean']/f.mean0-1),100*(f.lrv/f.lrv0-1)]:
    token(value,2)
assert f.fixed==169 and f.new==76 and t.fixed==7 and t.new==15
q=g.loc[g.rule.eq('H529_P22')&g.h.eq(22)]
for period,axis,wins,n in [('full','year',6,9),('full','month',68,108),('full','ticker',13,17),('full','state',3,7),
                           ('T2019','ticker',5,17),('T2019','month',7,12)]:
    x=q.loc[q.period.eq(period)&q.axis.eq(axis)].set_index('key').dq
    assert len(x)==n and x.lt(0).sum()==wins,(period,axis,x)
    if period=='full' and axis=='month':
        assert x.idxmin()=='2022-01' and x.idxmax()=='2022-04'
    if period=='T2019' and axis=='ticker':
        assert x.idxmax()=='MTLR'
d=pd.read_csv(ROOT/'g006/checks/d0/SUMMARY_529.csv').set_index(['rule','period','h']).loc[('H529_P22','full',22)]
token(d.p2,5)
token(d.p2_hln,5)
token(d.p_boot,4)
assert not errors,errors
print('PASS K532 diagnostics, H528_P22, DEEP, D0 and DM arithmetic')
