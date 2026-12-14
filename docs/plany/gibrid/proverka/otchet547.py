"""Audit only registered K550 analysis claims."""
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[4]/'docs/plany/gibrid'
text=(ROOT/'deep_547/ANALIZ.md').read_text()
s=pd.read_csv(ROOT/'deep_547/SUMMARY.csv').set_index(['rule','period','h'])
g=pd.read_csv(ROOT/'deep_547/GROUPS.csv',dtype={'key':str})
score=pd.read_csv(ROOT/'krug_547/REZ.csv').set_index(['period','h','pravilo'])
old=pd.read_csv(ROOT/'krug_546/REZ.csv').set_index(['period','h','pravilo'])


def token(value,precision):
    assert f'{value:.{precision}f}'.replace('.',',') in text,(value,precision)



delta=pd.read_csv(ROOT/'deep_547/DELTA_GROUPS.csv',dtype={'key':str}).query('h==22')
def rows(k,p,axis):
    return delta[delta.period.eq(p)&delta.rule.eq('H547_P'+str(k))&delta.axis.eq(axis)].set_index('key').dq
def effect(k,p,h,positive):
    v=score.loc[(p,h,'H547_P'+str(k)),'m17']-old.loc[(p,h,'H546_P22'),'m17']
    assert (v>0)==positive
    token(abs(v),6)
    return v
effect(5,'full',22,False)
effect(5,'full_bez2022',22,True)
effect(5,'T2019',22,True)
t='T2019'; f='full'
assert rows(5,t,'ticker').lt(0).sum()==11
v=effect(22,t,22,False)
assert rows(22,t,'ticker').lt(0).sum()==9 and rows(22,t,'month').lt(0).sum()==8
hydr=rows(22,t,'ticker')['HYDR'];token(-hydr,6);assert hydr<v
assert rows(22,f,'month').lt(0).sum()==72 and rows(22,f,'year').lt(0).sum()==6
sh=rows(22,f,'shock')
token(sh['many'],6);token(-sh['rest'],6)
assert sh['many']>abs(sh['rest'])
for p in (f,t,'full_bez2022'):effect(63,p,22,False)
for h in (1,5):effect(63,t,h,True)
assert rows(63,t,'ticker').lt(0).sum()==8
d=pd.read_csv(ROOT/'proverka/early_547/decomposition.csv').query('h==22').set_index(['branch','rule'])
for p in (f,t):
    a=d.loc[(p,'P22')]-d.loc[(p,'I')]
    assert a.personal<0<a.market
x=s.loc[('H547_P22',f,22)]
for v in (-x.dq,x.rmse0,x.rmse,x.mae0,x.mae):token(v,6)
assert (x.fixed,x.new)==(176,95)
for v in (x.lrv0,x.lrv):token(v*1e5,2)
for v in (x.dm0,x.dm):token(v,3)
assert x.dm<x.dm0 and x['mean']>x.mean0
y=s.loc[('H547_P63',t,22)]
assert (y.fixed,y.new)==(4,20)
print('PASS registered 547 analysis, signed effects and early controls')
